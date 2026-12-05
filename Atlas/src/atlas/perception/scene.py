"""Backend-independent dense view bundle and independently gated metric alignment."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import json
import uuid
import numpy as np


@dataclass
class SceneBundle:
    xyz: np.ndarray        # N,H,W,3 in reconstruction/world frame
    rgb: np.ndarray        # N,H,W,3 uint8
    confidence: np.ndarray # N,H,W model-specific, not a calibrated probability
    valid: np.ndarray      # N,H,W bool
    K: np.ndarray          # N,3,3 processed pinhole intrinsics
    T_WC: np.ndarray       # N,4,4 camera-to-world
    meta: dict

    def validate(self):
        if self.xyz.ndim != 4 or self.xyz.shape[-1] != 3:
            raise ValueError("Invalid XYZ view shape")
        n,h,w,_ = self.xyz.shape
        if (not 3 <= n <= 60 or min(h,w) < 2 or
                self.rgb.shape != self.xyz.shape or self.rgb.dtype != np.uint8 or
                self.confidence.shape != (n,h,w) or self.valid.shape != (n,h,w) or
                self.valid.dtype != np.bool_ or self.K.shape != (n,3,3) or
                self.T_WC.shape != (n,4,4)):
            raise ValueError("Inconsistent bundle arrays")
        if (not np.isfinite(self.xyz[self.valid]).all() or
                not np.isfinite(self.confidence[self.valid]).all() or
                not self.valid.reshape(n,-1).any(axis=1).all()):
            raise ValueError("Invalid or empty point map")
        if (not np.isfinite(self.K).all() or not np.isfinite(self.T_WC).all() or
                not np.allclose(self.K[:,2,:], [0,0,1]) or
                np.min(self.K[:,0,0]) <= 0 or np.min(self.K[:,1,1]) <= 0 or
                not np.allclose(self.T_WC[:,3,:], [0,0,0,1])):
            raise ValueError("Invalid camera metadata")
        R = self.T_WC[:,:3,:3]
        if (not np.allclose(np.swapaxes(R,-1,-2)@R, np.eye(3), atol=1e-4) or
                not np.allclose(np.linalg.det(R), 1, atol=1e-4)):
            raise ValueError("Non-rigid camera poses")
        if self.meta.get("schema") != "atlas-scene/1":
            raise ValueError("Unknown scene schema")
        return self

    def save(self, path):
        self.validate()
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        tmp = path.with_name(path.name+".tmp")
        with tmp.open("xb") as f:
            np.savez_compressed(f, xyz=self.xyz, rgb=self.rgb, confidence=self.confidence,
                                valid=self.valid, K=self.K, T_WC=self.T_WC,
                                meta=json.dumps(self.meta, allow_nan=False))
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            return cls(d["xyz"], d["rgb"], d["confidence"], d["valid"],
                       d["K"], d["T_WC"], json.loads(str(d["meta"].item()))).validate()

    def require_metric(self):
        if self.meta.get("metric_status") != "heldout_anchor_check_passed":
            raise ValueError("Unvalidated metric map: planning/localization disabled")
        return self


class ReconstructionBackend(Protocol):
    def reconstruct(self, scan_directory: Path) -> SceneBundle: ...


def similarity(src, dst):
    """Least-squares proper Sim(3) alignment; rejects collinear anchors."""
    x, y = np.asarray(src, float), np.asarray(dst, float)
    if (x.ndim != 2 or x.shape != y.shape or x.shape[1] != 3 or len(x)<4 or
            not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Need four or more valid 3D anchor pairs")
    mx, my = x.mean(axis=0), y.mean(axis=0)
    X, Y = x-mx, y-my
    if min(np.linalg.matrix_rank(X), np.linalg.matrix_rank(Y)) < 2:
        raise ValueError("Collinear anchors")
    U, singular, Vt = np.linalg.svd(Y.T@X)
    D = np.diag([1.,1.,np.linalg.det(U@Vt)])
    R = U@D@Vt
    scale = float(np.sum(singular*np.diag(D))/np.sum(X*X))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid alignment scale")
    return scale, R, my-scale*R@mx


def align(bundle, anchors, *, max_fit_m=.12, max_holdout_m=.15):
    """Anchor coordinates use processed view pixel indices, not raw webcam pixels.

    Fit and held-out surveyed landmarks are separate. The thresholds are initial
    experimental gates, not a statistical certification of full-scene accuracy.
    World frame is defined by the surveyed coordinates; +Z up, floor at 0.
    """
    bundle.validate()
    if bundle.meta.get("metric_status") != "unvalidated":
        raise ValueError("Align the original unvalidated bundle")
    if not np.isfinite([max_fit_m,max_holdout_m]).all() or min(max_fit_m,max_holdout_m)<=0:
        raise ValueError("Invalid gates")
    seen = set()
    groups = {}
    for group, minimum in [("fit",4),("holdout",2)]:
        rows = anchors[group]
        if len(rows)<minimum:
            raise ValueError("Insufficient separate anchors")
        x, y = [], []
        for row in rows:
            v,u,w = row["view"],row["u"],row["v"]
            if not all(type(a) is int for a in (v,u,w)):
                raise ValueError("Anchor indices must be integers")
            if (v,u,w) in seen or not (0<=v<bundle.xyz.shape[0] and
                    0<=w<bundle.xyz.shape[1] and 0<=u<bundle.xyz.shape[2]) or not bundle.valid[v,w,u]:
                raise ValueError("Duplicate, out-of-range or invalid anchor pixel")
            seen.add((v,u,w))
            x.append(bundle.xyz[v,w,u])
            y.append(row["world_xyz_m"])
        groups[group] = np.asarray(x,float), np.asarray(y,float)
    X,Y = groups["fit"]
    HX,HY = groups["holdout"]
    if HY.shape != HX.shape or not np.isfinite(HY).all():
        raise ValueError("Invalid held-out surveyed coordinates")
    if np.min(np.linalg.norm(HY[:,None]-Y[None,:],axis=-1))<.03:
        raise ValueError("Held-out physical landmark duplicates a fit landmark")
    if np.max(np.linalg.norm(HY[:,None]-HY[None,:],axis=-1))<.2:
        raise ValueError("Held-out landmarks lack separation")
    s,R,t = similarity(X,Y)
    def transform(x):
        return s*(x@R.T)+t
    fit = np.linalg.norm(transform(X)-Y,axis=1)
    held = np.linalg.norm(transform(HX)-HY,axis=1)
    passed = bool(fit.max()<=max_fit_m and held.max()<=max_holdout_m)
    poses = bundle.T_WC.copy()
    poses[:,:3,:3] = R@poses[:,:3,:3]
    poses[:,:3,3] = transform(poses[:,:3,3])
    meta = dict(bundle.meta, map_id=str(uuid.uuid4()),
                metric_status="heldout_anchor_check_passed" if passed else "failed",
                units="metres", world_axes="right handed z up; surveyed floor z=0",
                alignment=dict(scale=s, rotation=R.tolist(), translation=t.tolist(),
                               fit_errors_m=fit.tolist(), holdout_errors_m=held.tolist(),
                               max_fit_m=max_fit_m,max_holdout_m=max_holdout_m,
                               anchor_count=len(X), holdout_count=len(HX)))
    return SceneBundle(transform(bundle.xyz).astype(np.float32), bundle.rgb,
                       bundle.confidence,bundle.valid,bundle.K,poses,meta).validate()


def export_ply(bundle,path,stride=4):
    """Bounded subsampling, binary colored PLY; validity not inferred from color."""
    bundle.validate()
    if type(stride) is not int or stride<1:
        raise ValueError("Invalid stride")
    mask=bundle.valid[:,::stride,::stride]
    xyz=bundle.xyz[:,::stride,::stride][mask]
    rgb=bundle.rgb[:,::stride,::stride][mask]
    out=np.empty(len(xyz),dtype=[("x","<f4"),("y","<f4"),("z","<f4"),
                                ("red","u1"),("green","u1"),("blue","u1")])
    for i,k in enumerate(("x","y","z")):
        out[k]=xyz[:,i]
    for i,k in enumerate(("red","green","blue")):
        out[k]=rgb[:,i]
    header=("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(out)}\nproperty float x\nproperty float y\n"
            "property float z\nproperty uchar red\nproperty uchar green\n"
            "property uchar blue\nend_header\n")
    with Path(path).open("xb") as f:
        f.write(header.encode("ascii"))
        out.tofile(f)
