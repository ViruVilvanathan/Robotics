"""Feature-map relocalization from physical camera images, never simulator pose."""
from dataclasses import dataclass
import numpy as np
from .geometry import LocalizedCamera


@dataclass(frozen=True)
class PoseEstimate:
    T_WC: np.ndarray
    inliers: int
    inlier_ratio: float
    rms_px: float
    coverage: float


def estimate_pose(xyz, uv, K, image_shape, *, min_inliers=20, max_rms=3.0):
    import cv2
    x, u, k = (np.asarray(a, dtype=np.float64) for a in (xyz, uv, K))
    h, w = image_shape[:2]
    if (x.ndim != 2 or x.shape[1] != 3 or u.shape != (len(x), 2)
            or k.shape != (3, 3) or not all(np.isfinite(a).all() for a in (x,u,k))
            or len(x) < min_inliers or np.linalg.matrix_rank(x-x.mean(0)) < 3):
        raise ValueError("Insufficient nondegenerate 3D-2D correspondences")
    ok, r, t, ids = cv2.solvePnPRansac(x,u,k,None,iterationsCount=1000,
        reprojectionError=max_rms,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or ids is None or len(ids) < min_inliers or len(ids)/len(x) < .4:
        raise ValueError("PnP consensus failed")
    ids = ids.ravel()
    if np.linalg.matrix_rank(x[ids]-x[ids].mean(0),tol=.01) < 3:
        raise ValueError("Degenerate inlier geometry")
    hull = cv2.convexHull(u[ids].astype(np.float32))
    coverage = float(cv2.contourArea(hull)/(h*w))
    if coverage < .04:
        raise ValueError("Insufficient image coverage")
    r,t = cv2.solvePnPRefineLM(x[ids],u[ids],k,None,r,t)
    R = cv2.Rodrigues(r)[0]
    if np.min((x[ids]@R.T+t.reshape(3))[:,2]) <= 0:
        raise ValueError("Invalid cheirality")
    proj = cv2.projectPoints(x[ids],r,t,k,None)[0].reshape(-1,2)
    rms = float(np.sqrt(np.mean(np.sum((proj-u[ids])**2,axis=1))))
    if not np.isfinite(rms) or rms > max_rms:
        raise ValueError("Excessive reprojection residual")
    T = np.eye(4)
    T[:3,:3], T[:3,3] = R.T, -R.T@t.reshape(3)
    return PoseEstimate(T,len(ids),len(ids)/len(x),rms,coverage)


class Relocalizer:
    """ORB matching to 3D surface landmarks; require two consistent map views.

    Quality gates and covariance floors are provisional, not calibrated.
    Image and K must be undistorted together. No cached pose fallback.
    """
    def __init__(self, bundle, *, translation_sigma=.15, rotation_sigma_deg=5):
        import cv2
        bundle.require_metric()
        self.map_id=bundle.meta["map_id"]
        self.orb=cv2.ORB_create(nfeatures=2500)
        self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
        self.views=[]
        for rgb, xyz, valid in zip(bundle.rgb,bundle.xyz,bundle.valid):
            keys, desc=self.orb.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),
                                                 valid.astype(np.uint8)*255)
            if desc is None: continue
            indices, points=[],[]
            for j,key in enumerate(keys):
                u,v=np.rint(key.pt).astype(int)
                if 0<=v<valid.shape[0] and 0<=u<valid.shape[1] and valid[v,u]:
                    indices.append(j); points.append(xyz[v,u])
            if len(indices)>=20:
                self.views.append((desc[indices],np.asarray(points,dtype=float)))
        if len(self.views)<2: raise ValueError("Insufficient textured map views")
        self.pose_cov=np.diag([translation_sigma**2]*3+
                              [np.deg2rad(rotation_sigma_deg)**2]*3)

    def localize(self, rgb, K, ref):
        import cv2
        if ref.map_id!=self.map_id: raise ValueError("Wrong map reference")
        keys,desc=self.orb.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),None)
        if desc is None: raise ValueError("No current image features")
        estimates=[]
        for db,xyz in self.views:
            pairs=self.matcher.knnMatch(desc,db,k=2)
            matches=sorted((p[0] for p in pairs if len(p)==2 and
                            p[0].distance<.75*p[1].distance),key=lambda m:m.distance)
            unique=[]; used=set()
            for m in matches:
                if m.trainIdx not in used:
                    used.add(m.trainIdx); unique.append(m)
            if len(unique)<20: continue
            try:
                est=estimate_pose(xyz[[m.trainIdx for m in unique]],
                   [keys[m.queryIdx].pt for m in unique],K,rgb.shape)
                estimates.append(est)
            except (ValueError,cv2.error):
                continue
        estimates.sort(key=lambda e:(-e.inliers,e.rms_px))
        for best in estimates:
            for other in estimates:
                if other is best: continue
                dist=np.linalg.norm(best.T_WC[:3,3]-other.T_WC[:3,3])
                relative=best.T_WC[:3,:3].T@other.T_WC[:3,:3]
                angle=np.arccos(np.clip((np.trace(relative)-1)/2,-1,1))
                if dist<.30 and angle<np.deg2rad(10):
                    return LocalizedCamera(ref,K,best.T_WC,self.pose_cov,True),best
        raise ValueError("No consistent two-view relocalization; reject observation")
