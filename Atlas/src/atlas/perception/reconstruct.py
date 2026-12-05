"""Offline MapAnything adapter. Requires a separately installed pinned upstream.

No CUDA-specific build is required by this adapter. Actual native device
compatibility and output accuracy must be checked on the intended machine.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import uuid
import numpy as np
from .capture import sha256
from .scene import SceneBundle, align, export_ply
from .view_budget import select_view_indices


def resolve_device(requested):
    import torch
    if requested=="auto":
        return "mps" if torch.backends.mps.is_available() else (
            "cuda" if torch.cuda.is_available() else "cpu")
    if requested=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    if requested=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if requested not in ("cpu","mps","cuda"):
        raise ValueError("Unsupported device")
    return requested


def load_scan_inputs(scan_directory):
    import cv2

    scan = Path(scan_directory).resolve()
    manifest = json.loads((scan / "scan.json").read_text())
    if (manifest.get("schema") != "atlas-scan/1" or
            manifest.get("static_scene_operator_assertion") is not True or
            manifest.get("stop_reason") == "camera_read_failed"):
        raise ValueError("Incomplete or invalid scan")
    rows = manifest["keyframes"]
    if not 3 <= len(rows) <= 24:
        raise ValueError("Reconstruction requires 3–24 keyframes")

    calibration = manifest["calibration"]
    camera_source = manifest.get("camera_source", calibration)
    if (not isinstance(camera_source, dict) or not camera_source.get("camera_key") or
            any(type(camera_source.get(key)) is not int or camera_source[key] <= 0
                for key in ("width", "height"))):
        raise ValueError("Scan is missing camera identity or image dimensions")
    if calibration is not None:
        if any(calibration[key] != camera_source[key] for key in ("camera_key", "width", "height")):
            raise ValueError("Scan camera and calibration metadata differ")
        K = np.asarray(calibration["K"], np.float32).reshape(3, 3)
        D = np.asarray(calibration["distortion"], np.float64)

    image_shape = (camera_source["height"], camera_source["width"])
    views = []
    for row in rows:
        file = (scan / row["file"]).resolve()
        if not file.is_relative_to(scan) or sha256(file) != row["sha256"]:
            raise ValueError("Scan frame integrity failure")
        bgr = cv2.imread(str(file))
        if bgr is None or bgr.shape[:2] != image_shape:
            raise ValueError("Keyframe dimensions differ from the scan")
        if calibration is None:
            view = dict(img=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        else:
            rgb = cv2.cvtColor(cv2.undistort(bgr, K, D), cv2.COLOR_BGR2RGB)
            view = dict(img=rgb, intrinsics=K.copy())
        views.append(view)
    return manifest, views


def verify_reconstructed_rgb(colors, expected, view_index):
    if not np.isfinite(colors).all() or colors.min() < -1e-3 or colors.max() > 255.001:
        raise RuntimeError("Unexpected denormalized image range")
    if colors.max() <= 1.001:
        colors = colors * 255
    rgb = np.rint(colors).clip(0, 255).astype(np.uint8)
    if not np.array_equal(rgb, expected):
        raise RuntimeError(f"Reconstruction view {view_index} RGB differs from its input keyframe")
    return rgb


class MapAnythingBackend:
    def __init__(self, model_dir, source, revision, device, max_views=None):
        self.model_dir=Path(model_dir).expanduser().resolve()
        self.source=Path(source).expanduser().resolve()
        self.revision=revision
        self.device=resolve_device(device)
        self.max_views=max_views

    def reconstruct(self, scan_directory):
        # Strict mode: do not silently download missing weights or fall back.
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
        import torch
        import mapanything
        from mapanything.models import MapAnything
        from mapanything.utils.image import preprocess_inputs, rgb as denormalize_rgb
        if not Path(mapanything.__file__).resolve().is_relative_to(self.source):
            raise RuntimeError("MapAnything import is not from requested source")
        actual=subprocess.check_output(["git","-C",str(self.source),"rev-parse","HEAD"],text=True).strip()
        if not actual.startswith(self.revision) or len(self.revision)<7:
            raise RuntimeError("MapAnything source revision mismatch")
        if subprocess.check_output(["git","-C",str(self.source),"status","--porcelain",
                                    "--untracked-files=no"],text=True).strip():
            raise RuntimeError("MapAnything source has tracked modifications")
        files=sorted(p for p in self.model_dir.rglob("*") if p.is_file()
                     and p.suffix in (".json",".safetensors",".bin",".pth",".pt"))
        if not files or not any(p.suffix!=".json" for p in files):
            raise FileNotFoundError("Local model snapshot required")
        print(f"Verifying {len(files)} local checkpoint files", flush=True)
        hashes={str(p.relative_to(self.model_dir)):sha256(p) for p in files}
        manifest, views = load_scan_inputs(scan_directory)
        source_count=len(views)
        indices=select_view_indices(source_count,self.max_views)
        rows=[manifest["keyframes"][i] for i in indices]
        views=[views[i] for i in indices]
        c=manifest["calibration"]
        print(f"Preparing {len(views)} of {source_count} scan keyframes: {indices}", flush=True)
        processed=preprocess_inputs(views)
        print(f"Loading MapAnything on {self.device}", flush=True)
        model=MapAnything.from_pretrained(str(self.model_dir),local_files_only=True).to(self.device).eval()
        params=sorted({str(p.device) for p in model.parameters()})
        if not params or any(p.split(":")[0]!=self.device for p in params):
            raise RuntimeError("Model parameters not on requested device")
        expected_rgb = [
            np.rint(denormalize_rgb(view["img"], view["data_norm_type"][0])[0] * 255).astype(np.uint8)
            for view in processed
        ]
        if self.device == "mps":
            # Upstream replaces tensors in place during asynchronous transfers.
            # Stage inputs synchronously to preserve distinct source keyframes.
            for view in processed:
                for key in ("img", "intrinsics"):
                    if key in view:
                        view[key] = view[key].to(self.device, non_blocking=False)
        print(f"Reconstructing {len(views)} views on {self.device}", flush=True)
        start=time.perf_counter()
        try:
            with torch.inference_mode():
                predictions=model.infer(processed,memory_efficient_inference=True,
                                        minibatch_size=1,use_amp=False,
                                        apply_mask=True,mask_edges=True,
                                        apply_confidence_mask=False)
        except RuntimeError as exc:
            if self.device=="mps" and "out of memory" in str(exc).lower():
                raise RuntimeError(
                    f"MPS memory exhausted with {len(views)} views. "
                    "Retry with a smaller reconstruction view limit (6, 4 or 3); "
                    "the saved scan is unchanged. Do not disable the memory watermark."
                ) from exc
            raise
        if self.device=="mps":
            torch.mps.synchronize()
        elif self.device=="cuda":
            torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        if len(predictions)!=len(rows):
            raise RuntimeError("Unexpected number of reconstruction views")
        def array(p,k):
            return p[k].detach().float().cpu().numpy()[0]
        xyz=[];rgb=[];conf=[];valid=[];ks=[];poses=[]
        output_devices=[]
        for index, p in enumerate(predictions):
            point=array(p,"pts3d")
            score=array(p,"conf")
            mask=array(p,"mask")
            if mask.ndim==3 and mask.shape[-1]==1:
                mask=mask[...,0]
            z=array(p,"depth_z")
            if z.ndim==3 and z.shape[-1]==1:
                z=z[...,0]
            colors = verify_reconstructed_rgb(array(p, "img_no_norm"), expected_rgb[index], index)
            output_devices.append(str(p["pts3d"].device))
            xyz.append(point);rgb.append(colors)
            conf.append(score)
            valid.append((mask>0)&(z>0)&np.isfinite(point).all(axis=-1)&np.isfinite(score))
            ks.append(array(p,"intrinsics"));poses.append(array(p,"camera_poses"))
        meta=dict(schema="atlas-scene/1",map_id=str(uuid.uuid4()),backend="MapAnything",
                  metric_status="unvalidated",units="unvalidated model scale",
                  upstream_revision=actual,checkpoint_sha256=hashes,
                  requested_device=self.device,parameter_devices=params,
                  output_tensor_devices=output_devices,inference_seconds=elapsed,
                  precision="AMP disabled",keyframes=rows,calibration=c,
                  source_view_count=source_count,selected_view_indices=indices,
                  reconstruction_view_limit=self.max_views,
                  input_rgb_verified=True,
                  camera_source=manifest.get("camera_source", c),
                  intrinsics_input="image_only" if c is None else "measured_calibration",
                  confidence_semantics="upstream model score, uncalibrated",
                  dynamic_objects="operator static-room assertion; not automatically removed")
        return SceneBundle(np.stack(xyz),np.stack(rgb),np.stack(conf),np.stack(valid),
                           np.stack(ks),np.stack(poses),meta).validate()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    r=sub.add_parser("mapanything")
    r.add_argument("--scan",required=True);r.add_argument("--source",required=True)
    r.add_argument("--revision",required=True);r.add_argument("--model-dir",required=True)
    r.add_argument("--device",choices=["auto","mps","cpu","cuda"],default="auto")
    r.add_argument("--max-views",type=int,choices=range(3,25),help="Limit inference views; keep all saved scan frames")
    r.add_argument("--output",required=True)
    a=sub.add_parser("align")
    a.add_argument("--input",required=True);a.add_argument("--anchors",required=True)
    a.add_argument("--output",required=True)
    a.add_argument("--max-fit-m",type=float,default=.12)
    a.add_argument("--max-holdout-m",type=float,default=.15)
    v=sub.add_parser("ply")
    v.add_argument("--input",required=True);v.add_argument("--output",required=True)
    v.add_argument("--stride",type=int,default=4)
    args=p.parse_args()
    if args.command=="mapanything":
        bundle=MapAnythingBackend(args.model_dir,args.source,args.revision,args.device,args.max_views).reconstruct(Path(args.scan))
        print("Saving reconstruction", flush=True)
        bundle.save(args.output)
        print(json.dumps(bundle.meta,indent=2))
    elif args.command=="align":
        bundle=align(SceneBundle.load(args.input),json.loads(Path(args.anchors).read_text()),
                     max_fit_m=args.max_fit_m,max_holdout_m=args.max_holdout_m)
        bundle.save(args.output)
        print(json.dumps(bundle.meta["alignment"],indent=2))
        bundle.require_metric()
    else:
        export_ply(SceneBundle.load(args.input),args.output,args.stride)


if __name__=="__main__":
    main()
