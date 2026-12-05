"""Bounded room scan collection with optional measured intrinsics.

Webcam timestamps are host acquisition times, video timestamps are frame/FPS.
Image acceptance uses blur, overlap and apparent displacement; these do not
prove triangulation parallax or absence of moving objects.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from collections import Counter
import numpy as np


def calibration(path):
    c = json.loads(Path(path).read_text())
    if c.get("schema") != "peekabot-intrinsics/1":
        raise ValueError("Expected explicit pinhole calibration JSON")
    K = np.asarray(c["K"], dtype=float).reshape(3, 3)
    D = np.asarray(c["distortion"], dtype=float)
    if (not np.isfinite(K).all() or not np.isfinite(D).all() or
            min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0, 0, 1]) or
            c["distortion_model"] != "opencv" or D.size not in (4, 5, 8) or
            not c["camera_key"] or not c["calibration_id"] or
            min(c["width"], c["height"]) <= 0):
        raise ValueError("Invalid calibration")
    return c, K, D


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def publish_dashboard_preview(folder, bgr):
    """Publish a bounded JPEG atomically; no effect on accepted keyframes."""
    import cv2
    h, w = bgr.shape[:2]
    scale = min(1., 960 / max(h, w))
    image = cv2.resize(bgr, (max(1, round(w*scale)), max(1, round(h*scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if ok:
        tmp = folder / "live.jpg.tmp"
        tmp.write_bytes(data.tobytes())
        tmp.replace(folder / "live.jpg")


def collect(args):
    import cv2
    c = None
    if args.calibration:
        c, K, D = calibration(args.calibration)
        if c["camera_key"] != args.camera_key:
            raise ValueError("Calibration camera identity mismatch")
    if not 3 <= args.max_keyframes <= 60 or args.max_seconds <= 0:
        raise ValueError("Invalid capture limits")
    folder = Path(args.output).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not args.video and c is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])
    orb = cv2.ORB_create(nfeatures=1600)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    previous = None
    keyframes = []
    rejected = Counter()
    frame_index = -1
    start = time.monotonic()
    last_dashboard_preview = -float('inf')
    reason = "capture_limit"
    image_shape = (c["height"], c["width"]) if c is not None else None
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open camera or video")
        fps = cap.get(cv2.CAP_PROP_FPS) if args.video else None
        if args.video and not fps > 0:
            raise ValueError("Video FPS unavailable; use constant-frame-rate recording")
        while (len(keyframes) < args.max_keyframes and
               time.monotonic()-start < args.max_seconds):
            ok, bgr = cap.read()
            stamp = time.monotonic_ns()
            frame_index += 1
            if not ok:
                reason = "eof" if args.video else "camera_read_failed"
                break
            if image_shape is None:
                image_shape = bgr.shape[:2]
            if bgr.shape[:2] != image_shape:
                raise ValueError("Capture resolution differs from the scan resolution")
            # This optional display-only stream never participates in capture decisions.
            now = time.monotonic()
            if getattr(args, "dashboard_preview", False) and now - last_dashboard_preview >= .20:
                try:
                    publish_dashboard_preview(folder, bgr)
                except (OSError, cv2.error):
                    # Preview failure must not invalidate evidence acquisition.
                    pass
                last_dashboard_preview = now
            # Persist raw frames. Use measured intrinsics for selection when available.
            selection_frame = cv2.undistort(bgr, K, D) if c is not None else bgr
            gray = cv2.cvtColor(selection_frame, cv2.COLOR_BGR2GRAY)
            blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            kp, desc = orb.detectAndCompute(gray, None)
            decision = "accept"
            overlap = displacement = None
            if blur < args.min_blur:
                decision = "blur"
            elif desc is None or len(kp) < 100:
                decision = "few_features"
            elif previous is not None:
                old_kp, old_desc = previous
                matches = [m for pair in matcher.knnMatch(old_desc, desc, k=2)
                           if len(pair)==2 for m,n in [pair] if m.distance < .75*n.distance]
                overlap = len(matches)/min(len(old_kp), len(kp))
                if len(matches) < 40 or overlap < .10:
                    decision = "low_overlap"
                else:
                    displacement = float(np.median([
                        np.linalg.norm(np.subtract(old_kp[m.queryIdx].pt,
                                                  kp[m.trainIdx].pt))
                        for m in matches]))
                    if displacement < args.min_displacement:
                        decision = "redundant"
            if decision == "accept":
                name = f"keyframe_{len(keyframes):04d}.png"
                if not cv2.imwrite(str(folder/name), bgr):
                    raise IOError("Image save failed")
                keyframes.append(dict(file=name, sha256=sha256(folder/name),
                    frame_id=frame_index, capture_ns=stamp if not args.video else
                    int(frame_index/fps*1e9), blur=blur, overlap=overlap,
                    apparent_displacement_px=displacement))
                previous = kp, desc
                print("Accepted", name, flush=True)
            else:
                rejected[decision] += 1
            if args.preview:
                image = bgr.copy()
                cv2.putText(image, f"{len(keyframes)} keyframes | {decision} | q to stop",
                            (15, 35), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,0), 2)
                cv2.imshow("Atlas scan", image)
                if cv2.waitKey(1) & 255 == ord("q"):
                    reason = "operator_stop"
                    break
    finally:
        cap.release()
        if args.preview:
            cv2.destroyAllWindows()
    camera_source = (dict(camera_key=args.camera_key, width=image_shape[1], height=image_shape[0])
                     if image_shape is not None else None)
    manifest = dict(schema="atlas-scan/1", calibration=c, camera_source=camera_source,
                    timebase="media_frame_fps" if args.video else "host_monotonic_ns",
                    static_scene_operator_assertion=True,
                    frame_count=frame_index+1, keyframes=keyframes,
                    rejection_counts=dict(rejected), stop_reason=reason)
    (folder/"scan.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    if len(keyframes) < 3 or reason == "camera_read_failed":
        raise RuntimeError("Incomplete scan; retained evidence, no reconstruction approval")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video")
    p.add_argument("--camera-key", required=True)
    p.add_argument("--calibration", help="Measured pinhole calibration for this camera and resolution")
    p.add_argument("--output", required=True)
    p.add_argument("--max-keyframes", type=int, default=12)
    p.add_argument("--max-seconds", type=float, default=90)
    p.add_argument("--min-blur", type=float, default=80)
    p.add_argument("--min-displacement", type=float, default=18)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--dashboard-preview", action="store_true", help="Publish a local bounded live JPEG")
    p.add_argument("--static-room", action="store_true", required=True,
                   help="Confirm empty room; dynamic-object filtering is not implemented")
    collect(p.parse_args())


if __name__ == "__main__":
    main()
