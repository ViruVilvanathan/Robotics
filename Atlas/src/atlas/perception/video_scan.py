"""Offline room-video capture. No tracking, metric scale or camera pose claims."""
import argparse
import json
import math
from pathlib import Path
import tempfile
import time
from collections import Counter

import numpy as np

MAX_SECONDS = 120
MAX_FRAMES = 14400
MAX_CANDIDATES = 240


def choose_views(candidates, limit, matcher):
    """Select at most one sharp, distinct view per temporal bin over the clip."""
    selected = []
    if not candidates:
        return selected
    # Split by source frame index, not by number of surviving candidates.
    bins = np.linspace(0, candidates[-1]['frame_id'] + 1, limit + 1)
    for low, high in zip(bins[:-1], bins[1:]):
        options = [c for c in candidates if low <= c['frame_id'] < high]
        ranked = []
        for c in options:
            overlap = displacement = None
            if selected:
                old = selected[-1]
                matches = [m for pair in matcher.knnMatch(old['desc'], c['desc'], k=2)
                           if len(pair) == 2 for m, n in [pair] if m.distance < .75*n.distance]
                overlap = len(matches) / min(len(old['xy']), len(c['xy']))
                if matches:
                    displacement = float(np.median([np.linalg.norm(old['xy'][m.queryIdx] - c['xy'][m.trainIdx]) for m in matches]))
                if len(matches) >= 40 and overlap >= .10 and displacement < 12:
                    continue  # near duplicate, not merely a low-overlap new view
            # Prefer connected views; retain wider-baseline views as diagnostics.
            connected = overlap is None or overlap >= .10
            score = (connected, min(c['blur'], 500.), -abs(c['frame_id'] - (low+high)/2))
            ranked.append((score, c, overlap, displacement))
        if ranked:
            _, c, overlap, displacement = max(ranked, key=lambda r: r[0])
            selected.append(dict(c, overlap=overlap, apparent_displacement_px=displacement))
    return selected


def collect_video(video, folder, camera_key, limit=12, *, dashboard_preview=False):
    import cv2
    from .capture import sha256, publish_dashboard_preview
    if not 3 <= limit <= 24 or not camera_key.startswith('video:'):
        raise ValueError('Invalid video capture configuration')
    video, folder = Path(video), Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    cap = cv2.VideoCapture(str(video))
    candidates, rejected = [], Counter()
    count, shape = 0, None
    last_preview = -math.inf
    with tempfile.TemporaryDirectory(prefix='candidates-', dir=folder) as temp:
        try:
            if not cap.isOpened():
                raise ValueError('Cannot decode video; export a landscape H.264 MP4 and retry')
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(fps) or not 0 < fps <= 120:
                raise ValueError('Video FPS unavailable or unsupported; export H.264 at 30 FPS')
            interval = max(1, math.ceil(fps * MAX_SECONDS / MAX_CANDIDATES))
            orb = cv2.ORB_create(nfeatures=1600)
            while True:
                if time.monotonic() - start > 240:
                    raise ValueError('Video extraction timed out; use a shorter clip')
                ok, frame = cap.read()
                if not ok:
                    break
                index = count
                count += 1
                if count > MAX_FRAMES or count > math.ceil(MAX_SECONDS*fps):
                    raise ValueError('Use a video no longer than 120 seconds')
                if shape is None:
                    shape = frame.shape[:2]
                if frame.shape[:2] != shape:
                    raise ValueError('Video resolution changed; use one fixed camera lens')
                if index % interval:
                    continue
                h, w = shape
                scale = min(1., 960/max(h,w))
                small = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
                if dashboard_preview and time.monotonic()-last_preview >= .20:
                    try:
                        publish_dashboard_preview(folder, small)
                    except (OSError, cv2.error):
                        pass
                    last_preview = time.monotonic()
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                kp, desc = orb.detectAndCompute(gray, None)
                if blur < 35 or desc is None or len(kp) < 100:
                    rejected['blur_or_few_features'] += 1
                    continue
                # Store lossless, bounded-resolution candidate pixels locally.
                path = Path(temp)/f'{index}.png'
                if not cv2.imwrite(str(path), small):
                    raise OSError('Cannot save candidate frame')
                candidates.append(dict(frame_id=index, path=path, blur=blur, desc=desc,
                                       xy=np.array([k.pt for k in kp])))
        finally:
            cap.release()
        if count < 3 or not candidates:
            raise ValueError('No usable video frames; check codec and room lighting')
        selected = choose_views(candidates, limit, cv2.BFMatcher(cv2.NORM_HAMMING))
        if len(selected) < 3:
            raise ValueError('Fewer than three distinct sharp views; walk through the room slowly')
        rows = []
        for c in selected:
            name = f'keyframe_{len(rows):04d}.png'
            c['path'].replace(folder/name)
            rows.append(dict(file=name, sha256=sha256(folder/name), frame_id=c['frame_id'],
                             capture_ns=int(c['frame_id']/fps*1e9), blur=c['blur'], overlap=c['overlap'],
                             apparent_displacement_px=c['apparent_displacement_px']))
            print('Accepted', name, 'source frame', c['frame_id'], flush=True)
    h, w = shape
    scale = min(1., 960/max(h,w))
    coverage = (rows[-1]['frame_id']-rows[0]['frame_id'])/max(1,count-1)
    warnings = []
    if coverage < .75:
        warnings.append('Selected views cover less than 75% of the decoded clip')
    if any(r['overlap'] is not None and r['overlap'] < .10 for r in rows):
        warnings.append('Some consecutive views have low ORB overlap; inspect registration')
    manifest = dict(schema='atlas-scan/1', calibration=None,
                    camera_source=dict(camera_key=camera_key,width=max(1,round(w*scale)),height=max(1,round(h*scale))),
                    source_kind='video', source_dimensions=[w,h], source_sha256=sha256(video),
                    timebase='media_frame_index_nominal_fps', nominal_fps=fps,
                    static_scene_operator_assertion=True, frame_count=count, keyframes=rows,
                    rejection_counts=dict(rejected), stop_reason='eof',
                    selection=dict(candidate_count=len(candidates), coverage_fraction=coverage,
                                   warnings=warnings, method='temporal_bins_orb_quality'))
    tmp = folder/'scan.json.tmp'
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    tmp.replace(folder/'scan.json')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--camera-key', required=True)
    p.add_argument('--max-keyframes', type=int, default=12)
    p.add_argument('--static-room', action='store_true', required=True)
    p.add_argument('--dashboard-preview', action='store_true')
    a = p.parse_args()
    collect_video(a.video, a.output, a.camera_key, a.max_keyframes, dashboard_preview=a.dashboard_preview)


if __name__ == '__main__':
    main()
