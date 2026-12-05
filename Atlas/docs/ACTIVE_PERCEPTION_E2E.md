# Active perception E2E experimental branch

Status: implementation candidate, not a verified physical demo. Existing MapAnything adapter, scene alignment, voxel map, Kalman filter and planner are reused. This branch adds surveyed PnP, per-frame evidence ingestion and JSONL belief/plan output. The existing simulator is preserved; the new belief output is not yet wired into its viewer.

## Native environment
Use arm64 Python 3.11 and a dedicated venv. Run from Atlas:
```sh
uname -m
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' 'opencv-python==4.11.0.86'
python -m pytest -ra
```
Install upstream MapAnything and its checkpoint in a separately pinned, compatible environment; this branch does not certify upstream MPS operation. Record pip freeze and exact checkpoint/source hashes. Do not enable silent PyTorch MPS fallbacks for the first benchmark.

## Static scan and map
Supply measured camera calibration (peekabot-intrinsics/1, OpenCV K/distortion, width, height, calibration_id, camera_key). Scan an empty room, with translational parallax, at matching resolution:
```sh
python -m atlas.perception.capture --camera 0 --camera-key webcam --calibration calibration.json --output scan --max-keyframes 12 --preview --static-room
python -m atlas.perception.reconstruct mapanything --scan scan --source /path/to/mapanything --revision YOUR_PINNED_SHA --model-dir /path/to/model --device auto --output raw.npz
python -m atlas.perception.reconstruct align --input raw.npz --anchors anchors.json --output metric.npz
python -m atlas.perception.reconstruct ply --input metric.npz --output room.ply
python -m atlas.perception.evidence_runtime grid --scene metric.npz --lower -2 -2 0 --upper 6 6 3 --output voxels.npz
```
Replace example bounds with measured room bounds containing all scan cameras. Fit anchors: >=4 noncollinear surveyed landmarks, separate >=2 held-out landmarks, in processed-view pixel coordinates. See scene.align for format: {"fit":[{"view":0,"u":10,"v":20,"world_xyz_m":[...]}],"holdout":[...]}. No metric planning if held-out check fails. Inspect PLY and voxel state before using. Unknown is not free; no physical safety certification. Dynamic exclusion is operator assertion, not automatic segmentation.

## Physical pose
Start the Peekabot browser pipeline using the companion feature/active-perception-e2e branch. Use its real source ID (webcam:RUN_ID) from the episode log. Declare stationary only after fixing the camera; do not move the camera after measuring the pose. Calibrate floor in the existing Peekabot UI and explicitly enable the feet-visible proxy. A bounding-box bottom is only a proxy; disable it when feet are not reliably visible.
Collect >=6 noncoplanar fit and >=3 independent held-out surveyed world landmarks with raw pixel coordinates in this actual camera image. landmarks.json format: {"fit":[{"world_xyz_m":[...],"uv":[...]}],"holdout":[...]}. Use same surveyed world as scene alignment.
```sh
python -m atlas.perception.localize --scene metric.npz --calibration calibration.json --landmarks landmarks.json --source-id webcam:RUN_ID --translation-sigma-m 0.05 --rotation-sigma-rad 0.03 --pixel-sigma 8 --output pose.json
```
Noise values are examples, not measured uncertainties. Replace with experimentally justified values. Held-out reprojection is not an independent metric pose error measurement.

## Evidence stream
Select a person in Peekabot. Replay the episode to debug the estimator:
```sh
python -m atlas.perception.evidence_runtime consume --scene metric.npz --voxels voxels.npz --camera pose.json --mode replay --robot-xy 1 1 < /path/to/browser-RUN_ID.system.jsonl > beliefs.jsonl
```
For live use on the same host:
```sh
tail -n 0 -F /path/to/browser-RUN_ID.system.jsonl | python -m atlas.perception.evidence_runtime consume --scene metric.npz --voxels voxels.npz --camera pose.json --mode live --robot-xy 1 1
```
Replace robot XY with measured/specified simulated initial pose. Omit it to disable planning. The clock must be shared for live freshness checks. No synthetic observations. A fixed camera pose is invalidated after a moving declaration. Use a new localized session after moving; cross-session belief continuity is not implemented. Live output updates on frame events, not an independent watchdog: do not treat the last output as current if acquisition stalls. Plans are simulation only, throttled, and bounded by 1.5 s from last observation; empty candidate lists are legitimate outcomes. Proxy visibility is not calibrated expected information gain.

## Validation remaining
Run both repositories' tests; record CPU/MPS model devices, checkpoint hashes, synchronized latency, output error and concurrent memory. Test actual camera and ground truth independently (surveyed locations, occlusions, distractors, calibration/pose failures). Ground truth must not feed estimator. Need markerless relocalization, geometric baseline, dynamic masking, uncertainty calibration, comparative experiments, moving-camera continuity, and unified UI before declaring the original milestone complete.
