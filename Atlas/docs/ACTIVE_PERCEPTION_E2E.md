# Active perception E2E experimental branch

Atlas owns scene geometry, the metric map, physical pose estimation, the target belief and simulated recovery motion. Peekabot owns camera frames, inference, enrollment and identity-approved detections. The unified workstation is at `/active-perception` in Peekabot. Physical accuracy and recovery improvement require independent measurements.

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
Scan an empty, static room with translational parallax. Omit `--calibration` for image-only reconstruction. Supply measured calibration to undistort the images and give the backend measured intrinsics. The scan records the actual frame dimensions in both modes.

```sh
python -m atlas.perception.capture --camera 0 --camera-key webcam:0 --output scan --max-keyframes 12 --preview --static-room
python -m atlas.perception.reconstruct mapanything --scan scan --source /path/to/mapanything --revision YOUR_PINNED_SHA --model-dir /path/to/model --device auto --output raw.npz
python -m atlas.perception.reconstruct align --input raw.npz --anchors anchors.json --output metric.npz
python -m atlas.perception.reconstruct ply --input metric.npz --output room.ply
python -m atlas.perception.evidence_runtime grid --scene metric.npz --lower -2 -2 0 --upper 6 6 3 --output voxels.npz
```
Replace example bounds with measured room bounds containing all scan cameras. Fit anchors: >=4 noncollinear surveyed landmarks, separate >=2 held-out landmarks, in processed-view pixel coordinates. See scene.align for format: {"fit":[{"view":0,"u":10,"v":20,"world_xyz_m":[...]}],"holdout":[...]}. No metric planning if held-out check fails. Inspect PLY and voxel state before using. Unknown is not free; no physical safety certification. Dynamic exclusion is operator assertion, not automatic segmentation.

Reconstruction starts in the model coordinate frame. Atlas aligns it to a right-handed surveyed world in metres, with +Z up and floor Z=0. `T_WC` transforms OpenCV camera coordinates (+X right, +Y down, +Z forward) to that world. The live physical pose requires the webcam's measured intrinsics and current dimensions. Robot X, Y and yaw describe a separate simulated state in the surveyed world.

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
Set robot XY and yaw to the simulated initial pose to enable planning. The workstation can execute the best fresh path at 0.6 m/s and turn at 1.5 rad/s. It displays the simulated pose separately from the physical camera pose. The planning horizon remains 1.5 s from the last accepted observation. Candidate visibility is a proxy with uncalibrated detection and identity probabilities.

Declare camera motion before moving, then declare stationary and localize the camera again. The workstation can restore the last observed posterior when the map, calibration, webcam run, episode and enrollment match. It uses the capture timestamp and preserves the original observation count until another accepted measurement arrives. After 1.5 s without evidence the world belief becomes unknown and a later observation initializes a new posterior. A new webcam run or enrollment requires new observations. Live output advances with frame events, so a stalled stream loses freshness.

## Validation remaining
Run both repositories' tests; record CPU/MPS model devices, checkpoint hashes, synchronized latency, output error and concurrent memory. Test actual camera and ground truth independently (surveyed locations, occlusions, distractors, calibration/pose failures). Ground truth must not feed estimator. Need markerless relocalization, geometric baseline, dynamic masking, uncertainty calibration, comparative experiments, moving-camera continuity, and unified UI before declaring the original milestone complete.
