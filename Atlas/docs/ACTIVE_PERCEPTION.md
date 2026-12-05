# Active 3D perception: experimental commissioning guide

Status: software prototype, not physical validation. No real room reconstruction, Apple MPS throughput, camera pose accuracy, autonomous movement, or recovery improvement has been established by the CI suite. Keep all recordings, maps, models, and logs outside this repository.

## 1. Native setup

Use an arm64 Python 3.11 interpreter and confirm `uname -m` and `python3.11 -c 'import platform;print(platform.machine())'` both report arm64. In Atlas:

```sh
git fetch origin
git switch --track origin/feature/uncertainty-aware-active-perception
cd Atlas
python3.11 -m venv .venv-active
source .venv-active/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev,perception]'
python -m pytest -v
python -m atlas.sim.cli --config examples/two_robots.json --headless --steps 10
mkdir -p "$HOME/atlas-experiments"
python -m pip freeze > "$HOME/atlas-experiments/atlas-env.txt"
```

Use `git switch feature/uncertainty-aware-active-perception` instead if the branch already exists. Run the identity service separately, with its own native environment and existing test/setup instructions. Do not open the webcam from both processes at once. The live viewer is a read-only loopback client, not the camera owner.

## 2. Camera calibration and acquisition

Obtain an explicit camera calibration JSON (schema `peekabot-intrinsics/1`, camera_key, calibration_id, width, height, flattened K, OpenCV distortion coefficients, distortion_model=opencv). Use measured checkerboard square spacing and several tilted views spanning the image. Verify reprojection errors and hold out calibration images. Record the camera index, resolution, and crop/zoom settings; do not use guessed focal length.

Place surveyed physical markers on walls and floor before the scan. Separate alignment landmarks from independent evaluation landmarks. Prefer 6+ fit landmarks spanning multiple depths and heights, plus 4+ holdout landmarks. Define an origin and two perpendicular floor axes in metres; +Z is up. Remove people and other moving objects for the scan. Slowly translate the camera around the room; rotation alone does not create parallax.

```sh
E="$HOME/atlas-experiments"
python -m atlas.perception.capture --camera 0 --camera-key webcam:0 \
  --calibration "$E/camera.json" --output "$E/scan01" \
  --max-keyframes 12 --max-seconds 90 --preview --static-room
```

Inspect every keyframe and scan.json. The acquisition rejects low texture, blur, insufficient overlap and redundancy; apparent image displacement is NOT verified parallax. A static room is an operator assertion; dynamic-object segmentation is not implemented.

## 3. Learned reconstruction in a separate environment

Use the official MapAnything Apache checkpoint, not the noncommercial checkpoint. Official MPS support was introduced at revision f7ebafb. Start with the pinned source revision and verify upstream instructions for installing its dependencies on the actual Mac. Use a separate environment to avoid its headless OpenCV package conflicting with live GUI OpenCV.

```sh
ATLAS="$PWD"
E="$HOME/atlas-experiments"
git clone https://github.com/facebookresearch/map-anything.git "$E/map-anything"
git -C "$E/map-anything" checkout f7ebafb
python3.11 -m venv "$E/recon-env"
source "$E/recon-env/bin/activate"
python -m pip install -U pip
python -m pip install -e "$E/map-anything"
python -m pip install -e "$ATLAS" huggingface_hub
python -c 'import platform,torch;print(platform.machine(),torch.__version__,torch.backends.mps.is_available())'
python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("facebook/map-anything-apache").sha)' > "$E/mapanything-model-revision.txt"
hf download facebook/map-anything-apache --revision "$(cat "$E/mapanything-model-revision.txt")" --local-dir "$E/mapanything-apache"
python -m pip freeze > "$E/reconstruction-env.txt"
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m atlas.perception.reconstruct mapanything \
 --scan "$E/scan01" --source "$E/map-anything" --revision f7ebafb \
 --model-dir "$E/mapanything-apache" --device mps --output "$E/raw-mps.npz"
```

If MPS fails, retain the traceback and explicitly rerun with --device cpu and a different output file. No silent fallback. The adapter checks parameter devices and records output tensor devices, checkpoint hashes, precision and inference wall time. That is not a complete kernel-level placement trace; profile unsupported operators separately. Model dependencies may require pre-downloading auxiliary weights before offline execution; do not weaken offline guarantees without documenting hashes. Run the same command on CPU with `/usr/bin/time -l` before the interpreter for peak process RSS (not GPU peak memory). Compare identical scan inputs, anchor residuals, and coverage, not just visual appearance. Neither environment lock nor the upstream adapter has yet been validated on hardware.

## 4. Metric frame and occupancy

In a local Python console inspect the processed RGB view images and choose the pixels for the independently surveyed landmarks. These are processed view pixels, NOT raw camera image pixels.

```python
from atlas.perception.scene import SceneBundle
import matplotlib.pyplot as plt
b=SceneBundle.load("/absolute/path/raw-mps.npz")
plt.imshow(b.rgb[0]); plt.show()
```

Create anchors.json with `fit` and `holdout` arrays. Each entry has `view` (zero-based image index), `u`, `v` (integer column/row), and `world_xyz_m` (three measured coordinates). Never reuse the same physical landmark between fit and holdout. The actual measurements must be supplied by the operator; no sample fabricated coordinates are provided.

```sh
python -m atlas.perception.reconstruct align --input "$E/raw-mps.npz" \
 --anchors "$E/anchors.json" --output "$E/scene01.npz"
python -m atlas.perception.reconstruct ply --input "$E/scene01.npz" --output "$E/scene01.ply"
```

A failure in the held-out gate disables metric downstream use. Passing the gate is evidence about those landmarks only, not certification of all surfaces. Inspect the PLY in a local point cloud viewer. Independently survey obstacle heights, camera test positions and floor flatness. The surveyed floor defines z=0; automatic floor fitting is not yet implemented.

Reactivate the Atlas environment. Supply measured room bounds including all scan camera centres (the numbers below are EXAMPLE bounds, replace them):

```sh
source "$ATLAS/.venv-active/bin/activate"
python -m atlas.perception.live voxels --scene "$E/scene01.npz" \
 --lower 0 0 -.15 --upper 5 4 3 --resolution .15 --stride 8 --output "$E/voxels01.npz"
```

Missing evidence stays unknown; occupied overrides free; free requires two distinct view rays. If there is no traversable connected region, inspect scan coverage and collect additional evidence; do not convert unknown to free to force a route.

## 5. Stationary live test

Start the existing identity dashboard bound to 127.0.0.1:8000 in its own process. Start the calibrated webcam, enable stationary camera mode and select a target. Use CPU first if model GPU operators fail. Confirm identity-approved binding and fresh observed frames. In a second terminal, from Atlas:

```sh
source .venv-active/bin/activate
E="$HOME/atlas-experiments"
python -m atlas.perception.live live --scene "$E/scene01.npz" --voxels "$E/voxels01.npz" \
 --calibration "$E/camera.json" --robot-xy 1.2 1.2 --robot-yaw 0 \
 --log "$E/trial01.jsonl"
```

Replace example simulated base pose and camera height with actual trial configuration. Viewer starts with footpoint measurements disabled; press f in the figure only during a full-body trial when the feet are visible. Turn this assumption off before partial-foot occlusion or camera movement. This operator gate is not a pose detector and limits the scientific claims possible. The observer uses image-token-matched frame metadata, current identity and approved binding, observed detection, exact timestamp, calibrated image geometry, and real PnP; it rejects failed observations. The overlay shows planned paths only, not simulated dynamics or verified physical execution. No direct actuation. When moving camera, pause stationary mode and reacquire at the new viewpoint; log measured actual pose independently. Current prototype reinitializes after expiry; longer recovery is unvalidated.

## 6. Validation gates

- Gate A: old and integrated tests, including CPU baseline on both projects.
- Gate B: fixed-frame CPU/MPS model inference and output consistency; then same input concurrent inference. Record warmup, p50/p95, RSS, MPS allocator snapshots, device versions, failures and fallback.
- Gate C: same scan learned vs COLMAP CPU sparse SfM. Use identical raw images/intrinsics, record registration count, held-out camera-pose errors and metric landmark errors. COLMAP monocular sparse scale requires surveyed similarity alignment. Dense comparison is deferred; do not compare sparse point count to dense completeness as an accuracy metric.
- Gate D: independently surveyed target trajectories (e.g., overhead reference camera plus measured floor markers, synchronized with visible flash). No ground-truth coordinates in the runtime estimator. Label visibility/identity separately.
- Gate E: matched repetitions hold-last, random walk, original pixel predictor, world CV filter. Report ADE/FDE at 0.5/1.0/1.5 s and ellipse coverage by horizon, including failure and unavailable denominators.
- Gate F: compare passive, shortest-path and belief visibility planner with identical time budgets. Log expected versus actual arrival, path length, collision-check failures, reidentification outcomes and censored recovery latency. Only count information gain after a measured observation update.

Open gaps: actual native-Mac dependency lock and measured performance; automatic dynamic masking and feet detection; full map and camera covariance calibration; depth/footpoint fusion; robust sparse geometric reconstruction adapter; constrained/multimodal beliefs and negative evidence; full camera/robot extrinsic calibration; integrated simulator path following, recorded replay and 3D unified UI; independent physical trials. Gaussian ellipse and visibility fraction are model outputs, not calibrated probability of success. Approximate ray sampling is not a certified swept-volume collision check. Single-source Dijkstra is used for many candidate destinations instead of repeated A*. Short prediction horizon is deliberate: the operator-assisted viewer caps travel by remaining belief time. Do not extrapolate arbitrarily to make a demo work.
