# Run Peekabot × Atlas

**A reproducible local demo of identity-aware perception and geometry-assisted recovery.**

[Project case study](../../case-studies/peekabot.md) · [Evaluation](EVALUATION.md) · [Upstream demo instructions](https://github.com/XinningHe/CIS5810-Peekabot/blob/f3fffe877aa86148a0c426c2322cc05d7e05aef0/README.md)

## Watch first

[Watch the 27.6 s end-to-end demo](media/end-to-end.mp4) · [All recorded clips](media/README.md) · [Local HTML video gallery](gallery.html)

The actual presentation footage is included. Open `gallery.html` in a browser from your local clone to play the videos together; no Python environment is needed to watch. Live software reproduction remains a separate step.

## 1. Frozen source pair

| Project | Revision |
| --- | --- |
| Peekabot team repository | [`f3fffe877aa86148a0c426c2322cc05d7e05aef0`](https://github.com/XinningHe/CIS5810-Peekabot/commit/f3fffe877aa86148a0c426c2322cc05d7e05aef0) |
| Atlas companion submodule | [`051e587aaa36dfe42863b3924277936d04d201c7`](https://github.com/ViruVilvanathan/Robotics/commit/051e587aaa36dfe42863b3924277936d04d201c7) |

The Peekabot gitlink pins Atlas to the second revision. Do not independently check out a floating Atlas branch inside the submodule.

## 2. Launch on a workstation

Install native Python 3.11, Git and the platform prerequisites in the upstream README. Apple Silicon, Intel Mac and Linux x86-64 setup profiles are described upstream; Intel/Linux require first-run hardware validation. Grant camera access to the terminal.

From this portfolio repository:

```bash
bash demos/peekabot-atlas/run.sh prepare
bash demos/peekabot-atlas/run.sh setup
bash demos/peekabot-atlas/run.sh launch
```

The helper clones into `~/peekabot-atlas-demo` by default (override with PEEKABOT_DEMO_DIR), checks out the frozen revision, initializes the pinned submodule and verifies both SHAs. Setup runs the upstream installer; launch starts the actual Studio, not an emulation. Review the upstream setup script before running it. The helper never overwrites an existing conflicting checkout or silently switches revisions.

Open http://localhost:8000/peekabot after launch. The browser is a local UI; GitHub Pages cannot run the Python inference service.

## 3. Prepare scene and camera

The Studio expects a data-only prepared scene ZIP (64 MiB maximum), containing `scene_external.npz` and `voxels_demo.npz`. Raw GLB or video is not a direct import. Follow the [scene format](https://github.com/XinningHe/CIS5810-Peekabot/blob/f3fffe877aa86148a0c426c2322cc05d7e05aef0/docs/recovery/PEEKABOT_STUDIO.md) and [offline reconstruction workflow](https://github.com/ViruVilvanathan/Robotics/blob/051e587aaa36dfe42863b3924277936d04d201c7/Atlas/docs/ACTIVE_PERCEPTION_E2E.md). No redistributable scene archive has been verified in the frozen source tree; supply your own prepared scene.

1. Import the scene; wait for the planning grid.
2. Start the camera, select an allowed cell, enter heading/height/tilt/FOV and confirm the assumed stationary pose.
3. Enter standing height and enable the feet-visible proxy only for an appropriate full-body observation; enroll a consenting subject from the analyzed image.
4. Establish an identity-approved track and spatial belief before inducing occlusion.
5. Observe loss, belief/uncertainty, mapped blocker hypothesis and any accepted viewpoint and route.
6. Declare camera moving, reposition manually only when safe, confirm the new pose, and look for verified reacquisition. If no route or target is recovered, show the failure honestly.
7. Export the trial ZIP, segment annotations and belief/episode logs.

## 4. Portfolio demo cut (target 75–90 seconds)

| Time | Actual screen or physical footage | Narration / caption |
| --- | --- | --- |
| 0–8 s | Wide shot of the physical scene and consenting target | A fixed viewpoint loses visual information under occlusion. |
| 8–20 s | Real Studio enrollment and identity evidence | Identity approval is separate from the track ID. |
| 20–35 s | Target goes behind an obstacle; show live loss state and estimate | No new visual observation is invented. |
| 35–50 s | Imported geometry, uncertainty and accepted recovery candidate | Atlas evaluates visibility and travel feasibility. |
| 50–68 s | Declare moving, show manual camera relocation, confirm new pose | The operator executes the advisory route; old pose is invalidated. |
| 68–80 s | Reappearance and verified identity (or documented failure) | Recovery requires new evidence. |
| 80–90 s | Source revisions, measured metrics if independently scored, credits | Reproducible source; separate estimated geometry from measured outcomes. |

### Existing footage inventory — reuse rather than re-record where appropriate

The final class-demo speaker notes identify these already recorded development sequences. Original capture and inference are asynchronous; do not present the existing cropped previews as exact-frame overlays.

| Archive / segment | Candidate excerpt | Accurate caption |
| --- | --- | --- |
| 02-50-09, recording-0001 | 37.7–43.2 s | Stationary camera: field-of-view exit and return |
| 02-12-16, recording-0001 | 37–45 s | Distractor sequence: same enrolled UID across track IDs 7, 16, 19; sampled appearance scores |
| 03-02-45 | Logged MATCH frames 1547 and 1668 | Track ID 11→14, 4.039 s gap; return cosine 0.801 |
| 02-57-18, recording-0001 | 39–44.8 s | Atlas proposes a route; target returns independently, route not executed |
| 04:44:45 hallway trial | Logged planned route | Actual candidate output, not physical execution |

Use the cleared original footage and log metadata for a short first portfolio cut. A new physically executed, consented recovery trial is required for the full end-to-end claim; the archived proposal-only clip does not establish that benefit.

Create three additional short clips: (a) person-ID persistence with a distractor, (b) geometry/visibility planning in the 3D scene, (c) Atlas's independent navigation simulator. Capture general-object tracking only on its separate development branch after confirming its setup and data.

## 5. Validation commands

Run these inside the prepared upstream checkout after setup:

```bash
.venv-runtime/bin/python -m pytest -ra
.active-perception/atlas-venv/bin/python -m pytest vendor/robotics/Atlas/tests -ra
npm ci
npx playwright install chromium
npm run test:unit
.venv-runtime/bin/python scripts/run_integration_checks.py --browser
```

For a real paired contract test, use the isolated common Python environment described in the upstream README. Browser smoke checks mock APIs; they do not establish camera or recovery accuracy.

## 6. Publish only verified assets

Use a consenting participant and a scene that can be made public. Keep raw video and biometric reference crops private unless explicitly cleared. The existing edited presentation videos are now included under media/; a fresh runtime screenshot or physical-recovery video should be added only after recording and review. Label simulated, rendered and recorded views distinctly. Keep the existing [concept animation](https://github.com/ViruVilvanathan/peekabot/blob/main/assets/peekabot-concept.gif) historical and explicitly illustrative.

The code is publicly readable, but an explicit license was not located in the reviewed Peekabot demo or default branch. This portfolio links to the canonical source; it does not redistribute team code or model weights.
