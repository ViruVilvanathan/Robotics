# Peekabot × Atlas — active perception and occlusion recovery

**University of Pennsylvania · CIS 5810 team project (Peekabot) · Personal robotics platform (Atlas)**

[Run the paired demo](../demos/peekabot-atlas/README.md) · [Peekabot source](https://github.com/XinningHe/CIS5810-Peekabot/tree/f3fffe877aa86148a0c426c2322cc05d7e05aef0) · [Atlas spatial backend](https://github.com/ViruVilvanathan/Robotics/tree/051e587aaa36dfe42863b3924277936d04d201c7/Atlas) · [Evaluation and demo evidence](../demos/peekabot-atlas/EVALUATION.md)

## Watch the real system

**[End-to-end Studio demonstration — 27.6 seconds](../demos/peekabot-atlas/media/end-to-end.mp4)**

The original class-presentation edit shows scene import, geometry inspection, camera placement, target enrollment, occlusion, candidate generation and reacquisition. The camera remains stationary and the target returns independently; it does not show an executed route.

[Identity with a distractor](../demos/peekabot-atlas/media/distractor-annotated.mp4) · [FOV exit and return](../demos/peekabot-atlas/media/fov-exit-return.mp4) · [Cross-environment tracking](../demos/peekabot-atlas/media/cross-environment.mp4) · [Viewpoint proposal](../demos/peekabot-atlas/media/viewpoint-proposal.mp4)

[All recorded demos and provenance](../demos/peekabot-atlas/media/README.md)

## From passive tracking to active recovery

A tracker can preserve a numerical ID without establishing that a person is the original target. When visibility is lost, a passive camera must wait for the target to return. The integrated prototype explores a different response: retain identity-aware evidence, maintain an estimated spatial belief, and propose a reachable viewpoint from which the observer may regain visibility.

```mermaid
flowchart LR
    subgraph Peekabot
        C[RGB camera] --> D[YOLO + ByteTrack]
        D --> I[OSNet identity verification]
        I --> E[Fresh approved footpoint]
    end
    subgraph Atlas
        E --> B[World-frame belief and covariance]
        G[Imported estimated voxel scene] --> B
        G --> V[Clearance and visibility queries]
        B --> V
        V --> R[Rank viewpoint and route candidates]
    end
    R --> U[Studio: advisory route]
    U --> H[Operator moves camera]
    H --> J[Confirm new pose and reacquire]
    J --> C
```

The last stage is operator-mediated: camera movement suspends spatial updates; the estimated workflow starts a fresh spatial belief after pose confirmation. This is not continuous localization or autonomous physical navigation.

## Two systems, distinct responsibilities

| Peekabot (team) | Atlas (personal) |
| --- | --- |
| Capture, detection, association, appearance verification and frame provenance | Estimated 3D scene, camera/world geometry and ground-plane measurement |
| Target enrollment and identity gate | Timestamped Kalman belief and covariance |
| Recovery supervision and Studio interaction | Voxel occupancy, free/occupied/unknown states, traversability and visibility |
| Evidence export and trial recording | Candidate viewpoint scoring, clearance-aware route planning and bounded search |

## Engineering evolution

| Stage | What changed | Evidence / source |
| --- | --- | --- |
| 1. Identity-aware tracking | Separate association from identity; guarded target rebinding, explicit recovery state machine | [Identity/motion/recovery branch](https://github.com/XinningHe/CIS5810-Peekabot/tree/feature/identity-motion-recovery) |
| 2. Motion estimation | Short-gap velocity fit, observed trails and short-horizon forecast; stationary-camera assumption | [Iteration 2](https://github.com/XinningHe/CIS5810-Peekabot/tree/feature/iteration2) |
| 3. Metric geometry experiments | Optional monocular surface depth and measured-floor tools; kept separate from the planner | [Iteration 3](https://github.com/XinningHe/CIS5810-Peekabot/tree/feature/iteration3) |
| 4. Atlas active perception | Estimated imported voxel scene, identity-gated ground-plane observations, world belief and visibility-based candidate ranking | [Integration branch](https://github.com/XinningHe/CIS5810-Peekabot/tree/integration/active-perception-stabilized) |
| 5. Paired Studio demo | Single browser workspace, pinned Atlas submodule, setup profiles, manually executed recovery and trial-segment recording | [Frozen demo source](https://github.com/XinningHe/CIS5810-Peekabot/tree/f3fffe877aa86148a0c426c2322cc05d7e05aef0) |
| Research extension | General-object tracking development branch; separate from the frozen person-demo claims | [Object branch](https://github.com/XinningHe/CIS5810-Peekabot/tree/228133b3ce2dc0c26fa1151b3abd6cd5deaf2dde) |

These are capability milestones, not a claim that each improves measured accuracy.

## My contributions

I developed Atlas as a personal robotics platform and worked on Peekabot's recovery supervision, planning, perception-to-recovery integration, browser workflow and evaluation tooling. My contribution to the paired system includes integrating Atlas's spatial backend with the perception evidence contract and the operator-guided recovery workflow. Xinning He contributed the initial detector; Colin contributed the baseline tracker, target memory and image-motion predictor. Peekabot is a collaborative course project and uses pretrained third-party models.

## Technical implementation

- [Perception pipeline](https://github.com/XinningHe/CIS5810-Peekabot/blob/f3fffe877aa86148a0c426c2322cc05d7e05aef0/peekabot/web/pipeline.py), [identity verifier](https://github.com/XinningHe/CIS5810-Peekabot/blob/f3fffe877aa86148a0c426c2322cc05d7e05aef0/peekabot/identity/verifier.py), [evidence contract](https://github.com/XinningHe/CIS5810-Peekabot/blob/f3fffe877aa86148a0c426c2322cc05d7e05aef0/peekabot/recovery/atlas_evidence.py).
- [Atlas geometry](https://github.com/ViruVilvanathan/Robotics/blob/051e587aaa36dfe42863b3924277936d04d201c7/Atlas/src/atlas/perception/geometry.py), [belief](https://github.com/ViruVilvanathan/Robotics/blob/051e587aaa36dfe42863b3924277936d04d201c7/Atlas/src/atlas/perception/belief.py), [occupancy grid](https://github.com/ViruVilvanathan/Robotics/blob/051e587aaa36dfe42863b3924277936d04d201c7/Atlas/src/atlas/perception/grid.py), [planner](https://github.com/ViruVilvanathan/Robotics/blob/051e587aaa36dfe42863b3924277936d04d201c7/Atlas/src/atlas/perception/planner.py), [evidence runtime](https://github.com/ViruVilvanathan/Robotics/blob/051e587aaa36dfe42863b3924277936d04d201c7/Atlas/src/atlas/perception/evidence_runtime.py).
- [Studio](https://github.com/XinningHe/CIS5810-Peekabot/tree/f3fffe877aa86148a0c426c2322cc05d7e05aef0/peekabot/web/static/studio), [scene contract](https://github.com/XinningHe/CIS5810-Peekabot/blob/f3fffe877aa86148a0c426c2322cc05d7e05aef0/docs/recovery/PEEKABOT_STUDIO.md), [metrics toolkit](https://github.com/XinningHe/CIS5810-Peekabot/tree/f3fffe877aa86148a0c426c2322cc05d7e05aef0/peekabot_metrics_toolkit).

The frozen demo uses a 1.5 s short trajectory and a bounded 30 s estimated search; these are configured horizons, not measured recovery times. Visibility utility is a proxy, not calibrated information gain. Unknown voxels are not treated as free. The scene, camera pose, scale, footpoint proxy and uncertainty remain estimates.

## Evidence

The earlier public [Peekabot showcase](https://github.com/ViruVilvanathan/peekabot) contains an explicitly illustrative concept animation and earlier baseline architecture. The integrated source is now publicly readable. The current demo requires an imported scene and a local camera; it is not a hosted browser application.

### Recorded class-demo findings (December 5–6, 2026)

| Result | Interpretation |
| --- | --- |
| **3/3** final-version stationary-camera trials produced a viewpoint proposal; mean loss-to-publication **1.41 s** | Proposal generation, not executed recovery |
| **4.04 s** longest logged MATCH-to-MATCH gap across three scripted stress scenarios | Same enrolled identity in system logs; not independent identity ground truth |
| **253/269 (94.1%)** accepted projections in walkable space | Map consistency, not localization accuracy |
| **143 px vs 96 px** mean return-center residual for constant-velocity vs hold-last (12 eligible gaps) | Prediction underperformed hold-last; next detected center is not independent ground truth |

These results are reported from the final course presentation's recorded logs and speaker notes. They have not been recomputed in this portfolio update, are not a single pooled trial cohort, and are not claims of closed-loop recovery. The negative prediction result and earlier depth pilot are useful engineering findings, not omitted failures.

See the [evidence guide](../demos/peekabot-atlas/EVALUATION.md) for the distinction between source-reported engineering checks, real camera data, independently reviewed results and simulation. No new accuracy or physical navigation benchmark is claimed here.

[Back to portfolio](../README.md)
