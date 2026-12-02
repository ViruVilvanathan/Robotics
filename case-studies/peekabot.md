# Peekabot — Identity-aware target recovery under visual occlusion

**Fall 2026 · University of Pennsylvania · Computer Vision team project**

[Development branch and source](https://github.com/XinningHe/CIS5810-Peekabot/tree/feature/identity-motion-recovery) · [Return to portfolio](../README.md)

## Engineering problem

A tracker can assign a new identifier to a person following occlusion. A selected-person tracking system therefore needs to distinguish short-term association from evidence that the same person has returned, decide when to stop trusting a track, and guide recovery when line of sight is lost.

![Peekabot pipeline](../portfolio-assets/peekabot-pipeline.svg)

The prototype integrates pretrained YOLO11, ByteTrack and OSNet with an identity-approved observation history, short-horizon prediction and recovery supervision. A supplied metric map and target position allow viewpoint selection and collision-checked A* route generation.

## My engineering contributions

- Recovery supervision and state-transition logic.
- Line-of-sight viewpoint selection and known-map path planning.
- Integration of perception evidence with the recovery controller and browser workflow.
- Recovery evaluation design and system logging.

The detection, association, identity and motion-prediction components are team work and use existing models/algorithms; these are not claims of independently training or inventing them.

## Recovery behavior

```mermaid
flowchart TD
    A[Selected target and current evidence] --> B{Identity confirmed?}
    B -->|Yes| C[Track approved target]
    B -->|No or uncertain| D[Hold / verify]
    C -->|Target lost| D
    D --> E{Recovery guidance feasible?}
    E -->|Yes| F[Select visible viewpoint and A* route]
    E -->|No| G[Declare no plan or loss]
    F --> H[Operator follows guidance]
    H --> A
```

Conceptual recovery lifecycle, not a complete state-transition specification. The image predictor uses pixel coordinates and assumes a stationary camera; the planner uses supplied world coordinates. There is no validated image-to-world conversion between these systems.

## Evidence

| Evidence | Scope |
| --- | --- |
| 188 passing Python tests; one optional browser test skipped | Documented team project suite at midterm; software contracts and integration |
| Simulated recovery and browser integration checks | Controlled synthetic inputs and map guidance |
| Real camera smoke test | Acquisition/inference only; not a physical recovery benchmark |
| Recording and evaluation tooling | Independent labels, synchronized evidence and forecast comparisons |

The project currently supports **operator-guided recovery**, not closed-loop physical robot navigation. Aggregate selected-person accuracy, generalized recovery rate, physical route completion and end-to-end latency require further evaluation.

## Next evidence to add

- A captioned screen recording showing enrollment, occlusion and recovery guidance.
- Independently labeled recovery trials with correct-reacquisition rate and delay.
- Forecast-error comparison against holding the last observed location.

[Source and run instructions](https://github.com/XinningHe/CIS5810-Peekabot/blob/feature/identity-motion-recovery/README.md)
