# Recorded demonstration gallery

[Case study](../../../case-studies/peekabot.md) · [Run instructions](../README.md)

These are the actual edited class-presentation MP4s, extracted directly from the embedded Drive video objects, not generated replacements. Five distinct clips are presented below; a second cut of the distractor sequence is retained for provenance. Each MP4 is stored in this repository. Use the file's raw/download control if GitHub does not play it inline. For a continuous playable gallery, open [gallery.html](../gallery.html) locally after cloning.

| Clip | Duration | What it demonstrates |
| --- | ---: | --- |
| [End-to-end Studio demonstration](end-to-end.mp4) | 27.6 s | Scene import, geometry inspection, assumed camera pose, enrollment, occlusion, candidate proposal and reacquisition; stationary camera, target returns independently. Some setup/tracking sections are sped up as labeled. |
| [Identity verification with a distractor](distractor-annotated.mp4) | 8.0 s | Annotated development sequence; appearance-score samples from logs; camera preview is asynchronous. |
| [Field-of-view exit and return](fov-exit-return.mp4) | 5.5 s | Stationary-camera development excerpt, original speed; not physical route execution. |
| [Tracking across reconstructed environments](cross-environment.mp4) | 16.5 s | Visible tracking in two additional reconstructed rooms; not a localization accuracy test. |
| [Viewpoint proposal under occlusion](viewpoint-proposal.mp4) | 5.9 s | Logged proposal, original-speed excerpt; target returns independently and the route is not executed. |
| [Distractor test (original class cut)](distractor-original.mp4) | 8.0 s | Original unannotated class-deck excerpt; same sequence as the annotated cut, not an additional trial. |

**Flagship:** the end-to-end recording demonstrates the software pipeline, not autonomous physical motion or causal recovery benefit. The original captions explicitly distinguish assumed pose, edited setup playback, and independent target return.

The [media manifest](manifest.json) records original Drive IDs, slide numbers, durations, source SHA-256 and exact Git blob IDs. The SHA-256 checksums of the fetched files and their locally computed Git blob IDs matched the Drive metadata and GitHub blob creation results. Source videos were already link-accessible; no Drive sharing permissions were changed. Preserve participant consent and do not repurpose the recordings for biometric datasets.
