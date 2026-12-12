# Demo evidence and evaluation

[Run the demo](README.md) · [Case study](../../case-studies/peekabot.md)

## Evidence inventory

| Claim | Acceptable evidence | Publication status |
| --- | --- | --- |
| Identity-aware tracking | Recorded target enrollment, distractor/loss and verified return | Record and independently review |
| Active recovery | Real Studio recording, exported candidate/path and new-view identity outcome | Record and independently review |
| Atlas planning | Actual planner output with scene and pose provenance | Source available; publish matching scene/trace when cleared |
| Prediction improvement | Same-frame paired comparison against hold-last and previous policy | Reproduce from raw independently annotated trials |
| Runtime | Hardware, model, resolution, capture FPS, processed FPS and latency definitions | Re-run frozen pair and export logs |
| Software reliability | Both Python suites, cross-repo contract and UI checks | Run on the exact revisions; do not reuse old test totals as current |
| Object extension | Branch-specific real object selection and reacquisition evidence | Separate experimental branch; not part of the pinned demo |

## Matched experiment

Compare stationary-camera recovery against operator-guided recovery for short occlusion, long occlusion, reversal, distractor and blocked/no-route cases. Use matched geometry, target, lighting, capture configuration and identity thresholds. Include failures and censored trials; don't select only successful clips.

| Metric | Definition |
| --- | --- |
| Correct reacquisition | Independently correct identity confirmation after loss / evaluable trials |
| Time to reacquire | Loss timestamp to independently correct confirmation; also report time since reappearance |
| Wrong confirmation | Any false identity confirmation after loss / evaluable trials |
| Candidate generation latency | Time from planning trigger to accepted proposal; state clock and scope |
| Travel | Executed observer distance vs planned route, explicitly distinguish simulation |
| Spatial error and coverage | Estimated ground-plane location / uncertainty against independently measured truth |
| Inference throughput | Processed frames per second, distinct from capture and browser publish rates |
| Latency | Capture-to-evidence p50/p95; not sensor-to-display latency |

Preserve original run logs and ground-truth labels separately. Report denominators, failure counts, censoring and intervals, hardware, model and revision details. No numeric result is promoted until its source and denominator are checked.

## Trial capture manifest

For each published clip or result, record: demo ID; date; both full commit SHAs; hardware and OS; model checksums; input video/scene identifier and rights; resolution and rate; pose source; scenario; independent annotation method; metric definition; success/failure/censored status; source log path; editing notes.

The upstream [metrics toolkit](https://github.com/XinningHe/CIS5810-Peekabot/blob/f3fffe877aa86148a0c426c2322cc05d7e05aef0/peekabot_metrics_toolkit/README.md) and [commissioning gates](https://github.com/XinningHe/CIS5810-Peekabot/blob/f3fffe877aa86148a0c426c2322cc05d7e05aef0/docs/recovery/DEMO_COMMISSIONING.md) define the actual instrumentation and validation boundaries. The commissioning document refers to an earlier 5 s search setting; the frozen demo README describes a 30 s bounded search. Treat policy versions as separate experimental configurations.
