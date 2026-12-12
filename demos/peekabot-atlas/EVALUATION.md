# Demo evidence and evaluation

[Run the demo](README.md) · [Case study](../../case-studies/peekabot.md)

## Evidence inventory

| Claim | Acceptable evidence | Publication status |
| --- | --- | --- |
| Identity-aware tracking | Recorded target enrollment, distractor/loss and verified return | Presentation clips available; independent review remains separate |
| Active recovery | Real Studio recording, exported candidate/path and new-view identity outcome | Proposal and independent target return recorded; executed route remains unverified |
| Atlas planning | Actual planner output with scene and pose provenance | Source available; publish matching scene/trace when cleared |
| Prediction improvement | Same-frame paired comparison against hold-last and previous policy | Reproduce from raw independently annotated trials |
| Runtime | Hardware, model, resolution, capture FPS, processed FPS and latency definitions | Re-run frozen pair and export logs |
| Software reliability | Both Python suites, cross-repo contract and UI checks | Run on the exact revisions; do not reuse old test totals as current |
| Object extension | Branch-specific real object selection and reacquisition evidence | Separate experimental branch; not part of the pinned demo |

[Recorded presentation media](media/README.md) is included in this repository, with a checksum manifest. Those edited clips are not a complete raw-data package.

## Historical measured findings — distinct cohorts

The final CIS 5810 presentation (December 5–6 recordings and inference/Atlas logs) reports the following. These are historical, source-reported results, not a rerun of the pinned pair. Raw logs and participant media have not been cleared for redistribution.

| Subset | Reported finding | Boundary |
| --- | --- | --- |
| Final viewpoint trials, n=3 | Loss-capture to publication: 1.422, 1.355, 1.441 s; mean 1.406 s; all produced a plan | Stationary observer, no executed route |
| Scripted FOV exit / short occlusion / reversal | MATCH returned in all three; maximum bounded gap 4.039 s | Runtime identity decisions, not independently labeled correctness |
| Final accepted spatial projections | 253/269 (94.1%) in walkable space | Geometry consistency, not ground-truth error |
| Valid forecast immediately before return, 12 gaps ≥0.25 s | Mean 143.075 px vs 96.212 px hold-last; forecast better 3/12 | Residual to next detected center, excludes expired predictions |
| Earlier workbook, commit 0efafd1 | 9/9 loss/reappearance trials recovered; 2 trials had wrong confirmations; 3 continuous trials separately | Incomplete original raw evidence; do not pool with final trials |
| Earlier motion replay, two selected continuous histories | Mean adjacent heading-change 7.57°→3.07° and 3.05°→1.50° | Smoother heading only; unblinded segment selection, no future ground truth |
| Mug depth pilot, 5 paired images at one placement | 364 vs 518 input: MAE 0.331 vs 0.197 m; median CPU inference 2.037 vs 6.481 s against 0.59 m iPhone reference | One correlated placement, approximate reference; no live-ranging claim |

The later exploratory recovery runs include disputed labels and a failure to reacquire after 15.07 s of reappearance in one AI-reviewed interval. Human verification was pending; do not calculate a pooled rate. The depth pilot showed the reason to keep learned metric depth separate from recovery planning until independently validated. The 22 heterogeneous trials mentioned in the final presentation are not a valid success-rate denominator.

Internal evidence references: *Peekabot — CIS 5810 Final Demo*, speaker notes on identity, motion and experimental results; *Peekabot Results — Evidence Index and Reference Corrections* (Nov 20); *Peekabot — Mug Depth Evaluation, Hardware and Architecture Decision*. Preserve the original archives privately; publish an anonymized, checksum-linked result table and appropriate raw evidence only with consent.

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

Preserve original run logs and ground-truth labels separately. Report denominators, failure counts, censoring and intervals, hardware, model and revision details. Historical numbers above retain their source-reported scope; independently re-score raw artifacts before treating them as reproducible benchmarks.

## Trial capture manifest

For each published clip or result, record: demo ID; date; both full commit SHAs; hardware and OS; model checksums; input video/scene identifier and rights; resolution and rate; pose source; scenario; independent annotation method; metric definition; success/failure/censored status; source log path; editing notes.

The upstream [metrics toolkit](https://github.com/XinningHe/CIS5810-Peekabot/blob/f3fffe877aa86148a0c426c2322cc05d7e05aef0/peekabot_metrics_toolkit/README.md) and [commissioning gates](https://github.com/XinningHe/CIS5810-Peekabot/blob/f3fffe877aa86148a0c426c2322cc05d7e05aef0/docs/recovery/DEMO_COMMISSIONING.md) define the actual instrumentation and validation boundaries. The commissioning document refers to an earlier 5 s search setting; the frozen demo README describes a 30 s bounded search. Treat policy versions as separate experimental configurations.
