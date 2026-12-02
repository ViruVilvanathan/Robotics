# Portfolio evidence and maintenance

The portfolio communicates demonstrated work, not future capabilities as completed accomplishments.

| Artifact | Evidence boundary |
| --- | --- |
| Atlas architecture diagram | Source-inspected modules; supervisory logic is separate from the navigation simulator |
| Atlas state machine | Allowed transitions in the current source; not certified safety logic |
| Atlas navigation figure | Independently replayed numerical equations using initial pose (0,0,pi/2), goal (5,5), dt=0.1, kv=0.5, kw=1.0; not a physical test or newly executed Atlas test |
| Peekabot pipeline diagram | Conceptual team architecture; image predictions and known-map planning remain separate |
| Peekabot test count | Midterm project-wide result, not an individual test count or measured recovery rate |
| ML/CV figures | Existing notebook-derived results; no generalized benchmark is implied |
| Commercial experience | High-level personal experience only; no employer materials |
| Research | Link to public publication record; no unpublished work |

## Maintenance checklist

- Update the portfolio only when the corresponding source, experiment or result is available.
- Label diagrams, simulation outputs, recorded hardware demos and measured benchmarks distinctly.
- For team projects, describe individual contributions separately from the overall result.
- For coursework, publish result images and explanations only where permitted; do not publish restricted solution code or datasets.
- Add actual Atlas and Peekabot demo recordings after capturing and reviewing them.
- Add diffusion only after full training and evaluation; do not infer quality or speedup from the number of sampling steps.
- Keep README links pointing to accessible repository paths. Check both light and dark GitHub themes.
- Avoid committing generated Python artifacts and local environment files.

## GitHub profile

[Ready-to-copy profile README](PROFILE_README_DRAFT.md). GitHub renders this on the profile only when it is placed in a public repository named exactly `ViruVilvanathan/ViruVilvanathan`.

## References

- [Atlas source](Atlas/src/atlas/)
- [Peekabot development branch](https://github.com/XinningHe/CIS5810-Peekabot/tree/feature/identity-motion-recovery)
- [ML/CV showcase](SHOWCASE.md)
