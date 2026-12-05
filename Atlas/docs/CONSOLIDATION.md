# Active perception consolidation

This branch is the integration baseline for the imported-scene Peekabot demo.
Both repositories use the branch name `feature/active-perception-consolidated`.
They remain separate repositories; install Atlas using the existing workstation
configuration. The previous `feature/active-perception-e2e` branches and main
are retained unchanged.

## Baseline snapshot (2026-12-05)

- Peekabot: `017a33991ca910f3b7e9e24c1941e9a05b2a70c6` — minimal imported-scene UI, external ZIP importer,
  independent native-resolution camera stream.
- Atlas: `2af6ef594d69f0fc95fab70b49317ea158746a93` — current perception runtime, conservative visibility
  optimization and existing geometry, belief, planner and simulator.

These are the first parents of the consolidation commits. Their executable
trees are intentionally unchanged. Only this consolidation record is added.
Historical divergent parents are included for ancestry, not to reintroduce
superseded implementations.

## Demo scope

Imported geometry is estimated, not a surveyed metric certification.
The live camera stream and analyzed evidence are distinct. The imported-scene
backend and UI are present; operator-confirmed camera pose, world-frame
identity-approved target estimation, uncertainty and viewpoint recovery still
require integration and physical validation. Do not describe a rendered scene
as proof of end-to-end recovery. Keep legacy workflows accessible but do not
make room scanning or marker calibration prerequisites for the demo UI.

## Release gate

Run the complete existing Python suites in both native environments and the
Peekabot frontend unit/browser tests. Import the real demo ZIP, start/stop the
camera, verify exact-frame identity evidence, then validate the proposed pose,
belief and trajectory contracts. No regression suite or hardware validation
is claimed by this ancestry-only consolidation.
Do not merge new feature work into main until the integrated demo passes.

## Atlas branch resolutions

Already ancestral: main, feature/atlas-multi-robot-simulator.

- feature/uncertainty-aware-active-perception (`76b13dee3b189ce9a9620f0925f64d40f8c5eb29`):
  retain the current evidence runtime, geometry, belief, planner and surveyed
  experimental localization implementation. Do not revive the old standalone
  Matplotlib live consumer, its natural-feature Relocalizer implementation,
  or the tests and documentation bound to those superseded interfaces.
  The older consumer inferred acceptance from remote state; the current
  evidence contract is the integration boundary. No legacy localizer or
  surveyed metric requirement is added to the new imported-scene demo.
  Original source and tests remain in the historical branch and merge ancestry.
