# Atlas — Modular Robotics Autonomy

Atlas is a personal Python robotics platform exploring the connection between mission supervision, robot geometry, guidance and kinematic simulation.

## Active perception — Peekabot companion

The current integration branch is `integration/active-perception-stabilized`
in both [Atlas](https://github.com/ViruVilvanathan/Robotics/tree/integration/active-perception-stabilized)
and [Peekabot](https://github.com/XinningHe/CIS5810-Peekabot/tree/integration/active-perception-stabilized).
Record exact paired commit SHAs for experiments.

Atlas owns the estimated 3D voxel map, exact ground-clearance planning grid,
world-frame target belief, visibility queries and arrival-time-weighted viewpoint
ranking. Peekabot owns image acquisition, identity, enrollment, operator pose
confirmation and the single Studio interface. No live reconstruction is needed
for the imported-scene demo.

| Active perception module | Responsibility |
| --- | --- |
| [geometry](src/atlas/perception/geometry.py) | Camera/world transforms and ground-plane measurement |
| [belief](src/atlas/perception/belief.py) | Timestamped Kalman belief and covariance |
| [grid](src/atlas/perception/grid.py) | Free, occupied and unknown voxels |
| [planner](src/atlas/perception/planner.py) | Traversability, exact planning grid, visibility and route scoring |
| [evidence runtime](src/atlas/perception/evidence_runtime.py) | Identity-gated evidence, short forecast and bounded search |

The imported-scene demo uses estimated scale and operator-assumed stationary
camera geometry. Peekabot opts into a 1.5 s forecast and 5 s search window.
Routes are advisory; moving the physical camera invalidates the old pose.
The current estimated workflow starts a fresh spatial belief after repositioning.
No physical accuracy or autonomous navigation is certified.

Install Atlas with Python 3.11 in its own environment:

```sh
cd Atlas
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' 'opencv-python==4.11.0.86'
python -m pytest -ra
```

For the live camera workflow follow the [Peekabot README](https://github.com/XinningHe/CIS5810-Peekabot/tree/integration/active-perception-stabilized).
The [surveyed reconstruction and localization guide](docs/ACTIVE_PERCEPTION_E2E.md)
is an optional offline research path, not a live demo prerequisite.

## Architecture

![Atlas architecture](../portfolio-assets/atlas-architecture.svg)

The legacy single-robot navigation simulation is separate from the mission/safety manager. The experimental multi-robot simulator uses its own per-agent MachineManager and safety gate; see the [simulator guide](docs/SIMULATOR.md).

| Module | Responsibility |
| --- | --- |
| [Machine manager](src/atlas/machine_manager/machine_manager.py) | Load, start, monitor, stop and unload missions; check motion authorization |
| [State machine](src/atlas/state_machine/state_machine.py) | Explicit allowed transitions between operating states |
| [Safety manager](src/atlas/safety_manager/safety.py) | Software checks for E-stop and subsystem status |
| [Geometry](src/atlas/geometry/positionvector.py) | Position, vector, displacement, distance and vector operations |
| [Orientation and pose](src/atlas/orientation/) | Rotation matrices, homogeneous transforms, world/body point and vector conversion |
| [Guidance](src/atlas/guidance/goalcontroller.py) | Proportional go-to-goal controller using body-frame errors |
| [Kinematics](src/atlas/kinematics/motionupdate.py) | Integrate body-frame velocity and yaw rate into the next pose |
| [Simulation](src/atlas/simulation.py) | Interactive planar goal navigation with trajectory and heading visualization |

## Supervisory logic

```mermaid
stateDiagram-v2
    [*] --> OFF
    OFF --> IDLE
    IDLE --> MANUAL
    MANUAL --> IDLE
    IDLE --> AUTO
    AUTO --> IDLE
    AUTO --> E_STOP
    E_STOP --> IDLE
```

Mission start checks whether a mission is loaded and software safety flags allow movement. An unhealthy monitored mission requests E_STOP. This is an educational supervisory prototype, not a certified safety controller.

## Navigation and control

![Planar controller equation replay](../portfolio-assets/atlas-trajectory.svg)

The figure is an independent numerical replay of the controller and integration equations for an example goal, not a recorded physical robot trial or a new test of the simulator.

The controller expresses the goal displacement in the robot body frame. It commands forward speed proportional to position error and yaw rate proportional to heading error:

```math
\mathbf{e}_b=R^T(\mathbf{p}_g-\mathbf{p}),\quad v=k_v\|\mathbf{e}_b\|,\quad \omega=k_\omega\operatorname{atan2}(e_{b,y},e_{b,x}).
```

The kinematic update transforms body-frame displacement back into world coordinates and integrates position and orientation. The interactive simulation uses a 0.1 s step, a 0.1-unit goal tolerance, and at most 1,000 steps per goal. It carries the final pose into the next goal.

## Run locally

Use Python 3.11 or newer and a graphical environment.

```bash
cd Atlas
python -m venv .venv
source .venv/bin/activate
python -m pip install -e . numpy matplotlib pytest
python -m atlas.simulation
```

Enter a goal such as `5 5`, or `q` to exit.

## Verification and scope

```bash
cd Atlas
python -m pytest tests
```

Tests cover geometry, rotations, pose transforms, guidance and kinematics. No newly executed test result is claimed by this documentation update.

The separate simulator and surveyed perception utilities remain available for experimentation. ROS 2 deployment and physical robot operation have not been demonstrated.

[Peekabot](../case-studies/peekabot.md) is a related team project with an experimental Atlas integration; physical end-to-end recovery remains unverified.

[Return to portfolio](../README.md)

## Experimental multi-robot simulator

The existing single-robot demo remains available. See the [simulator guide](docs/SIMULATOR.md) for CLI, web viewer, and simulation limitations. This is not physical motion or reconstructed-scene validation.
