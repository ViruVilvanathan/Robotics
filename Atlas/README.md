# Atlas — Modular Robotics Autonomy

Atlas is a personal Python robotics platform exploring the connection between mission supervision, robot geometry, guidance and kinematic simulation.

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

The next engineering milestone is to connect the mission and safety supervisor to the navigation loop, then add obstacle-aware motion, localization and hardware integration. ROS 2 deployment and physical robot operation have not been demonstrated in this source snapshot.

[Peekabot](../case-studies/peekabot.md) is related recovery and planning work in a separate team project, not a verified end-to-end Atlas integration.

[Return to portfolio](../README.md)

## Experimental multi-robot simulator

The existing single-robot demo remains available. See the [simulator guide](docs/SIMULATOR.md) for CLI, web viewer, and simulation limitations. This is not physical motion or reconstructed-scene validation.
