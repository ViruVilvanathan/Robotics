import numpy as np
import pytest

from atlas.perception.planner import ROBOT_SPEED_M_S, ROBOT_TURN_RAD_S, SimulatedRecovery


def test_recovery_follows_turn_then_drive_timing():
    leg_time = 0.3 / ROBOT_SPEED_M_S
    turn_time = (np.pi / 2) / ROBOT_TURN_RAD_S
    duration = 2 * leg_time + 2 * turn_time
    motion = SimulatedRecovery([[0, 0], [0.3, 0], [0.3, 0.3]], 0, np.pi)

    driving = motion.pose_at(leg_time / 2)
    assert driving["state"] == "moving"
    assert driving["xy"] == pytest.approx([0.15, 0])
    turning = motion.pose_at(leg_time + turn_time / 2)
    assert turning["xy"] == pytest.approx([0.3, 0])
    assert turning["yaw_rad"] == pytest.approx(np.pi / 4)
    arrived = motion.pose_at(duration + 1)
    assert arrived["state"] == "arrived"
    assert arrived["elapsed_s"] == pytest.approx(duration)
    assert arrived["xy"] == pytest.approx([0.3, 0.3])
    assert abs(arrived["yaw_rad"]) == pytest.approx(np.pi)
