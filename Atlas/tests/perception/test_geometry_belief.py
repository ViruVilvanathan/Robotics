"""Synthetic geometry and filter checks; not measured webcam accuracy."""
from dataclasses import replace
import numpy as np
import pytest
from atlas.perception.geometry import (
    FrameRef, LocalizedCamera, Footpoint, GroundMeasurement,
    ground_measurement, backproject_z,
)
from atlas.perception.belief import ConstantVelocity


def ref(t=1_000_000_000, frame=1):
    return FrameRef("session", "camera", frame, t, "metric-map", "intrinsics")


def camera():
    K = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = 2.
    return LocalizedCamera(ref(), K, T, np.eye(6)*1e-4, True)


def observation():
    return Footpoint(ref(), "target", [420., 340.], np.eye(2)*4, True, True)


def test_projection_and_covariance():
    c, o = camera(), observation()
    m = ground_measurement(c, o, now_ns=ref().capture_ns+1, max_age_s=.1)
    np.testing.assert_allclose(m.xy, [.4, -.4])
    np.testing.assert_allclose(backproject_z(c, o.uv, 2.), [.4, -.4, 0.])
    assert np.linalg.eigvalsh(m.R).min() > 0
    more = ground_measurement(replace(c, pose_cov=np.eye(6)*.1), o,
                              now_ns=ref().capture_ns+1, max_age_s=.1)
    assert np.trace(more.R) > np.trace(m.R)


@pytest.mark.parametrize("change", [
    {"identity_accepted": False}, {"feet_visible": False},
    {"ref": ref(frame=2)},
])
def test_reject_bad_observation(change):
    with pytest.raises(ValueError):
        ground_measurement(camera(), replace(observation(), **change),
                           now_ns=ref().capture_ns+1, max_age_s=.1)


def test_reject_stale_and_invalid_pose():
    with pytest.raises(ValueError):
        ground_measurement(camera(), observation(),
                           now_ns=ref().capture_ns+1_000_000_000, max_age_s=.1)
    with pytest.raises(ValueError):
        ground_measurement(replace(camera(), valid=False), observation(),
                           now_ns=ref().capture_ns+1, max_age_s=.1)


def measurement(t, xy, frame):
    return GroundMeasurement(ref(t, frame), "target", xy, np.eye(2)*.01)


def test_forecast_is_not_an_observation():
    kf = ConstantVelocity(q=.2)
    b = kf.initialize(measurement(1_000_000_000, [0, 0], 1))
    for i in range(2, 7):
        update = kf.update(b, measurement(i*1_000_000_000, [i-1, 0], i))
        assert update.accepted
        b = update.belief
    p = kf.predict(b, b.time_ns+1_500_000_000)
    assert p.status == "PREDICTED" and p.observation_count == 6
    assert p.gap_s == 1.5 and p.mean[0] > b.mean[0]+1.
    assert np.trace(p.P[:2, :2]) > np.trace(b.P[:2, :2])
    assert p.ellipse()[0][0] > b.ellipse()[0][0]
    assert b.status == "OBSERVED"


def test_reject_outlier_duplicate_and_wrong_target():
    kf = ConstantVelocity()
    b = kf.initialize(measurement(1_000_000_000, [0, 0], 1))
    m = measurement(2_000_000_000, [100, 100], 2)
    result = kf.update(b, m)
    assert not result.accepted and result.belief.status == "PREDICTED"
    assert result.belief.observation_count == 1
    with pytest.raises(ValueError):
        kf.update(b, measurement(1_000_000_000, [0, 0], 1))
    with pytest.raises(ValueError):
        kf.update(b, replace(m, target_uid="distractor"))


def test_prediction_composes_over_irregular_time():
    kf = ConstantVelocity()
    b = kf.initialize(measurement(1_000_000_000, [0, 0], 1))
    direct = kf.predict(b, 3_000_000_000)
    split = kf.predict(kf.predict(b, 1_370_000_000), 3_000_000_000)
    np.testing.assert_allclose(direct.P, split.P)
