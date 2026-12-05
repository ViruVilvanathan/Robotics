import numpy as np
from atlas.perception.motion_diagnostics import MotionDiagnostics
from atlas.perception.belief import Belief,ConstantVelocity


def observed(t,x,uid="t"):
    b=Belief(uid,"e","m",t,t,[x,0,1,0],np.eye(4)*.01,5)
    return dict(episode_id="e",map_id="m",target_uid=uid,time_ns=t,
        status="OBSERVED",measurement_accepted=True,ground_measurement={"xy":[x,0],"method":"nose"}),b


def test_forecasts_are_scored_against_later_observations():
    d=MotionDiagnostics()
    f=ConstantVelocity()
    for i in range(16):
        o,b=observed(1_000_000_000+i*100_000_000,i*.1)
        result=d.update(o,b,f)
    assert result["forecasts"][-1]["horizon_s"]==1.5
    assert result["metrics"]["1.0"]["mean_error_m"]<.11
    assert result["latest_comparison"]["stationary_error_m"]>.9
    assert result["reference"]=="later_camera_projection_not_ground_truth"
    o,b=observed(3_000_000_000,2.)
    gap=d.update(dict(o,status="PREDICTED",measurement_accepted=False),b,f)
    assert not gap["forecasts"] and gap["position_xy"] is None
    o,b=observed(3_100_000_000,2.1)
    assert len(d.update(o,b,f)["trail_segments"])>1
    o,b=observed(3_200_000_000,0.,uid="new")
    fresh=d.update(o,b,f)
    assert not fresh["metrics"] and not fresh["forecasts"]


def test_forecast_without_timely_observation_is_not_scored():
    d=MotionDiagnostics()
    f=ConstantVelocity()
    for t in [1_000_000_000,1_300_000_000]:
        o,b=observed(t,0.)
        d.update(o,b,f)
    o,b=observed(5_000_000_000,5.)
    result=d.update(o,b,f)
    assert result["comparisons"]==[]
