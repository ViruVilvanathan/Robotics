from types import SimpleNamespace
import numpy as np
import pytest
from atlas.perception.evidence_runtime import EvidenceSession
from atlas.perception.grid import VoxelMap


def runtime():
    scene=SimpleNamespace(meta={"map_id":"m"},require_metric=lambda:None)
    grid=VoxelMap("m",np.array([-3.,-3.,0.]),.2,np.ones((30,30,10)),{})
    camera=dict(map_id="m",pose_kind="surveyed_stationary_physical",
                source_id="camera",image_size=[640,480],calibration_id="cal",
                K=[[500,0,320],[0,500,240],[0,0,1]],
                distortion=[0,0,0,0,0],
                T_WC=[[1,0,0,0],[0,-1,0,0],[0,0,-1,1.5],[0,0,0,1]],
                pose_cov=(np.eye(6)*.001).tolist(),pixel_sigma=4.)
    return EvidenceSession(scene,grid,camera)


def event(frame,stamp,obs=None,stationary=True):
    return dict(kind="atlas_frame",schema="peekabot-episode/1",
                episode_id="session",frame_id=frame,t_capture_ns=stamp,
                payload=dict(contract="atlas-frame/1",source_id="camera",
                    source_kind="webcam",image_size=[640,480],
                    stationary=stationary,target_uid="person",observation=obs))


def test_missing_never_becomes_observation():
    pytest.importorskip("cv2")
    s=runtime()
    obs=dict(identity_accepted=True,feet_proxy_enabled=True,
             footpoint_kind="bbox_bottom_proxy",uv=[320,240])
    first=s.consume(event(1,1_000_000_000,obs))
    assert first["status"]=="OBSERVED"
    later=s.consume(event(2,1_500_000_000))
    assert later["status"]=="PREDICTED"
    assert later["belief"]["observations"]==1
    assert later["belief"]["P"][0][0]>first["belief"]["P"][0][0]
    assert s.consume(event(3,3_000_000_000))["status"]=="UNKNOWN"
    with pytest.raises(ValueError):
        s.consume(event(3,3_000_000_000))


def test_motion_invalidates_fixed_pose():
    s=runtime()
    assert s.consume(event(1,1_000_000_000,stationary=False))["reason"]=="waiting_for_stationary_declaration"
    s.consume(event(2,2_000_000_000))
    assert s.consume(event(3,3_000_000_000,stationary=False))["reason"]=="camera_pose_invalidated"
    assert s.consume(event(4,4_000_000_000))["reason"]=="camera_pose_invalidated"
