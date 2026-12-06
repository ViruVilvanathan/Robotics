from types import SimpleNamespace
import numpy as np
import pytest
from atlas.perception.evidence_runtime import EvidenceSession
from atlas.perception.grid import VoxelMap


def runtime(mode="replay"):
    scene=SimpleNamespace(meta={"map_id":"m"},require_metric=lambda:None)
    grid=VoxelMap("m",np.array([-3.,-3.,0.]),.2,np.ones((30,30,10)),{})
    camera=dict(map_id="m",pose_kind="surveyed_stationary_physical",
                source_id="camera",image_size=[640,480],calibration_id="cal",
                K=[[500,0,320],[0,500,240],[0,0,1]],
                distortion=[0,0,0,0,0],
                T_WC=[[1,0,0,0],[0,-1,0,0],[0,0,-1,1.5],[0,0,0,1]],
                pose_cov=(np.eye(6)*.001).tolist(),pixel_sigma=4.)
    return EvidenceSession(scene,grid,camera,mode=mode)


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


def test_new_pose_keeps_same_live_posterior_until_prediction_horizon():
    pytest.importorskip("cv2")
    first_session = runtime("live")
    obs = dict(identity_accepted=True, feet_proxy_enabled=True,
               footpoint_kind="bbox_bottom_proxy", uv=[320, 240])
    first_session.consume(event(1, 1_000_000_000, obs), now_ns=1_000_000_000)
    saved = first_session.checkpoint()
    first_session.consume(event(2, 1_200_000_000, stationary=False), now_ns=1_200_000_000)

    resumed = runtime("live")
    resumed.restore_checkpoint(saved)
    missing = resumed.consume(event(3, 1_400_000_000), now_ns=1_400_000_000)
    assert missing["status"] == "PREDICTED"
    assert missing["belief"]["observations"] == 1
    assert not missing["measurement_accepted"]
    assert missing["predicted_trajectory"][0]["time_ns"] == 1_400_000_000
    assert missing["predicted_trajectory"][-1]["time_ns"] == 2_500_000_000
    same_target = resumed.consume(event(4, 1_500_000_000, obs), now_ns=1_500_000_000)
    assert same_target["belief"]["observations"] == 2
    assert resumed.consume(event(5, 3_100_000_000), now_ns=3_100_000_000)["status"] == "UNKNOWN"

    with pytest.raises(ValueError, match="live map, camera and calibration"):
        runtime("live").restore_checkpoint(dict(saved, source_id="another webcam run"))


def test_extended_search_is_distinct_from_short_forecast(monkeypatch):
    pytest.importorskip("cv2")
    s = runtime("live")
    s.max_gap_s = 5.
    s.robot_xy = [0., 0.]
    calls = []
    def fake_plan(voxels, belief, filter_, **kwargs):
        calls.append((belief.time_ns, kwargs["max_arrival_s"]))
        return []
    monkeypatch.setattr("atlas.perception.evidence_runtime.plan", fake_plan)
    obs = dict(identity_accepted=True, feet_proxy_enabled=True,
               footpoint_kind="bbox_bottom_proxy", uv=[320, 240])
    s.consume(event(1, 1_000_000_000, obs), now_ns=1_000_000_000)
    later = s.consume(event(2, 3_000_000_000), now_ns=3_200_000_000)
    assert later["status"] == "PREDICTED"
    assert later["prediction_phase"] == "search_only"
    assert "predicted_trajectory" not in later
    assert later["belief"]["observations"] == 1
    assert later["search_deadline_ns"] == 6_000_000_000
    assert calls == [(3_200_000_000, pytest.approx(2.8))]
    expired = s.consume(event(3, 6_100_000_000), now_ns=6_100_000_000)
    assert expired["status"] == "UNKNOWN"
    assert expired["candidates"] == []


def test_explicit_estimated_demo_preserves_default_gate_and_identity():
    pytest.importorskip("cv2")
    base = runtime()
    estimated = "estimated_not_independently_validated"
    meta = dict(schema="peekabot-external-scene/1", map_id="m",
                metric_status=estimated, physical_safety_validated=False)
    def reject_metric():
        raise ValueError("not metric")
    scene = SimpleNamespace(meta=meta, require_metric=reject_metric)
    base.voxels.meta = dict(metric_status=estimated, demo_only=True,
                            physical_safety_validated=False, source_map_id="m")
    camera = dict(base.camera, pose_kind="operator_assumed_stationary",
                  metric_status=estimated, physical_safety_validated=False)
    with pytest.raises(ValueError, match="not metric"):
        EvidenceSession(scene, base.voxels, camera)
    with pytest.raises(ValueError, match="provenance"):
        EvidenceSession(scene, base.voxels, dict(camera, pose_kind="simulated"),
                        estimated_demo=True)
    demo = EvidenceSession(scene, base.voxels, camera, estimated_demo=True)
    obs = dict(identity_accepted=True, feet_proxy_enabled=True,
               footpoint_kind="bbox_bottom_proxy", uv=[320,240])
    first = demo.consume(event(1,1_000_000_000,obs))
    assert first["status"] == "OBSERVED" and first["estimated_demo"]
    assert first["camera_pose_kind"] == "operator_assumed_stationary"
    assert first["physical_safety_validated"] is False
    assert demo.consume(event(2,1_200_000_000))["status"] == "PREDICTED"
    assert demo.consume(event(3,1_400_000_000,stationary=False))["status"] == "UNKNOWN"
    assert demo.consume(event(4,1_600_000_000,obs))["status"] == "UNKNOWN"


def test_planning_grid_exact_and_occluder_unknown_blocks_attribution():
    from atlas.perception.planner import planning_grid, traversability, occluding_voxel
    state = np.ones((20,20,10), np.uint8)
    state[10,10,1:8] = 2
    v = VoxelMap("m", [0.,0.,0.], .2, state, {})
    g = planning_grid(v)
    rendered = np.array([[int(c) for c in row] for row in g["rows"]])
    assert np.array_equal(rendered == 3, traversability(v))
    assert rendered[10,10] == 1
    hit = occluding_voxel(v, [1.1,2.1,1.2], [3.1,2.1])
    assert hit["index"][:2] == [10,10]
    v.state[8,10,:] = 0
    assert occluding_voxel(v, [1.1,2.1,1.2], [3.1,2.1]) is None
    assert planning_grid(v)["grid_id"] != g["grid_id"]


def test_estimated_late_bound_pose_uses_demo_not_legacy_planner(monkeypatch):
    pytest.importorskip("cv2")
    base = runtime()
    estimated = "estimated_not_independently_validated"
    scene = SimpleNamespace(meta=dict(schema="peekabot-external-scene/1", map_id="m",
        metric_status=estimated, physical_safety_validated=False))
    # Match the real exported voxel dtype, not the float fixture.
    base.voxels.state = base.voxels.state.astype(np.uint8)
    base.voxels.meta = dict(metric_status=estimated, demo_only=True,
        physical_safety_validated=False, source_map_id="m")
    camera = dict(base.camera, pose_kind="operator_assumed_stationary",
        metric_status=estimated, physical_safety_validated=False,
        horizontal_fov_deg=90., vertical_fov_deg=90.,
        T_WC=[[0,0,1,-1.5],[-1,0,0,0],[0,-1,0,1.],[0,0,0,1]])
    demo = EvidenceSession(scene, base.voxels, camera, estimated_demo=True)
    assert demo.demo_search is None

    def wrong_planner(*args, **kwargs):
        pytest.fail("Estimated runtime must not invoke surveyed planner")

    monkeypatch.setattr("atlas.perception.evidence_runtime.plan", wrong_planner)
    demo.robot_xy = [-1.5, 0.]
    obs = dict(identity_accepted=True, feet_proxy_enabled=True,
        footpoint_kind="bbox_bottom_proxy", uv=[320, 440])
    first = demo.consume(event(1, 1_000_000_000, obs))
    assert first["status"] == "OBSERVED"
    assert first["debug"]["search_initialized"]

    # Continuous missing frames must exceed the 750 ms identity-loss gate.
    # The real search and visibility path is exercised, not mocked.
    for frame in range(2, 7):
        later = demo.consume(event(frame, 1_000_000_000 + (frame-1)*200_000_000))
        assert later["status"] == "PREDICTED"
        assert later["belief"]["observations"] == 1
        assert later["search_policy"] == "map_conditioned"
        assert later["search_region"] is not None
        if frame < 6:
            assert later["planning_reason"] == "Confirming continuous identity loss"
            assert not later["candidates"]

    assert later["plan_execution"] == "estimated_advisory"
    assert "planning_diagnostics" in later
    assert "planning_reason" in later
    assert np.isfinite(demo.demo_search.visibility_cache).any()

    reacquired = demo.consume(event(7, 2_200_000_000, obs))
    assert reacquired["status"] == "OBSERVED"
    assert reacquired["measurement_accepted"]
    assert reacquired["belief"]["observations"] == 2
    assert demo.demo_search.missing_since_ns is None
    assert not reacquired["candidates"]
