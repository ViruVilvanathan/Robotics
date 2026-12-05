import json
import numpy as np
import pytest
from atlas.perception.geometry import FrameRef, LocalizedCamera
from atlas.perception.grid import FREE, VoxelMap
from atlas.perception.demo_landmarks import choose_measurement


def setup():
    ref = FrameRef("s", "c", 1, 1, "m", "cal")
    # Level camera, height 1 m, +X forward.
    T = [[0,0,1,0],[-1,0,0,0],[0,-1,0,1],[0,0,0,1]]
    K = [[500,0,320],[0,500,240],[0,0,1]]
    loc = LocalizedCamera(ref, K, T, np.zeros((6,6)), True)
    camera = dict(K=K, distortion=[0]*5, image_size=[640,480],
                  target_height_m=1.7, pixel_sigma=4.)
    voxels = VoxelMap("m", [-1,-3,0], .2, np.full((40,30,10),FREE,dtype=np.uint8), {})
    # At x=3, head v=123.33, feet v=406.67.
    obs = dict(identity_accepted=True, feet_proxy_enabled=True,
               footpoint_kind="bbox_bottom_proxy",
               bbox_xyxy=[270, 240-500*.7/3, 370, 240+500/3])
    return loc, camera, voxels, obs


def test_full_body_height_check_without_pose_model():
    loc, cam, grid, obs = setup()
    m, info, diag = choose_measurement(loc, obs, cam, "person", 1, 1., grid)
    assert m.xy == pytest.approx([3.,0.])
    assert info["height_consistent"]
    assert info["head_residual_px"] == pytest.approx(0.)
    assert not info["height_validated"]
    assert all(type(v) is int for v in grid.index([*m.xy,.2]))
    json.dumps(dict(measurement=info, diagnostics=diag, index=grid.index([*m.xy,.2])), allow_nan=False)


@pytest.mark.parametrize("changes", [
    {"feet_proxy_enabled": False},
    {"identity_accepted": False},
    {"bbox_xyxy": [270, 123, 370, 479]},
    {"bbox_xyxy": [270, 123, 370, 275]},
    {"bbox_xyxy": [270, 230, 370, 407]},
])
def test_partial_or_invalid_box_never_creates_observation(changes):
    loc, cam, grid, obs = setup()
    m, info, diag = choose_measurement(loc, dict(obs, **changes), cam, "person", 1, 1., grid)
    assert m is None and info is None
    assert diag[0]["rejected"]
