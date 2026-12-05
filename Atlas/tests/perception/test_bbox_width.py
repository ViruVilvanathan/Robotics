import numpy as np
import pytest
from atlas.perception.geometry import FrameRef,LocalizedCamera
from atlas.perception.demo_landmarks import choose_measurement


class Map:
    def index(self,xyz):
        return (1,1,1) if 0<xyz[0]<7 and abs(xyz[1])<3 else None


def camera():
    ref=FrameRef("s","c",1,1,"m","cal")
    K=[[500,0,320],[0,500,240],[0,0,1]]
    T=[[0,0,1,0],[-1,0,0,0],[0,-1,0,1],[0,0,0,1]]
    loc=LocalizedCamera(ref,K,T,np.zeros((6,6)),True)
    return loc,dict(target_height_m=1.84,target_width_m=.45,image_size=[640,480],
                    distortion=[0]*5,pixel_sigma=8.)


def test_vertical_clipping_does_not_prevent_width_projection():
    loc,cam=camera()
    obs=dict(identity_accepted=True,feet_proxy_enabled=False,
             bbox_xyxy=[245,0,395,480])
    m,info,diag=choose_measurement(loc,obs,cam,"t",1,1,Map())
    assert info["method"]=="bbox_width_proxy"
    assert info["vertical_clipped"]
    assert m.xy==pytest.approx([1.5,0])
    assert np.linalg.eigvalsh(m.R).min()>0
    assert any("rejected" in item for item in diag)


def test_horizontal_clipping_identity_and_staleness_rejected():
    loc,cam=camera()
    obs=dict(identity_accepted=True,feet_proxy_enabled=False,bbox_xyxy=[0,0,200,480])
    assert choose_measurement(loc,obs,cam,"t",1,1,Map())[0] is None
    obs["bbox_xyxy"]=[245,0,395,480]
    assert choose_measurement(loc,obs,cam,"t",2_000_000_001,1,Map())[0] is None
    obs["identity_accepted"]=False
    assert choose_measurement(loc,obs,cam,"t",1,1,Map())[0] is None
