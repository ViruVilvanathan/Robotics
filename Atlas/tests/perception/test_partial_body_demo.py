
import numpy as np
from types import SimpleNamespace
from atlas.perception.geometry import FrameRef,LocalizedCamera
from atlas.perception.demo_landmarks import choose_measurement


def test_partial_body_nose_does_not_require_feet():
    ref=FrameRef("s","c",1,1,"m","cal")
    T=[[0,0,1,0],[-1,0,0,0],[0,-1,0,1],[0,0,0,1]]
    K=[[500,0,320],[0,500,240],[0,0,1]]
    camera=dict(K=K,distortion=[0]*5,target_height_m=1.84,image_size=[640,480],pixel_sigma=8)
    loc=LocalizedCamera(ref,K,T,np.eye(6)*.0001,True)
    voxels=SimpleNamespace(index=lambda p:(1,1,1))
    obs=dict(identity_accepted=True,feet_proxy_enabled=False,bbox_xyxy=[200,30,440,480],
             height_landmarks=[dict(kind="nose",uv=[320,64.5],confidence=.95)])
    m,chosen,diag=choose_measurement(loc,obs,camera,"t",1,1.,voxels)
    assert m is not None and chosen["method"]=="nose"
    assert np.allclose(m.xy,[2.,0.],atol=.01)
    obs["height_landmarks"][0]["confidence"]=.1
    assert choose_measurement(loc,obs,camera,"t",1,1.,voxels)[0] is None
