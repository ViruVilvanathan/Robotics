import numpy as np
import pytest
from atlas.perception.geometry import FrameRef,LocalizedCamera,HeightLandmark,height_measurement


def test_upper_landmark_projection_and_parallel_rejection():
    ref=FrameRef("s","c",1,1,"m","cal")
    # optical forward +X, right -Y, down -Z; camera height 1 m
    T=[[0,0,1,0],[-1,0,0,0],[0,-1,0,1],[0,0,0,1]]
    cam=LocalizedCamera(ref,[[500,0,320],[0,500,240],[0,0,1]],T,np.zeros((6,6)),True)
    obs=HeightLandmark(ref,"t",[320,65],np.eye(2),True)
    m=height_measurement(cam,obs,height_m=1.7,height_sigma_m=.1,now_ns=1,max_age_s=1)
    assert m.xy==pytest.approx([2.,0.])
    assert np.linalg.eigvalsh(m.R).min()>0
    with pytest.raises(ValueError,match="parallel"):
        height_measurement(cam,HeightLandmark(ref,"t",[320,240],np.eye(2),True),height_m=1.7,height_sigma_m=.1,now_ns=1,max_age_s=1)
