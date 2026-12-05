import numpy as np
import pytest
cv2=pytest.importorskip("cv2")
from atlas.perception.localize import estimate_pose


def test_pnp_recovers_physical_camera_pose_with_outliers():
    rng=np.random.default_rng(7)
    x=rng.uniform([-2,-1,4],[2,1,8],size=(120,3))
    K=np.array([[800,0,320],[0,800,240],[0,0,1.]],float)
    r=np.array([.04,-.08,.02]); t=np.array([.2,-.1,.3])
    uv=cv2.projectPoints(x,r,t,K,None)[0].reshape(-1,2)
    uv[:20]=rng.uniform([0,0],[640,480],size=(20,2))
    e=estimate_pose(x,uv,K,(480,640))
    R=cv2.Rodrigues(r)[0]
    np.testing.assert_allclose(e.T_WC[:3,:3],R.T,atol=.01)
    np.testing.assert_allclose(e.T_WC[:3,3],-R.T@t,atol=.03)
    assert e.inliers>=95


def test_degenerate_points_rejected():
    x=np.zeros((30,3))
    with pytest.raises(ValueError):
        estimate_pose(x,np.zeros((30,2)),np.eye(3),(480,640))
