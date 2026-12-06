"""Synthetic visibility tests, not a claim of calibrated localization."""
import numpy as np
import cv2
from types import SimpleNamespace
from atlas.perception.demo_landmarks import refine_width, _ray_states, spatial_covariance_floor
from atlas.perception.grid import VoxelMap


def setup(height=1.25,focal=750,pitch=0.,r=.10):
    grid=VoxelMap("test",np.array([-3.,0.,0.]),r,
                  np.ones((int(6/r),int(7/r),int(3/r)),np.uint8),{})
    T=np.eye(4)
    T[:3,:3]=[[1,0,0],[0,np.sin(pitch),np.cos(pitch)],[0,-np.cos(pitch),np.sin(pitch)]]
    T[:3,3]=[0,.5,height]
    K=np.array([[focal,0,640],[0,focal,360],[0,0,1.]])
    loc=SimpleNamespace(T_WC=T,K=K)
    cam=dict(target_height_m=1.75,image_size=[1280,720],pixel_sigma=5,distortion=[0.]*5)
    return grid,loc,cam


def box_for(grid,loc,cam,xy):
    h=cam['target_height_m']
    p=np.array([[*xy,z] for z in np.linspace(.06*h,h,101)])
    local=(p-loc.T_WC[:3,3])@loc.T_WC[:3,:3]
    uv,_=cv2.projectPoints(local,np.zeros(3),np.zeros(3),loc.K,np.zeros(5))
    uv=uv.reshape(-1,2)
    visible=_ray_states(grid,loc.T_WC[:3,3],p)==1
    u=uv[visible,0].mean()
    v=uv[visible,1]
    return np.array([u-90,max(0,v.min()),u+90,min(720,v.max())])


def test_behind():
    for height,focal,pitch,r in [(1.25,750,0,.1),(1.5,950,-.1,.1),(1.05,600,.08,.15)]:
        g,loc,c=setup(height,focal,pitch,r)
        xx=g.origin[0]+(np.arange(g.state.shape[0])+.5)*r
        yy=g.origin[1]+(np.arange(g.state.shape[1])+.5)*r
        zz=g.origin[2]+(np.arange(g.state.shape[2])+.5)*r
        g.state[np.ix_(abs(xx)<.6,(yy>2.25)&(yy<2.55),zz<1.15)]=2
        true=np.array([0.,3.5])
        base=np.array([0.,1.95])
        R=np.diag([.22**2,.95**2])
        box=box_for(g,loc,c,true)
        xy,cov,d=refine_width(loc,c,box,base,R,g)
        assert d['refined'] and xy[1]>2.55
        assert np.linalg.norm(xy-true)<np.linalg.norm(base-true)
        assert np.linalg.eigvalsh(cov-R).min()>-1e-9


def test_clear():
    g,loc,c=setup()
    base=np.array([0.,1.95])
    R=np.diag([.22**2,.95**2])
    box=box_for(g,loc,c,base)
    xy,cov,d=refine_width(loc,c,box,base,R,g)
    assert np.allclose(xy,base)
    assert not d['refined']


def test_unknown():
    g,loc,c=setup()
    base=np.array([0.,1.95])
    R=np.diag([.22**2,.95**2])
    box=box_for(g,loc,c,base)
    g.state[:]=0
    xy,cov,d=refine_width(loc,c,box,base,R,g)
    assert np.allclose(xy,base)
    assert np.allclose(cov,R)
    assert not d['refined']


def test_blocked_vs_unknown():
    g,loc,c=setup()
    center=loc.T_WC[:3,3]
    endpoints=np.array([[0,3.,1.3],[1,3.,1.3]])
    g.state[:]=0
    g.state[g.index([0,2.,1.27])]=2
    assert list(_ray_states(g,center,endpoints))==[2,0]


def test_covariance_floor():
    P=np.diag([.01,.02,.3,.4])
    P[0,2]=P[2,0]=.015
    R=np.array([[.4,.1],[.1,.8]])
    out=spatial_covariance_floor(P,R)
    assert np.linalg.eigvalsh(out-P).min()>=-1e-9
    assert np.linalg.eigvalsh(out[:2,:2]-R).min()>=-1e-9
    assert np.linalg.eigvalsh(out).min()>0
    assert np.array_equal(out[:2,2:],P[:2,2:])
    assert np.allclose(spatial_covariance_floor(out,R),out)


def test_front_of_obstacle():
    g,loc,c=setup()
    base=np.array([0.,1.95])
    R=np.diag([.22**2,.95**2])
    g.state[25:35,23:26,:12]=2
    box=box_for(g,loc,c,base)
    xy,cov,d=refine_width(loc,c,box,base,R,g)
    assert not d['refined'] and np.allclose(xy,base)


def test_clipped_box():
    g,loc,c=setup(height=.85,focal=1000)
    base=np.array([0.,1.3])
    R=np.diag([.22**2,.95**2])
    box=box_for(g,loc,c,base)
    assert box[1]==0 and box[3]==720
    xy,cov,d=refine_width(loc,c,box,base,R,g)
    assert not d['refined'] and np.allclose(xy,base)


def test_rotated_off_axis_and_distance():
    # Different target size, camera height, yaw/roll, bearing, wall and distance.
    g,loc,c=setup(height=1.6,focal=850,pitch=-.04,r=.08)
    c['target_height_m']=1.95
    c['distortion']=[-.06,.01,0.,0.,0.]
    yaw=.18
    roll=.13
    Rz=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
    Rroll=np.array([[np.cos(roll),-np.sin(roll),0],[np.sin(roll),np.cos(roll),0],[0,0,1.]])
    loc.T_WC[:3,:3]=Rz@loc.T_WC[:3,:3]@Rroll
    loc.T_WC[:3,3]=[-.3,.65,1.6]
    xx=g.origin[0]+(np.arange(g.state.shape[0])+.5)*g.resolution
    yy=g.origin[1]+(np.arange(g.state.shape[1])+.5)*g.resolution
    zz=g.origin[2]+(np.arange(g.state.shape[2])+.5)*g.resolution
    g.state[np.ix_((xx>-.8)&(xx<.8),(yy>2.7)&(yy<3.0),zz<1.3)]=2
    true=np.array([.25,4.5])
    base=np.array([-.02,2.5])
    R=np.diag([.36**2,1.3**2])
    points=np.array([[*true,z] for z in np.linspace(.06*c['target_height_m'],c['target_height_m'],101)])
    local=(points-loc.T_WC[:3,3])@loc.T_WC[:3,:3]
    uv,_=cv2.projectPoints(local,np.zeros(3),np.zeros(3),loc.K,np.array(c['distortion']))
    uv=uv.reshape(-1,2)
    visible=_ray_states(g,loc.T_WC[:3,3],points)==1
    u=uv[visible,0].mean()
    v=uv[visible,1]
    box=np.array([u-80,max(0,v.min()),u+80,min(720,v.max())])
    xy,cov,d=refine_width(loc,c,box,base,R,g)
    assert d['refined'] and xy[1]>3.
    assert np.linalg.norm(xy-true)<np.linalg.norm(base-true)
    assert np.linalg.eigvalsh(cov-R).min()>=-1e-9
