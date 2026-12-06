"""Demo-specific support and viewpoint search; default surveyed planner untouched."""
import numpy as np
from atlas.perception.demo_search import DemoSearch, compress_route, distributed_cells, route_cost
from atlas.perception.belief import Belief, ConstantVelocity
from atlas.perception.grid import VoxelMap


def test_routes_and_metric_sampling():
    route=compress_route([[0,0],[.1,0],[.2,0],[.2,.1],[.2,.2]])
    assert np.allclose(route,[[0,0],[.2,0],[.2,.2]])
    assert np.isclose(route_cost(route,0)[0],.4)
    cells=[(i,0) for i in range(1,61)]
    selected=distributed_cells(cells,(0,0),.05,6)
    assert selected[0]==(60,0)
    assert len(selected)==6


def test_search_is_map_bounded_and_disconnected():
    state=np.ones((30,30,20),dtype=np.uint8)
    state[15,:,:]=2
    vm=VoxelMap("m",np.zeros(3),.1,state,{})
    camera={"T_WC":[[0,0,1,.5],[-1,0,0,.5],[0,-1,0,1.],[0,0,0,1]],
            "horizontal_fov_deg":75,"vertical_fov_deg":55}
    search=DemoSearch(vm,camera)
    b=Belief("t","s","m",1,1,[.8,1.,.2,0],np.diag([.1,.1,.1,.1]),10)
    filter_=ConstantVelocity()
    for t in [1_000_000_001,5_000_000_001]:
        region=search.region(b,filter_,t)
        assert region["conditional_probability"]>=.95-1e-12
        assert all(ix<15 for ix,_,_ in region["runs"])
        assert region["area_m2"]<=4.5+1e-8
        assert 0<=region["supported_prior_mass"]<=1
    candidates,_,_=search.plan(b,filter_,1_000_000_001,[.5,.5],0)
    for c in candidates:
        assert c["visibility_gain"]>0
        assert c["arrival_s"]<=6
        assert np.allclose(c["path_xy"][0],[.5,.5])


def test_shared_walkable_support_and_ray_diagnostics():
    state=np.ones((30,30,20),dtype=np.uint8)
    state[15,:,:]=2
    vm=VoxelMap("m",np.zeros(3),.1,state,{})
    camera={"T_WC":[[0,0,1,.5],[-1,0,0,.5],[0,-1,0,1.],[0,0,0,1]],
            "horizontal_fov_deg":75,"vertical_fov_deg":55}
    search=DemoSearch(vm,camera)
    assert np.array_equal(search.floor,search.clear)
    targets=np.array([[1.,.5],[2.,.5],[.5,2.],[0.,0.]])
    visible,counts=search._visibility([.5,.5],0,targets,diagnostics=True)
    assert sum(counts.values())==len(targets)
    assert visible[0]==vm.visible([.5,.5,1.],[1.,.5,1.2])
    assert not visible[1]
    assert counts["ray_occupied"]>=1


def test_small_clearance_margin_resolution_does_not_move_camera():
    state=np.ones((30,30,20),dtype=np.uint8)
    vm=VoxelMap("m",np.zeros(3),.05,state,{})
    camera={"T_WC":[[0,0,1,.5],[-1,0,0,.5],[0,-1,0,.25],[0,0,0,1]],
            "horizontal_fov_deg":75,"vertical_fov_deg":55,"target_height_m":1.84}
    search=DemoSearch(vm,camera)
    # Select a free cell immediately adjacent to a traversable cell.
    margin=next((np.asarray(c)+.5)*.05 for c in np.argwhere(~search.clear)
                if min(np.linalg.norm(search.xy-(c+.5)*.05,axis=1))<=.05+1e-9)
    resolved,gap=search._resolve_walking_start(margin)
    assert 0<gap<=.10
    assert search.clear[vm.index([*resolved,.2])[:2]]
    routes=search._routes(margin,0)
    assert np.allclose(routes[0][0][0],search.camera_xyz[:2])
    assert any(r[1]>0 for r in routes)
    assert all(np.allclose(r[0][0],resolved) for r in routes if r[1]>0)
    idx=vm.index([*margin,.2])
    vm.state[idx]=2
    search=DemoSearch(vm,camera)
    assert search._resolve_walking_start(margin)[1]==0


def test_multilevel_visibility_matches_individual_rays():
    state=np.ones((60,60,48),dtype=np.uint8)
    state[25,:,0:20]=2
    vm=VoxelMap("m",np.zeros(3),.05,state,{})
    camera={"T_WC":[[0,0,1,.5],[-1,0,0,.5],[0,-1,0,.25],[0,0,0,1]],
            "horizontal_fov_deg":90,"vertical_fov_deg":120,"target_height_m":1.84}
    search=DemoSearch(vm,camera)
    targets=np.array([[2.5,.5],[1.,.5],[2.5,1.]])
    matrix,counts=search._visibility([.5,.5],0,targets,diagnostics=True,sample_matrix=True)
    assert matrix.shape==(3,5)
    assert sum(counts.values())==matrix.size
    assert np.allclose(search._visibility([.5,.5],0,targets),matrix.mean(axis=1))
    for i,target in enumerate(targets):
        for j,height in enumerate(search.visibility_heights):
            dx=target-search.camera_xyz[:2]
            if abs(np.arctan2(height-.25,np.linalg.norm(dx)))<=search.vfov and abs(np.arctan2(dx[1],dx[0]))<=search.hfov:
                assert matrix[i,j]==vm.visible(search.camera_xyz,[*target,height])
    assert 0<matrix[0].mean()<1


def test_heading_conditioned_region_and_visibility_absence():
    state=np.ones((60,60,48),dtype=np.uint8)
    state[25,18:42,:36]=2
    vm=VoxelMap("m",np.zeros(3),.05,state,{})
    cam={"T_WC":[[0,0,1,.5],[-1,0,0,1.5],[0,-1,0,.8],[0,0,0,1]],
         "horizontal_fov_deg":90,"vertical_fov_deg":100,"target_height_m":1.65}
    search=DemoSearch(vm,cam)
    f=ConstantVelocity()
    anchor=None
    for i in range(6):
        ns=1_000_000_000+i*100_000_000
        anchor=Belief("t","s","m",ns,ns,[.7+i*.05,1.5,.5,0],np.diag([.02,.02,.08,.08]),i+3)
        search.observe(anchor)
    stamp=anchor.time_ns+1_000_000_000
    velocity,strength=search._heading_estimate(anchor)
    assert velocity[0]>.49 and strength>0
    # Use deterministic mock visibility to isolate conditioning from ray geometry.
    clear=search.xy[:,1]<1.5
    search.visibility_cache[:]=clear.astype(float)
    for ns in range(anchor.time_ns+100_000_000,stamp+1,100_000_000):
        search.evidence(ns,True)
    p,_=search.distribution(anchor,f,stamp)
    assert np.isclose(p.sum(),1.) and np.all(p[clear]==0.)
    assert np.all(p[~clear]>=0.)
    future,_=search.distribution(anchor,f,stamp+3_000_000_000)
    assert future[clear].sum()>0.
    search.evidence(stamp,False)
    recovered,_=search.distribution(anchor,f,stamp)
    assert recovered[clear].sum()>0.
    search.reset_motion()
    assert search._heading_estimate(anchor)[1]==0.


def test_no_hidden_support_is_not_invented():
    vm=VoxelMap("m",np.zeros(3),.1,np.ones((30,30,30),np.uint8),{})
    cam={"T_WC":[[0,0,1,.5],[-1,0,0,.5],[0,-1,0,.8],[0,0,0,1]],
         "horizontal_fov_deg":90,"vertical_fov_deg":100,"target_height_m":1.65}
    search=DemoSearch(vm,cam)
    anchor=Belief("t","s","m",1_000_000_000,1_000_000_000,[1.,1.,0,0],np.diag([.1,.1,.1,.1]),5)
    search.visibility_cache[:]=1.
    for ns in range(1_100_000_000,2_000_000_001,100_000_000):
        search.evidence(ns,True)
    assert search.region(anchor,ConstantVelocity(),2_000_000_000) is None


def test_recursive_grid_mass_conservation_and_no_wall_crossing():
    from atlas.perception.search_belief import GridSearchBelief
    f=np.ones((20,20),bool);f[10,:]=False
    cells=np.argwhere(f);g=GridSearchBelief(f,cells,.1)
    p=np.zeros(len(cells));p[np.flatnonzero(np.all(cells==[5,10],axis=1))[0]]=1.
    g.seed(1,p,[.8,0],1.)
    vis=(cells[:,0]<7).astype(float)
    primary,support=g.current(1_000_000_001,vis)
    assert np.isclose(primary.sum(),1.) and not primary[vis==1].any()
    assert 0<support<=1
    before=g.p.copy()
    future=g.forecast(primary,30_000_000_001)
    assert np.isclose(future.sum(),1.) and not future[cells[:,0]>10].any()
    assert np.array_equal(before,g.p)
    repeat,_=g.current(1_000_000_001,vis)
    assert np.allclose(primary,repeat)
    assert np.array_equal(before,g.p)
