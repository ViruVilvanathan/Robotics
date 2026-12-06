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
    # A 0.60 m wall intersects lower rays but not the two highest rays.
    state[25,:,0:12]=2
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
    assert matrix[0].tolist()==[False,False,False,True,True]
    # The original 1.0 m wall blocks all five rays at this camera height.
    state[25,:,0:20]=2
    tall=DemoSearch(VoxelMap("m",np.zeros(3),.05,state,{}),camera)
    assert not tall._visibility([.5,.5],0,targets,sample_matrix=True)[0].any()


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


def test_flank_generator_bounded_and_reachable():
    from atlas.perception.demo_search import flank_routes, MAX_FLANK_ROUTES
    cells=[(x,y) for x in range(10,51) for y in range(8,52)
           if not (25<=x<=35 and 23<=y<=37)]
    excluded={(20,20),(20,40)}
    hits={(25,30,20):4,(25,31,20):2}
    attempted=[]
    def make(cell):
        assert cell in cells and cell not in excluded
        attempted.append(cell)
        return cell
    args=(hits,[.5,1.5],cells,np.zeros(2),.05,excluded,make)
    first=flank_routes(*args)
    assert 0<len(first)<=MAX_FLANK_ROUTES
    assert len(first)==len(set(first))
    assert any(c[1]<30 for c in first) and any(c[1]>31 for c in first)
    assert first==flank_routes(*args)
    assert flank_routes({},*args[1:])==[]
    assert flank_routes(hits,*args[1:-1],lambda c: None)==[]
    assert len(attempted)<=2*MAX_FLANK_ROUTES*8


def test_flank_addition_preserves_baseline_and_fov_recovery(monkeypatch):
    import atlas.perception.demo_search as demo
    real=demo.flank_routes
    camera={"T_WC":[[0,0,1,.65],[-1,0,0,1.5],[0,-1,0,.9],[0,0,0,1]],
            "horizontal_fov_deg":75,"vertical_fov_deg":100,"target_height_m":1.84}
    state=np.ones((80,60,48),np.uint8)
    state[25:35,25:35,:36]=2
    anchor=Belief("t","s","m",1,1,[2.8,1.5,0,0],np.diag([.02,.02,.1,.1]),5)
    def run(voxels,targets,helper):
        monkeypatch.setattr(demo,"flank_routes",helper)
        search=DemoSearch(voxels,camera)
        monkeypatch.setattr(search,"_sample",lambda *args: np.tile(targets,(32,1)))
        out,blocker,_=search.plan(anchor,ConstantVelocity(),1,[.65,1.5],0)
        return out,blocker,search.plan_diagnostics,search
    vm=VoxelMap("m",np.zeros(3),.05,state,{})
    baseline,_,old,_=run(vm,[2.8,1.5],lambda *args: [])
    augmented,blocker,new,search=run(vm,[2.8,1.5],real)
    assert blocker is not None
    assert new["routes"]["occluder_routes"]>0
    assert new["routes"]["global_routes"]==old["routes"]["global_routes"]
    global_rows=[{k:v for k,v in c.items() if k!="candidate_source"}
                 for c in new["evaluated"] if c["candidate_source"]!="occluder_flank"]
    assert global_rows==[{k:v for k,v in c.items() if k!="candidate_source"}
                         for c in old["evaluated"]]
    assert max([0.]+[c["score"] for c in augmented])>=max([0.]+[c["score"] for c in baseline])
    for c in new["evaluated"]:
        if c["candidate_source"]=="occluder_flank":
            assert c["arrival_s"]<=6
            for a,b in zip(c["path_xy"],c["path_xy"][1:]):
                a,b=np.asarray(a),np.asarray(b)
                for xy in np.linspace(a,b,max(2,int(np.ceil(np.linalg.norm(b-a)/.0125))+1)):
                    assert search.clear[vm.index([*xy,.2])[:2]]
    # No mapped blocker: no extra candidates; the existing rotation must win.
    open_map=VoxelMap("m",np.zeros(3),.05,np.ones_like(state),{})
    before,_,_,_=run(open_map,[.65,2.5],lambda *args: [])
    after,blocker,diag,_=run(open_map,[.65,2.5],real)
    assert blocker is None and diag["routes"]["occluder_routes"]==0
    assert before==after and after and after[0]["action"]=="rotate"


def test_uint8_visibility_preserves_outside_map_diagnostics_across_batches():
    state = np.ones((30, 30, 20), dtype=np.uint8)
    state[15, 10, :] = 2
    state[15, 20, :] = 0
    vm = VoxelMap("m", np.zeros(3), .1, state, {})
    camera = {
        "T_WC": [[0, 0, 1, .55], [-1, 0, 0, 1.55],
                 [0, -1, 0, 1.2], [0, 0, 0, 1]],
        "horizontal_fov_deg": 120, "vertical_fov_deg": 90,
    }
    search = DemoSearch(vm, camera)
    # Free, occupied, unknown, upper X boundary, lower Y boundary.
    targets = np.tile([[1.55, 1.55], [1.55, 1.05], [1.55, 2.05],
                       [3.55, 1.55], [2.55, -.25]], (9, 1))
    expected = np.tile([True, False, False, False, False], 9)
    before = vm.state.copy()
    matrix, counts = search._visibility(
        [.55, 1.55], 0, targets, diagnostics=True, sample_matrix=True)
    assert matrix.shape == (45, 1)  # exercises more than one 32-ray batch
    assert np.array_equal(matrix[:, 0], expected)
    assert counts["visible"] == 9
    assert counts["ray_occupied"] == 9
    assert counts["ray_unknown"] == 9
    assert counts["ray_outside_map"] == 18
    assert sum(counts.values()) == len(targets)
    assert np.array_equal(search._visibility([.55, 1.55], 0, targets), expected)
    assert vm.state.dtype == np.uint8
    assert np.array_equal(vm.state, before)
