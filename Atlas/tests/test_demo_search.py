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
