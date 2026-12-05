import numpy as np
import pytest
from atlas.perception.grid import VoxelMap, UNKNOWN, FREE, OCCUPIED
from atlas.perception.planner import paths_from, plan
from atlas.perception.geometry import FrameRef, GroundMeasurement
from atlas.perception.belief import ConstantVelocity


def test_unknown_is_not_traversable_or_visible():
    state=np.full((10,10,12),FREE,np.uint8)
    state[5,:,:]=UNKNOWN
    vm=VoxelMap("map",[0,0,0],.2,state,{})
    assert not vm.visible([.5,.5,1.],[1.5,.5,1.])
    clear=vm.ground_clearance(.4,.1)
    dist,_=paths_from(clear,(2,2))
    assert (7,2) not in dist


def test_occupied_wins_visibility_and_map_persists(tmp_path):
    state=np.full((10,10,12),FREE,np.uint8)
    state[5,2:8,:]=OCCUPIED
    vm=VoxelMap("map",[0,0,0],.2,state,{})
    assert not vm.visible([.5,.7,1.],[1.5,.7,1.])
    assert vm.visible([.5,.1,1.],[1.5,.1,1.])
    file=tmp_path/"grid.npz"
    vm.save(file)
    np.testing.assert_array_equal(VoxelMap.load(file).state,state)


def test_reachable_arrival_and_belief_not_mutated():
    state=np.full((20,20,15),FREE,np.uint8)
    vm=VoxelMap("map",[0,0,0],.2,state,{})
    kf=ConstantVelocity(q=.1,velocity_sigma=.3)
    m=GroundMeasurement(FrameRef("session","camera",1,1_000_000_000,"map","cal"),
                        "person",[2.5,1.5],np.eye(2)*.02)
    b=kf.initialize(m)
    candidates=plan(vm,b,kf,robot_xy=(1.5,1.5),robot_yaw=0.,
                    robot_radius=.1,max_arrival_s=1.0,samples=32)
    assert candidates
    assert candidates[0].visible_fraction>.5
    assert all(c.arrival_s<=1. for c in candidates)
    assert all(c.path_xy[0]==(1.5,1.5) for c in candidates)
    assert b.observation_count==1 and b.status=="OBSERVED"
    with pytest.raises(ValueError):
        plan(VoxelMap("wrong",[0,0,0],.2,state,{}),b,kf,
             robot_xy=(1.5,1.5),robot_yaw=0.)
