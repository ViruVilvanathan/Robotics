"""Arrival-time probability-weighted visibility planner.

No detection/identity probabilities have been empirically calibrated. The score
is an interpretable proxy, not demonstrated entropy reduction. Unknown cells
block both motion and optimistic visibility.
"""
from dataclasses import dataclass
from heapq import heappop,heappush
import math
import hashlib
import json
import numpy as np
from .belief import Belief, ConstantVelocity
from .grid import VoxelMap

ROBOT_SPEED_M_S = 0.6
ROBOT_TURN_RAD_S = 1.5
ROBOT_RADIUS_M = .22
ROBOT_HEIGHT_M = .45
FLOOR_MARGIN_M = .12
TARGET_HEIGHT_M = 1.2


def traversability(voxels, robot_height=ROBOT_HEIGHT_M, robot_radius=ROBOT_RADIUS_M):
    """The exact configuration-space grid used by path search."""
    return voxels.ground_clearance(robot_height, robot_radius, floor_margin_m=FLOOR_MARGIN_M)


def planning_grid(voxels, *, max_cells=250_000):
    """Export the planner's exact XY cells, without decimation.

    [ix,iy]: 0 unknown, 1 occupied, 2 free but insufficient footprint
    clearance, 3 traversable. Visibility uses the underlying 3D voxels.
    """
    if math.prod(voxels.state.shape[:2]) > max_cells:
        raise ValueError("Planning grid exceeds exact display budget")
    clear = traversability(voxels)
    z0 = int(np.floor((FLOOR_MARGIN_M-voxels.origin[2])/voxels.resolution))
    z1 = int(np.floor((ROBOT_HEIGHT_M-voxels.origin[2])/voxels.resolution))
    band = voxels.state[:,:,z0:z1+1]
    cells = np.zeros(clear.shape, dtype=np.uint8)
    cells[(band == 1).all(axis=2)] = 2
    cells[(band == 2).any(axis=2)] = 1
    cells[clear] = 3
    policy = dict(map_id=voxels.map_id, origin=voxels.origin.tolist(),
                  resolution=float(voxels.resolution), shape=list(clear.shape),
                  robot_height_m=ROBOT_HEIGHT_M, robot_radius_m=ROBOT_RADIUS_M,
                  floor_margin_m=FLOOR_MARGIN_M)
    digest = hashlib.sha256(json.dumps(policy,sort_keys=True).encode())
    digest.update(np.ascontiguousarray(voxels.state).tobytes())
    return dict(schema="atlas-planning-grid/1", **policy, grid_id=digest.hexdigest(),
                rows=["".join(map(str,row)) for row in cells])


def occluding_voxel(voxels, camera_xyz, target_xy, *, target_height_m=TARGET_HEIGHT_M):
    """First *known occupied* voxel on the hypothesized camera-to-target ray.

    If unknown space occurs first, do not attribute the disappearance to a
    specific obstacle. This is a map-conditioned hypothesis, not proof.
    """
    for idx in voxels.ray_indices(camera_xyz, [*target_xy, target_height_m]):
        if idx is None or voxels.state[idx] == 0:
            return None
        if voxels.state[idx] == 2:
            lower = voxels.origin + np.asarray(idx) * voxels.resolution
            return dict(kind="mapped_occlusion_hypothesis", index=list(map(int,idx)),
                        lower=lower.tolist(), upper=(lower+voxels.resolution).tolist())
    return None


def paths_from(clear,start):
    """Shortest four-connected paths; all cells must have full clearance."""
    if (not 0<=start[0]<clear.shape[0] or not 0<=start[1]<clear.shape[1]
            or not clear[start]):
        return {},{}
    dist={start:0}
    previous={}
    q=[(0,start)]
    while q:
        cost,u=heappop(q)
        if cost!=dist[u]:
            continue
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            v=(u[0]+dx,u[1]+dy)
            if not (0<=v[0]<clear.shape[0] and 0<=v[1]<clear.shape[1] and clear[v]):
                continue
            if cost+1<dist.get(v,float("inf")):
                dist[v]=cost+1
                previous[v]=u
                heappush(q,(cost+1,v))
    return dist,previous


def _path(previous,start,goal):
    seq=[goal]
    while seq[-1]!=start:
        seq.append(previous[seq[-1]])
    return seq[::-1]


def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi


@dataclass(frozen=True)
class Candidate:
    xy: tuple[float,float]
    yaw_rad: float
    path_xy: tuple[tuple[float,float],...]
    length_m: float
    arrival_s: float
    visible_fraction: float
    recovery_proxy: float
    score: float


class SimulatedRecovery:
    """Execute a planned route with the same turn and travel rates as the planner."""

    def __init__(self, path_xy, initial_yaw, final_yaw):
        route = np.asarray(path_xy, dtype=float)
        if (route.ndim != 2 or route.shape[1] != 2 or len(route) == 0 or
                not np.isfinite(route).all() or not np.isfinite([initial_yaw, final_yaw]).all()):
            raise ValueError("Invalid simulated recovery path")
        self.waypoints = [(0., route[0], float(wrap(initial_yaw)))]
        for begin, end in zip(route, route[1:]):
            delta = end - begin
            length = float(np.linalg.norm(delta))
            if length > 0.:
                yaw = float(np.arctan2(delta[1], delta[0]))
                self._advance(begin, yaw, abs(wrap(yaw - self.waypoints[-1][2])) / ROBOT_TURN_RAD_S)
                self._advance(end, yaw, length / ROBOT_SPEED_M_S)
        self._advance(route[-1], float(wrap(final_yaw)),
                      abs(wrap(final_yaw - self.waypoints[-1][2])) / ROBOT_TURN_RAD_S)

    def _advance(self, xy, yaw, duration_s):
        if duration_s > 0.:
            self.waypoints.append((self.waypoints[-1][0] + duration_s, xy, yaw))

    def pose_at(self, elapsed_s):
        duration, xy, yaw = self.waypoints[-1]
        elapsed = min(max(float(elapsed_s), 0.), duration)
        for (start_s, start_xy, start_yaw), (end_s, end_xy, end_yaw) in zip(
                self.waypoints, self.waypoints[1:]):
            if elapsed < end_s:
                fraction = (elapsed - start_s) / (end_s - start_s)
                xy = start_xy + fraction * (end_xy - start_xy)
                yaw = wrap(start_yaw + fraction * wrap(end_yaw - start_yaw))
                break
        return dict(xy=xy.tolist(), yaw_rad=float(yaw), elapsed_s=elapsed,
                    duration_s=duration, state="moving" if elapsed < duration else "arrived")


def plan(voxels: VoxelMap, belief: Belief, filter_: ConstantVelocity, *,
         robot_xy, robot_yaw, robot_radius=ROBOT_RADIUS_M, robot_height=ROBOT_HEIGHT_M,
         camera_height=1.15, target_height=TARGET_HEIGHT_M, speed=ROBOT_SPEED_M_S, turn_rate=ROBOT_TURN_RAD_S,
         horizontal_fov_deg=75.,vertical_fov_deg=55.,range_m=7.,
         max_arrival_s=1.5,travel_cost=.05,detect_proxy=1.,identity_proxy=1.,
         samples=128,seed=5,candidate_stride=2,max_candidates=256):
    if belief.map_id!=voxels.map_id:
        raise ValueError("Belief and map mismatch")
    values=[robot_radius,robot_height,camera_height,target_height,speed,turn_rate,
            horizontal_fov_deg,vertical_fov_deg,range_m,max_arrival_s,travel_cost,
            detect_proxy,identity_proxy,robot_yaw,*robot_xy]
    if (not np.isfinite(values).all() or min(values[:6])<=0 or
            not 0<horizontal_fov_deg<180 or not 0<vertical_fov_deg<180 or
            min(range_m,max_arrival_s)<=0 or travel_cost<0 or
            not 0<=detect_proxy<=1 or not 0<=identity_proxy<=1 or
            not 8<=samples<=4096 or candidate_stride<1 or max_candidates<1):
        raise ValueError("Invalid planning settings")
    clear=traversability(voxels,robot_height,robot_radius)
    start3=voxels.index([*robot_xy,.2])
    if start3 is None:
        return []
    start=start3[:2]
    dist,prev=paths_from(clear,start)
    if not dist:
        return []
    rng=np.random.default_rng(seed)
    standard=rng.normal(size=(samples,2))
    results=[]
    def xy(cell):
        return tuple(voxels.center((*cell,0))[:2])
    # Deterministic ordering, cap computational cost.
    cells=[c for c in sorted(dist,key=lambda c:(dist[c],c))
           if c==start or (c[0]%candidate_stride==0 and c[1]%candidate_stride==0)]
    for cell in cells[:max_candidates]:
        cells_path=_path(prev,start,cell)
        route=[tuple(robot_xy)]
        for c in cells_path:
            point=xy(c)
            if np.linalg.norm(np.subtract(point,route[-1]))>1e-9:
                route.append(point)
        length=0.;turns=0.;heading=robot_yaw
        for a,b in zip(route,route[1:]):
            delta=np.subtract(b,a)
            yaw=float(np.arctan2(delta[1],delta[0]))
            turns+=abs(wrap(yaw-heading))
            length+=float(np.linalg.norm(delta))
            heading=yaw
        transit=length/speed+turns/turn_rate
        # Compare fixed candidate yaws; arrival includes final turning time.
        for yaw in np.linspace(-np.pi,np.pi,8,endpoint=False):
            arrival=transit+abs(wrap(yaw-heading))/turn_rate
            if arrival>max_arrival_s:
                continue
            at=filter_.predict(belief,belief.time_ns+int(arrival*1e9))
            eig,vec=np.linalg.eigh(at.P[:2,:2])
            points=at.mean[:2]+standard@(vec@np.diag(np.sqrt(np.maximum(eig,0)))).T
            pos=xy(cell)
            camera=np.array([*pos,camera_height])
            # At the current cell with an off-center robot, use actual position
            # only after the route reaches the cell center.
            count=0
            for target in points:
                delta=target-camera[:2]
                horizontal=float(np.linalg.norm(delta))
                dz=target_height-camera_height
                if (horizontal<=1e-6 or np.hypot(horizontal,dz)>range_m or
                    abs(wrap(np.arctan2(delta[1],delta[0])-yaw))>np.deg2rad(horizontal_fov_deg/2)
                    or abs(np.arctan2(dz,horizontal))>np.deg2rad(vertical_fov_deg/2)):
                    continue
                if voxels.visible(camera,[*target,target_height]):
                    count+=1
            visibility=count/samples
            recovery=visibility*detect_proxy*identity_proxy
            results.append(Candidate(pos,float(yaw),tuple(route),length,arrival,
                                      visibility,recovery,recovery-travel_cost*arrival))
    return sorted(results,key=lambda c:(-c.score,c.arrival_s,c.xy,c.yaw_rad))
