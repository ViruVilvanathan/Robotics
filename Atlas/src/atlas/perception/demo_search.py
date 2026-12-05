"""Bounded, map-conditioned search and advisory next-best-view for estimated demos.

This is a conditional heuristic, not a calibrated posterior or physical navigation.
The surveyed EvidenceSession and legacy planner are unchanged.
"""
from collections import Counter
import numpy as np
from .planner import paths_from, _path, wrap, traversability, occluding_voxel


SHORT_S = 1.5
SEARCH_DIFFUSION = .25  # m^2/s after constant-velocity horizon; provisional
TARGET_SPEED_M_S = 2.0
ARRIVAL_BUDGET_S = 6.
SPEED_M_S = 1.2  # advisory walking-speed camera, not physical control
TURN_RAD_S = 1.5
VIEW_SPACING_M = .30
MAX_VIEWS = 24
SAMPLES = 32


def compress_route(route):
    """Remove collinear intermediate cell centres without cutting corners."""
    out = []
    for point in route:
        p = np.asarray(point, float)
        if out and np.linalg.norm(p-out[-1]) < 1e-9:
            continue
        if len(out) >= 2:
            a, b = out[-1]-out[-2], p-out[-1]
            if abs(a[0]*b[1]-a[1]*b[0]) < 1e-10 and a@b > 0:
                out.pop()
        out.append(p)
    return np.asarray(out)


def route_cost(route, heading):
    length = turns = 0.
    for a, b in zip(route, route[1:]):
        delta = b-a
        h = float(np.arctan2(delta[1], delta[0]))
        turns += abs(wrap(h-heading))
        heading = h
        length += float(np.linalg.norm(delta))
    return length, length/SPEED_M_S+turns/TURN_RAD_S, heading


def distributed_cells(cells, start, resolution, count=MAX_VIEWS):
    """Metric-spacing, deterministic farthest-point selection, including far cells."""
    if not cells:
        return []
    ordered = sorted(cells)
    coords = np.asarray(ordered, float)*resolution
    distance = np.linalg.norm(coords-np.asarray(start)*resolution, axis=1)
    selected = []
    for _ in range(min(count, len(ordered))):
        i = int(np.argmax(distance))
        if distance[i] < VIEW_SPACING_M:
            break
        selected.append(ordered[i])
        distance = np.minimum(distance, np.linalg.norm(coords-coords[i], axis=1))
    return selected


class DemoSearch:
    def __init__(self, voxels, camera):
        self.voxels, self.camera = voxels, camera
        self.r = voxels.resolution
        self.origin = voxels.origin[:2]
        z0 = int(np.floor((.12-voxels.origin[2])/self.r))
        z1 = int(np.floor((.45-voxels.origin[2])/self.r))
        if not 0 <= z0 <= z1 < voxels.state.shape[2]:
            raise ValueError("Target support height outside map")
        # Shared conservative walkable space for the target and camera in this demo.
        self.clear = traversability(voxels)
        self.floor = self.clear
        self.cells = np.argwhere(self.floor)
        self.xy = self.origin+(self.cells+.5)*self.r
        self.anchor_diagnostics = {}
        self.route_diagnostics = {}
        self.plan_diagnostics = {}
        self.anchor_key = None
        self.distances = None
        self.pose_key = None
        self.routes = []
        self.camera_xyz = np.asarray(camera["T_WC"], float)[:3,3]
        self.visibility_height = .815*float(camera["target_height_m"]) if "target_height_m" in camera else 1.2
        forward = np.asarray(camera["T_WC"], float)[:3,2]
        self.pitch = float(np.arctan2(forward[2], np.linalg.norm(forward[:2])))
        self.hfov = np.deg2rad(float(camera["horizontal_fov_deg"]))/2
        self.vfov = np.deg2rad(float(camera["vertical_fov_deg"]))/2

    def distribution(self, anchor, filter_, stamp):
        """Conditional mass on known reachable floor, with explicit excluded mass.

        Short-term constant velocity, then a stationary-centred diffusion model.
        Map registration and target ground truth are not independently validated.
        """
        if len(self.cells) == 0:
            return None
        gap = max(0., (stamp-anchor.time_ns)/1e9)
        short = min(gap, SHORT_S)
        projected = filter_.predict(anchor, anchor.time_ns+int(short*1e9))
        mean = projected.mean[:2]
        P = projected.P[:2,:2] + np.eye(2)*SEARCH_DIFFUSION*max(0.,gap-SHORT_S)
        # Build reachability once per last accepted observation.
        key = anchor.time_ns
        if key != self.anchor_key:
            distances = np.linalg.norm(self.xy-anchor.mean[:2], axis=1)
            # Retain uncertainty about the estimated anchor; don't teleport across walls.
            i = int(np.argmin(distances))
            slack = max(.35, min(1., float(anchor.ellipse()[0][0])))
            self.anchor_diagnostics = dict(anchor_xy=anchor.mean[:2].tolist(),
                anchor_velocity_xy=anchor.mean[2:].tolist(), nearest_cell=self.cells[i].tolist(),
                nearest_xy=self.xy[i].tolist(), snap_distance_m=float(distances[i]),
                snap_limit_m=slack, shared_clear_cells=len(self.cells))
            if distances[i] > slack:
                self.distances = None
                self.anchor_diagnostics["reason"]="anchor too far from shared walkable space"
            else:
                d, _ = paths_from(self.floor, tuple(self.cells[i]))
                self.distances = np.array([d.get(tuple(c), np.inf)*self.r for c in self.cells])
                self.anchor_diagnostics["connected_cells"]=len(d)
            self.anchor_key = key
        if self.distances is None:
            return None
        slack = max(.35, min(1., float(anchor.ellipse()[0][0])))
        reachable = self.distances <= slack+TARGET_SPEED_M_S*gap
        delta = self.xy-mean
        inv = np.linalg.inv(P+np.eye(2)*1e-9)
        density = np.exp(-.5*np.einsum("ni,ij,nj->n",delta,inv,delta))
        density *= reachable
        total = density.sum()
        if total <= 1e-12:
            return None
        mass = min(1., float(total*self.r**2/(2*np.pi*np.sqrt(np.linalg.det(P+np.eye(2)*1e-9)))))
        return density/total, mass

    def region(self, anchor, filter_, stamp):
        result = self.distribution(anchor, filter_, stamp)
        if result is None:
            return None
        p, mass = result
        order = np.argsort(-p, kind="stable")
        n = min(len(order), int(np.searchsorted(np.cumsum(p[order]), .95))+1)
        mask = np.zeros(self.floor.shape, bool)
        chosen = self.cells[order[:n]]
        mask[tuple(chosen.T)] = True
        # Exact cell boundary runs; no arbitrary clipping of the Kalman ellipse.
        runs = []
        for ix, row in enumerate(mask):
            edges = np.flatnonzero(np.diff(np.r_[False,row,False]))
            runs.extend([ix,int(a),int(b)] for a,b in zip(edges[::2],edges[1::2]))
        return dict(schema="atlas-search-region/1", runs=runs,
                    conditional_probability=float(p[order[:n]].sum()),
                    supported_prior_mass=mass, area_m2=n*self.r**2,
                    peak_xy=self.xy[order[0]].tolist(),
                    policy="reachable_known_floor_conditional")

    def _routes(self, robot_xy, yaw):
        key = (tuple(robot_xy),float(yaw))
        if key == self.pose_key:
            return self.routes
        self.pose_key, self.routes = key, []
        self.route_diagnostics = dict(camera_xy=list(robot_xy),yaw_rad=float(yaw),
            speed_m_s=SPEED_M_S,turn_rad_s=TURN_RAD_S,arrival_budget_s=ARRIVAL_BUDGET_S,
            shared_clear_cells=int(self.clear.sum()))
        self.routes=[(np.asarray([self.camera_xyz[:2]],float),0.,0.,float(yaw))]
        start3 = self.voxels.index([*robot_xy,.2])
        if start3 is None:
            self.route_diagnostics["reason"]="walking start outside map"
            return self.routes
        start = start3[:2]
        dist, prev = paths_from(self.clear,start)
        self.route_diagnostics.update(start_cell=list(start),connected_cells=len(dist))
        if not dist:
            self.route_diagnostics["reason"]="walking start not clear; rotation only"
            return self.routes
        # Coarse physical spacing, not nearest N cells of a high-resolution grid.
        reachable = [c for c,d in dist.items() if c!=start and d*self.r <= SPEED_M_S*ARRIVAL_BUDGET_S]
        # Physical lattice decimation plus a near and far cell, then cap route work.
        stride=max(1,int(np.ceil(.15/self.r)))
        pool=[c for c in reachable if c[0]%stride==0 and c[1]%stride==0]
        if reachable:
            pool.extend([min(reachable,key=lambda c:(dist[c],c)),max(reachable,key=lambda c:(dist[c],c))])
        pool=list(set(pool))
        if len(pool)>512:
            pool=distributed_cells(pool,start,self.r,512)
        # Compute full transit cost before selecting a spatially diverse subset.
        routes = {}
        for c in pool:
            # The segment to the first adjacent cell stays inside the union of
            # the clear start cell and that adjacent cell; avoid a spurious
            # turn to the current cell centre.
            raw = [robot_xy]+[self.origin+(np.asarray(q)+.5)*self.r for q in _path(prev,start,c)[1:]]
            route = compress_route(raw)
            length, transit, heading = route_cost(route,yaw)
            if transit <= ARRIVAL_BUDGET_S:
                routes[c] = (route,length,transit,heading)
        # Rotation originates at the physical camera, not the walking start.
        selected=distributed_cells(list(routes),start,self.r)
        if routes:
            near=min(routes,key=lambda c:(routes[c][1],c))
            if near not in selected and len(selected)<MAX_VIEWS:
                selected.append(near)
        self.routes.extend(routes[c] for c in selected)
        self.route_diagnostics.update(within_distance_budget=len(reachable),sampled_cells=len(pool),
            feasible_routes=len(routes),selected_routes=len(self.routes),
            max_selected_length_m=max(r[1] for r in self.routes))
        return self.routes

    def _sample(self, anchor, filter_, stamp):
        result = self.distribution(anchor,filter_,stamp)
        if result is None:
            return np.empty((0,2))
        p,_ = result
        idx = np.searchsorted(np.cumsum(p),(np.arange(SAMPLES)+.5)/SAMPLES)
        return self.xy[np.minimum(idx,len(p)-1)]

    def _visibility(self, position, yaw, targets, *, diagnostics=False):
        camera = np.r_[position,self.camera_xyz[2]]
        delta = targets-camera[:2]
        horizontal = np.linalg.norm(delta,axis=1)
        dz = self.visibility_height-camera[2]
        angles = np.arctan2(delta[:,1],delta[:,0])
        in_range = (horizontal>1e-6)&(np.hypot(horizontal,dz)<=7.)
        in_horizontal = np.abs(wrap(angles-yaw))<=self.hfov
        in_vertical = np.abs(np.arctan2(dz,horizontal)-self.pitch)<=self.vfov
        eligible = in_range&in_horizontal&in_vertical
        visible = np.zeros(len(targets),bool)
        counts=Counter(out_of_range=int((~in_range).sum()),
            outside_horizontal_fov=int((in_range&~in_horizontal).sum()),
            outside_vertical_fov=int((in_range&in_horizontal&~in_vertical).sum()))
        # Vectorized ray sampling, identical quarter-voxel policy to VoxelMap.visible.
        for i in np.flatnonzero(eligible):
            target=np.r_[targets[i],self.visibility_height]
            n=max(1,int(np.ceil(np.linalg.norm(target-camera)/(self.r*.25))))
            if n>20000:
                raise ValueError("Ray exceeds bounded traversal budget")
            ray=camera+(target-camera)*(np.arange(n+1,dtype=float)/n)[:,None]
            idx=np.floor((ray-self.voxels.origin)/self.r).astype(np.intp)
            inside=((idx>=0)&(idx<self.voxels.state.shape)).all(axis=1)
            states=np.full(n+1,-1,dtype=np.int8)
            states[inside]=self.voxels.state[tuple(idx[inside].T)]
            failures=np.flatnonzero(states!=1)
            visible[i]=len(failures)==0
            if diagnostics:
                kind="visible" if visible[i] else {-1:"ray_outside_map",0:"ray_unknown",2:"ray_occupied"}[int(states[failures[0]])]
                counts[kind]+=1
        return (visible,dict(counts)) if diagnostics else visible

    def plan(self, anchor, filter_, now_ns, robot_xy, yaw):
        routes = self._routes(robot_xy,yaw)
        initial = self._sample(anchor,filter_,now_ns)
        self.plan_diagnostics=dict(routes=dict(self.route_diagnostics),
            anchor=dict(self.anchor_diagnostics),current_sample_xy=initial.tolist(),
            sample_count=SAMPLES, target_speed_bound_m_s=TARGET_SPEED_M_S,
            camera_xy=self.camera_xyz[:2].tolist(),walking_start_xy=list(robot_xy),
            visibility_height_m=self.visibility_height,
            evaluated=[], rejected_arrival=0, rejected_no_samples=0, forecast_samples={})
        if len(initial)==0 or not routes:
            return [], None, "No supported target region or reachable camera pose"
        # Blocker is a hypothesis aggregated across target samples, not proof.
        hits = Counter()
        hit_data = {}
        for target in initial:
            hit = occluding_voxel(self.voxels,self.camera_xyz,target,target_height_m=self.visibility_height)
            if hit:
                key=tuple(hit["index"])
                hits[key]+=1
                hit_data[key]=hit
        blocker = None
        self.plan_diagnostics["blocker_counts"]=[dict(index=list(k),count=n) for k,n in hits.most_common()]
        if hits:
            key,count=hits.most_common(1)[0]
            blocker=dict(hit_data[key],sample_fraction=count/len(initial))
        candidates = []
        sample_cache={}
        for route,length,transit,heading in routes:
            position=route[-1]
            delta=initial.mean(axis=0)-position
            facing=float(np.arctan2(delta[1],delta[0]))
            # Three useful yaws; preserve the explicit in-place alternative.
            headings=[facing, float(wrap(facing-self.hfov*.65)), float(wrap(facing+self.hfov*.65))]
            if length==0:
                headings.append(float(yaw))
            for h in headings:
                arrival=transit+abs(wrap(h-heading))/TURN_RAD_S
                if arrival>ARRIVAL_BUDGET_S:
                    self.plan_diagnostics["rejected_arrival"]+=1
                    continue
                # Shared future samples for baseline and candidate; round UP to a
                # half-second for bounded computation and conservative timing.
                bucket=int(np.ceil(arrival*2))
                if bucket not in sample_cache:
                    targets=self._sample(anchor,filter_,now_ns+int(bucket*.5*1e9))
                    base,base_counts=self._visibility(self.camera_xyz[:2],yaw,targets,diagnostics=True) if len(targets) else (np.zeros(0,bool),{})
                    sample_cache[bucket]=(targets,base)
                    self.plan_diagnostics["forecast_samples"][str(bucket)]=dict(offset_s=bucket*.5,
                        xy=targets.tolist(),baseline_ray_counts=base_counts)
                targets,base=sample_cache[bucket]
                if len(targets)==0:
                    self.plan_diagnostics["rejected_no_samples"]+=1
                    continue
                new,counts=self._visibility(position,h,targets,diagnostics=True)
                visible=float(new.mean())
                baseline=float(base.mean())
                gain=visible-baseline
                score=gain-.025*arrival
                accepted=score>0 and gain>=1/SAMPLES
                candidate=dict(xy=position.tolist(),yaw_rad=h,path_xy=route.tolist(),
                    length_m=length,arrival_s=arrival,visible_fraction=visible,
                    recovery_proxy=visible,baseline_visible_fraction=baseline,
                    visibility_gain=gain,newly_visible_fraction=float((new&~base).mean()),
                    score=score, action="rotate" if length<1e-6 else "translate")
                self.plan_diagnostics["evaluated"].append(dict(candidate,
                    accepted=accepted, forecast_bucket=bucket, ray_counts=counts,
                    reason="positive_gain" if accepted else "insufficient_gain_or_travel_cost"))
                if accepted:
                    candidates.append(candidate)
        candidates.sort(key=lambda c:(-c["score"],c["arrival_s"],c["length_m"]))
        self.plan_diagnostics["accepted_count"]=len(candidates)
        return candidates[:8], blocker, "Positive visibility gain" if candidates else self.route_diagnostics.get("reason","No viewpoint improves estimated visibility")
