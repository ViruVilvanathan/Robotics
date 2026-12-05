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
SPEED_M_S = .6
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
        # Person support has no robot footprint inflation. Unknown stays unknown.
        self.floor = (voxels.state[:,:,z0:z1+1] == 1).all(axis=2)
        self.cells = np.argwhere(self.floor)
        self.xy = self.origin+(self.cells+.5)*self.r
        self.clear = traversability(voxels)
        self.anchor_key = None
        self.distances = None
        self.pose_key = None
        self.routes = []
        self.camera_xyz = np.asarray(camera["T_WC"], float)[:3,3]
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
            if distances[i] > slack:
                self.distances = None
            else:
                d, _ = paths_from(self.floor, tuple(self.cells[i]))
                self.distances = np.array([d.get(tuple(c), np.inf)*self.r for c in self.cells])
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
        start3 = self.voxels.index([*robot_xy,.2])
        if start3 is None:
            return []
        start = start3[:2]
        dist, prev = paths_from(self.clear,start)
        if not dist:
            return []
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
        self.routes = [(np.asarray([robot_xy],float),0.,0.,float(yaw))]
        selected=distributed_cells(list(routes),start,self.r)
        if routes:
            near=min(routes,key=lambda c:(routes[c][1],c))
            if near not in selected and len(selected)<MAX_VIEWS:
                selected.append(near)
        self.routes.extend(routes[c] for c in selected)
        return self.routes

    def _sample(self, anchor, filter_, stamp):
        result = self.distribution(anchor,filter_,stamp)
        if result is None:
            return np.empty((0,2))
        p,_ = result
        idx = np.searchsorted(np.cumsum(p),(np.arange(SAMPLES)+.5)/SAMPLES)
        return self.xy[np.minimum(idx,len(p)-1)]

    def _visibility(self, position, yaw, targets):
        camera = np.r_[position,self.camera_xyz[2]]
        delta = targets-camera[:2]
        horizontal = np.linalg.norm(delta,axis=1)
        dz = 1.2-camera[2]
        angles = np.arctan2(delta[:,1],delta[:,0])
        eligible = (horizontal>1e-6)&(np.hypot(horizontal,dz)<=7.)&(np.abs(wrap(angles-yaw))<=self.hfov)&(np.abs(np.arctan2(dz,horizontal)-self.pitch)<=self.vfov)
        visible = np.zeros(len(targets),bool)
        for i in np.flatnonzero(eligible):
            visible[i] = self.voxels.visible(camera,[*targets[i],1.2])
        return visible

    def plan(self, anchor, filter_, now_ns, robot_xy, yaw):
        routes = self._routes(robot_xy,yaw)
        initial = self._sample(anchor,filter_,now_ns)
        if len(initial)==0 or not routes:
            return [], None, "No supported target region or reachable camera pose"
        # Blocker is a hypothesis aggregated across target samples, not proof.
        hits = Counter()
        hit_data = {}
        for target in initial:
            hit = occluding_voxel(self.voxels,self.camera_xyz,target)
            if hit:
                key=tuple(hit["index"])
                hits[key]+=1
                hit_data[key]=hit
        blocker = None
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
                    continue
                # Shared future samples for baseline and candidate; round UP to a
                # half-second for bounded computation and conservative timing.
                bucket=int(np.ceil(arrival*2))
                if bucket not in sample_cache:
                    targets=self._sample(anchor,filter_,now_ns+int(bucket*.5*1e9))
                    sample_cache[bucket]=(targets,self._visibility(robot_xy,yaw,targets) if len(targets) else np.zeros(0,bool))
                targets,base=sample_cache[bucket]
                if len(targets)==0:
                    continue
                new=self._visibility(position,h,targets)
                visible=float(new.mean())
                baseline=float(base.mean())
                gain=visible-baseline
                score=gain-.025*arrival
                if score<=0 or gain<1/SAMPLES:
                    continue
                candidates.append(dict(xy=position.tolist(),yaw_rad=h,path_xy=route.tolist(),
                    length_m=length,arrival_s=arrival,visible_fraction=visible,
                    recovery_proxy=visible,baseline_visible_fraction=baseline,
                    visibility_gain=gain,newly_visible_fraction=float((new&~base).mean()),
                    score=score, action="rotate" if length<1e-6 else "translate"))
        candidates.sort(key=lambda c:(-c["score"],c["arrival_s"],c["length_m"]))
        return candidates[:8], blocker, "Positive visibility gain" if candidates else "No viewpoint improves estimated visibility"
