"""Bounded, map-conditioned search and advisory next-best-view for estimated demos.

This is a conditional heuristic, not a calibrated posterior or physical navigation.
The surveyed EvidenceSession and legacy planner are unchanged.
"""
from collections import Counter, deque
import numpy as np
from .planner import paths_from, _path, wrap, traversability, occluding_voxel
from .search_belief import GridSearchBelief


SHORT_S = 1.5
TARGET_SPEED_M_S = 2.0
ARRIVAL_BUDGET_S = 6.
SPEED_M_S = 1.2  # advisory walking-speed camera, not physical control
TURN_RAD_S = 1.5
VIEW_SPACING_M = .30
MAX_VIEWS = 24
SAMPLES = 32
START_RESOLVE_M = .10  # small demo placement discrepancy; never bridge occupied/unknown
BODY_HEIGHT_FRACTIONS = (.20,.40,.60,.80,.95)
HEADING_WINDOW_S = 1.
MIN_HEADING_SPEED = .15
NEGATIVE_EVIDENCE_S = .75
MAX_NEW_VISIBILITY_CELLS = 4096
FLANK_OFFSETS_M = (.45, .75)
FLANK_DEPTHS_M = (-.45, 0., .45)
FLANK_SNAP_M = .35
MAX_FLANK_ROUTES = 12


def flank_routes(hits, camera_xy, cells, origin, resolution, excluded, make_route):
    """Bounded local proposals around first occupied ray hits, not object labels.

    Use both sides of the weighted hit centre at three depths. Only reachable
    cells supplied by the existing path search can be selected. The caller's
    route constructor enforces the same transit budget as global candidates.
    """
    if not hits or not cells:
        return []
    indices = sorted(hits)
    weights = np.asarray([hits[k] for k in indices], float)
    center = np.average(origin+(np.asarray(indices)[:, :2]+.5)*resolution,
                        axis=0, weights=weights)
    forward = center-np.asarray(camera_xy)
    norm = float(np.linalg.norm(forward))
    if norm < resolution:
        return []
    forward /= norm
    lateral = np.array([-forward[1], forward[0]])
    ordered = sorted(c for c in cells if c not in excluded)
    if not ordered:
        return []
    xy = origin+(np.asarray(ordered)+.5)*resolution
    selected = []
    used = set()
    for depth in FLANK_DEPTHS_M:
        for offset in FLANK_OFFSETS_M:
            for side in (-1, 1):
                goal = center+depth*forward+side*offset*lateral
                distances = np.linalg.norm(xy-goal, axis=1)
                # Try a bounded number of nearest cells when the best one has
                # excessive turning cost or duplicates an already chosen route.
                for i in np.argsort(distances, kind="stable")[:8]:
                    if distances[i] > FLANK_SNAP_M:
                        break
                    cell = ordered[i]
                    if cell in used:
                        continue
                    if side*((xy[i]-center)@lateral) < .20:
                        continue
                    route = make_route(cell)
                    if route is not None:
                        selected.append(route)
                        used.add(cell)
                        break
    return selected[:MAX_FLANK_ROUTES]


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
        self._flank_context = None
        self.camera_xyz = np.asarray(camera["T_WC"], float)[:3,3]
        self.visibility_height = .815*float(camera["target_height_m"]) if "target_height_m" in camera else 1.2
        # Legacy unconfigured demos retain their single-height policy.
        self.visibility_heights = (np.asarray(BODY_HEIGHT_FRACTIONS)*float(camera["target_height_m"])
                                   if "target_height_m" in camera else np.array([self.visibility_height]))
        forward = np.asarray(camera["T_WC"], float)[:3,2]
        self.pitch = float(np.arctan2(forward[2], np.linalg.norm(forward[:2])))
        self.hfov = np.deg2rad(float(camera["horizontal_fov_deg"]))/2
        self.vfov = np.deg2rad(float(camera["vertical_fov_deg"]))/2
        self.camera_yaw = float(np.arctan2(forward[1],forward[0]))
        self.motion_history = deque(maxlen=120)
        self.missing_since_ns = None
        self.evidence_ns = None
        self.visibility_cache = np.full(len(self.xy),np.nan)
        self.distribution_diagnostics = {}
        self.grid_belief=GridSearchBelief(self.floor,self.cells,self.r)
        self.seed_mass=0.

    def reset_motion(self):
        self.motion_history.clear()
        self.missing_since_ns = self.evidence_ns = None
        self.grid_belief.reset()
        self.anchor_key=None

    def observe(self, belief):
        """Only accepted, identity-approved spatial posteriors contribute heading."""
        if self.motion_history and (belief.time_ns-self.motion_history[-1][0]>300_000_000):
            self.motion_history.clear()
        self.motion_history.append((belief.time_ns,belief.mean[2:].copy()))
        while self.motion_history and belief.time_ns-self.motion_history[0][0]>HEADING_WINDOW_S*1e9:
            self.motion_history.popleft()

    def evidence(self, stamp, missing):
        """Consecutive fresh frames without an identity-approved observation."""
        if not missing:
            self.missing_since_ns = self.evidence_ns = None
            self.grid_belief.reset()
            return
        if self.evidence_ns is None or stamp-self.evidence_ns>300_000_000:
            self.missing_since_ns=stamp
        self.evidence_ns=stamp

    def _heading_estimate(self, anchor):
        history=[(ns,v) for ns,v in self.motion_history if 0<=anchor.time_ns-ns<=HEADING_WINDOW_S*1e9]
        if len(history)<3 or history[-1][0]-history[0][0]<250_000_000:
            return np.zeros(2),0.
        velocities=np.asarray([v for _,v in history])
        v=velocities.mean(axis=0)
        speed=float(np.linalg.norm(v))
        coherence=speed/max(1e-9,float(np.linalg.norm(velocities,axis=1).mean()))
        if speed<MIN_HEADING_SPEED or coherence<.55:
            return np.zeros(2),0.
        return v,min(1.,speed/.45)*coherence

    def _detectability(self, reachable):
        """Conservative static visibility proxy, cached per assumed stationary camera.

        A clear ray alone is insufficient: require several body samples, including
        upper-body samples, comfortably inside the image and a usable apparent size.
        Unknown map cells and image edges are never evidence of target absence.
        """
        todo=np.flatnonzero(reachable & np.isnan(self.visibility_cache))
        todo=todo[:MAX_NEW_VISIBILITY_CELLS]
        for start in range(0,len(todo),256):
            idx=todo[start:start+256]
            xy=self.xy[idx]
            matrix=self._visibility(self.camera_xyz[:2],self.camera_yaw,xy,sample_matrix=True)
            value=matrix.mean(axis=1)
            if matrix.shape[1]>=5:
                # A usable partial torso is enough; do not require full-body visibility.
                clear=(matrix[:,1:].sum(axis=1)>=2)&(matrix[:,2:4].sum(axis=1)>=1)
                if "K" in self.camera and "image_size" in self.camera:
                    K=np.asarray(self.camera["K"],float)
                    w,h=self.camera["image_size"]
                    points=np.concatenate((np.repeat(xy[:,None,:],len(self.visibility_heights),axis=1),
                                           np.broadcast_to(self.visibility_heights[None,:,None],(len(xy),len(self.visibility_heights),1))),axis=2)
                    R=np.asarray(self.camera["T_WC"],float)[:3,:3]
                    local=(points-self.camera_xyz)@R
                    z=local[:,:,2]
                    uv=local@K.T/np.maximum(z[:,:,None],1e-9)
                    width_px=K[0,0]*float(self.camera.get("target_width_m",.45))/np.maximum(z,1e-9)
                    margin=(z>.2)&(uv[:,:,0]>w*.07)&(uv[:,:,0]<w*.93)&(uv[:,:,1]>h*.07)&(uv[:,:,1]<h*.93)&(width_px>=32)
                    reliable=matrix&margin
                    clear &= (reliable[:,1:].sum(axis=1)>=2)&(reliable[:,2:4].sum(axis=1)>=1)
                # Values below 1 are ambiguous and only receive a soft penalty.
                value=np.where(clear,1.,.7*value)
            else:
                value=.7*value
            self.visibility_cache[idx]=value
        return np.nan_to_num(self.visibility_cache,nan=0.)

    def distribution(self, anchor, filter_, stamp):
        """Recursive grid posterior; future queries never consume future misses."""
        self.distribution_diagnostics={}
        if not len(self.cells):
            return None
        key=anchor.time_ns
        if key!=self.anchor_key:
            delta=self.xy-anchor.mean[:2]
            distances=np.linalg.norm(delta,axis=1)
            i=int(np.argmin(distances))
            slack=max(.35,min(1.,float(anchor.ellipse()[0][0])))
            self.anchor_diagnostics=dict(anchor_xy=anchor.mean[:2].tolist(),
                anchor_velocity_xy=anchor.mean[2:].tolist(),nearest_cell=self.cells[i].tolist(),
                nearest_xy=self.xy[i].tolist(),snap_distance_m=float(distances[i]),
                snap_limit_m=slack,shared_clear_cells=len(self.cells))
            self.distances=None
            if distances[i]<=slack:
                d,_=paths_from(self.floor,tuple(self.cells[i]))
                self.distances=np.array([d.get(tuple(c),np.inf)*self.r for c in self.cells])
                self.anchor_diagnostics["connected_cells"]=len(d)
            else:
                self.anchor_diagnostics["reason"]="anchor too far from shared walkable space"
            self.anchor_key=key
        if self.distances is None:
            return None
        slack=max(.35,min(1.,float(anchor.ellipse()[0][0])))
        if self.grid_belief.key!=key:
            P=anchor.P[:2,:2]+np.eye(2)*1e-9
            delta=self.xy-anchor.mean[:2]
            density=np.exp(-.5*np.einsum("ni,ij,nj->n",delta,np.linalg.inv(P),delta))
            density*=self.distances<=slack
            total=float(density.sum())
            if total<=1e-12:return None
            self.seed_mass=min(1.,total*self.r**2/(2*np.pi*np.sqrt(np.linalg.det(P))))
            v,confidence=self._heading_estimate(anchor)
            self.grid_belief.seed(key,density/total,v,confidence)
        g=self.grid_belief
        current_ns=self.evidence_ns
        missing=0. if current_ns is None else (current_ns-self.missing_since_ns)/1e9
        negative=missing>=NEGATIVE_EVIDENCE_S
        if current_ns is None:
            # Standalone/legacy queries are pure forecasts from the seed.
            p=g.propagate(g.p,0,g.tick_at(stamp))
            hidden_support=1.
        else:
            if stamp<current_ns:
                raise ValueError("Search query predates current evidence")
            reachable=self.distances<=slack+TARGET_SPEED_M_S*max(0.,(current_ns-key)/1e9)
            vis=self._detectability(reachable) if negative else None
            primary,hidden_support=g.current(current_ns,vis)
            p=None if primary is None else g.forecast(primary,stamp)
        speed=float(np.linalg.norm(g.velocity))
        gap=max(0.,(stamp-key)/1e9)
        self.distribution_diagnostics=dict(
            heading_xy=(g.velocity/speed).tolist() if speed>0 else None,
            heading_strength=float(g.confidence*np.exp(-gap/5.)),
            mean_xy=(p@self.xy).tolist() if p is not None else None,
            missing_identity_s=missing,negative_evidence_active=negative,
            clearly_visible_prior_fraction=float(1.-hidden_support),
            negative_evidence_removed_fraction=g.last_removed,
            visibility_cache_cells=int(np.isfinite(self.visibility_cache).sum()),
            future_offset_s=max(0.,(stamp-current_ns)/1e9) if current_ns is not None else 0.,
            initial_prior_supported_mass=self.seed_mass,primary_posterior_mass=hidden_support,
            search_model="recursive_cardinal_grid",step_s=g.dt)
        if p is None:return None
        total=float(p.sum())
        if total<=1e-12:return None
        return p/total,self.seed_mass

    def region(self, anchor, filter_, stamp):
        result = self.distribution(anchor, filter_, stamp)
        if result is None:
            return None
        p, mass = result
        order = np.argsort(-p, kind="stable")
        order=order[p[order]>0]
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
                    policy="recursive_heading_visibility_conditioned",
                    **self.distribution_diagnostics)

    def _resolve_walking_start(self, requested):
        """Resolve small clearance-only error; camera pose is never changed."""
        requested=np.asarray(requested,float)
        idx=self.voxels.index([*requested,.2])
        if idx is None or self.clear[idx[:2]] or not len(self.xy):
            return requested,0.
        z0=int(np.floor((.12-self.voxels.origin[2])/self.r))
        z1=int(np.floor((.45-self.voxels.origin[2])/self.r))
        free=(self.voxels.state[:,:,z0:z1+1]==1).all(axis=2)
        if not free[idx[:2]]:
            return requested,0.
        distances=np.linalg.norm(self.xy-requested,axis=1)
        i=int(np.argmin(distances))
        gap=float(distances[i])
        if gap>START_RESOLVE_M:
            return requested,0.
        resolved=self.xy[i]
        points=requested+(resolved-requested)*np.linspace(0,1,max(2,int(np.ceil(gap/(self.r*.25)))+1))[:,None]
        indices=np.floor((points-self.origin)/self.r).astype(np.intp)
        if not free[tuple(indices.T)].all():
            return requested,0.
        return resolved,gap

    def _routes(self, robot_xy, yaw):
        key = (tuple(robot_xy),float(yaw))
        if key == self.pose_key:
            return self.routes
        self.pose_key, self.routes = key, []
        self._flank_context = None
        self.route_diagnostics = dict(camera_xy=list(robot_xy),yaw_rad=float(yaw),
            speed_m_s=SPEED_M_S,turn_rad_s=TURN_RAD_S,arrival_budget_s=ARRIVAL_BUDGET_S,
            shared_clear_cells=int(self.clear.sum()))
        self.routes=[(np.asarray([self.camera_xyz[:2]],float),0.,0.,float(yaw))]
        requested=np.asarray(robot_xy,float)
        robot_xy,gap=self._resolve_walking_start(requested)
        self.route_diagnostics.update(requested_walking_start_xy=requested.tolist(),
            resolved_walking_start_xy=robot_xy.tolist(), start_resolution_offset_m=gap,
            start_resolution_limit_m=START_RESOLVE_M,
            start_resolution_policy="nearby_clear_margin_only" if gap else "unchanged")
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
        def make_route(c):
            # The segment to the first adjacent cell stays inside the union of
            # the clear start cell and that adjacent cell; avoid a spurious
            # turn to the current cell centre.
            raw = [robot_xy]+[self.origin+(np.asarray(q)+.5)*self.r for q in _path(prev,start,c)[1:]]
            route = compress_route(raw)
            length, transit, heading = route_cost(route,yaw)
            # Offset is an operator pickup/reposition, not part of the clear route.
            transit += gap/SPEED_M_S
            if transit <= ARRIVAL_BUDGET_S:
                return route,length,transit,heading
            return None

        routes = {}
        for c in pool:
            candidate = make_route(c)
            if candidate is not None:
                routes[c] = candidate
        # Rotation originates at the physical camera, not the walking start.
        selected=distributed_cells(list(routes),start,self.r)
        if routes:
            near=min(routes,key=lambda c:(routes[c][1],c))
            if near not in selected and len(selected)<MAX_VIEWS:
                selected.append(near)
        self.routes.extend(routes[c] for c in selected)
        self._flank_context = (reachable, set(selected), make_route)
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

    def _visibility(self, position, yaw, targets, *, diagnostics=False, sample_matrix=False):
        """Expected visible body-height fraction, using existing angular FOV gates.

        Every height ray uses the same quarter-voxel samples including both
        endpoints. Unknown/out-of-map remain blocked. No detection probability
        is implied. Keep batch size bounded independently of target count.
        """
        camera=np.r_[position,self.camera_xyz[2]]
        delta=targets-camera[:2]
        horizontal=np.linalg.norm(delta,axis=1)
        heights=self.visibility_heights
        dz=heights[None,:]-camera[2]
        angles=np.arctan2(delta[:,1],delta[:,0])
        in_range=(horizontal[:,None]>1e-6)&(np.hypot(horizontal[:,None],dz)<=7.)
        in_horizontal=np.abs(wrap(angles-yaw))[:,None]<=self.hfov
        in_vertical=np.abs(np.arctan2(dz,horizontal[:,None])-self.pitch)<=self.vfov
        eligible=in_range&in_horizontal&in_vertical
        visible=np.zeros(eligible.shape,bool)
        counts=Counter(out_of_range=int((~in_range).sum()),
            outside_horizontal_fov=int((in_range&~in_horizontal).sum()),
            outside_vertical_fov=int((in_range&in_horizontal&~in_vertical).sum()))
        ii,jj=np.nonzero(eligible)
        shape=np.asarray(self.voxels.state.shape)
        for offset in range(0,len(ii),32):
            a,b=ii[offset:offset+32],jj[offset:offset+32]
            endpoints=np.column_stack([targets[a],heights[b]])
            diff=endpoints-camera
            n=np.maximum(1,np.ceil(np.linalg.norm(diff,axis=1)/(self.r*.25)).astype(int))
            if n.max()>20000:
                raise ValueError("Ray exceeds bounded traversal budget")
            steps=np.arange(n.max()+1)
            t=np.minimum(steps[None,:]/n[:,None],1.)
            points=camera+diff[:,None,:]*t[:,:,None]
            idx=np.floor((points-self.voxels.origin)/self.r).astype(np.intp)
            inside=((idx>=0)&(idx<shape)).all(axis=2)
            safe=np.clip(idx,0,shape-1)
            # The map stores uint8, but ray diagnostics also need the signed
            # outside-map sentinel (-1). Cast before NumPy promotes the operands.
            sampled_states = self.voxels.state[
                safe[:, :, 0], safe[:, :, 1], safe[:, :, 2]
            ].astype(np.int16)
            states = np.where(inside, sampled_states, -1)
            clear=(states==1).all(axis=1)
            visible[a,b]=clear
            if diagnostics:
                counts["visible"]+=int(clear.sum())
                first=np.argmax(states!=1,axis=1)
                failure=states[np.arange(len(a)),first][~clear]
                for value,key in [(-1,"ray_outside_map"),(0,"ray_unknown"),(2,"ray_occupied")]:
                    counts[key]+=int((failure==value).sum())
        result=visible if sample_matrix else visible.mean(axis=1)
        return (result,dict(counts)) if diagnostics else result

    @staticmethod
    def _recovery_proxy(matrix):
        fraction=matrix.mean(axis=1)
        if matrix.shape[1]<5:return fraction
        usable=(matrix[:,1:].sum(axis=1)>=2)&(matrix[:,2:4].sum(axis=1)>=1)
        return .5*fraction+.5*usable

    def plan(self, anchor, filter_, now_ns, robot_xy, yaw, max_arrival_s=ARRIVAL_BUDGET_S):
        routes = self._routes(robot_xy,yaw)
        # Match the current region at the actual evidence timestamp, even if
        # processing latency is greater than the current-frame tolerance.
        initial_stamp=self.evidence_ns if self.evidence_ns is not None else now_ns
        initial = self._sample(anchor,filter_,initial_stamp)
        search_diagnostics=dict(self.distribution_diagnostics)
        self.plan_diagnostics=dict(routes=dict(self.route_diagnostics),
            anchor=dict(self.anchor_diagnostics),search_conditioning=search_diagnostics,current_sample_xy=initial.tolist(),
            sample_count=SAMPLES, target_speed_bound_m_s=TARGET_SPEED_M_S,
            camera_xy=self.camera_xyz[:2].tolist(),walking_start_xy=list(robot_xy),
            visibility_height_m=self.visibility_height, visibility_heights_m=self.visibility_heights.tolist(),
            visibility_policy="body_detectability_proxy",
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
        # Add a separate local budget; never displace global or rotation routes.
        # Hit evidence is recomputed for each plan, not cached across losses.
        local_routes = []
        if hits and self._flank_context is not None:
            reachable, excluded, make_route = self._flank_context
            local_routes = flank_routes(hits,self.camera_xyz[:2],reachable,
                                        self.origin,self.r,excluded,make_route)
        self.plan_diagnostics["routes"].update(
            global_routes=len(routes), occluder_routes=len(local_routes),
            total_routes=len(routes)+len(local_routes))
        candidates = []
        sample_cache={}
        for route_index,(route,length,transit,heading) in enumerate(routes+local_routes):
            source = "occluder_flank" if route_index>=len(routes) else (
                "rotation" if length==0 else "global")
            position=route[-1]
            delta=initial.mean(axis=0)-position
            facing=float(np.arctan2(delta[1],delta[0]))
            # Three useful yaws; preserve the explicit in-place alternative.
            headings=[facing, float(wrap(facing-self.hfov*.65)), float(wrap(facing+self.hfov*.65))]
            if length==0:
                headings.append(float(yaw))
            for h in headings:
                arrival=transit+abs(wrap(h-heading))/TURN_RAD_S
                if arrival>min(ARRIVAL_BUDGET_S,max_arrival_s):
                    self.plan_diagnostics["rejected_arrival"]+=1
                    continue
                # Shared future samples for baseline and candidate; round UP to a
                # half-second for bounded computation and conservative timing.
                bucket=int(np.ceil(arrival*2))
                if bucket not in sample_cache:
                    targets=self._sample(anchor,filter_,now_ns+int(bucket*.5*1e9))
                    base,base_counts=self._visibility(self.camera_xyz[:2],yaw,targets,diagnostics=True,sample_matrix=True) if len(targets) else (np.zeros((0,len(self.visibility_heights)),bool),{})
                    sample_cache[bucket]=(targets,base)
                    self.plan_diagnostics["forecast_samples"][str(bucket)]=dict(offset_s=bucket*.5,
                        xy=targets.tolist(),baseline_ray_counts=base_counts)
                targets,base=sample_cache[bucket]
                if len(targets)==0:
                    self.plan_diagnostics["rejected_no_samples"]+=1
                    continue
                new,counts=self._visibility(position,h,targets,diagnostics=True,sample_matrix=True)
                visible=float(self._recovery_proxy(new).mean())
                baseline=float(self._recovery_proxy(base).mean())
                gain=visible-baseline
                score=gain-.025*arrival
                accepted=score>0 and gain>=1/SAMPLES
                candidate=dict(xy=position.tolist(),yaw_rad=h,path_xy=route.tolist(),
                    length_m=length,arrival_s=arrival,visible_fraction=visible,
                    recovery_proxy=visible,baseline_visible_fraction=baseline,
                    visibility_gain=gain,newly_visible_fraction=float((new&~base).mean()),
                    score=score, action="rotate" if length<1e-6 else "translate",
                    visibility_policy="body_detectability_proxy",
                    visibility_heights_m=self.visibility_heights.tolist(),
                    start_resolution_offset_m=self.route_diagnostics["start_resolution_offset_m"] if length>1e-6 else 0.,
                    resolved_walking_start_xy=route[0].tolist())
                self.plan_diagnostics["evaluated"].append(dict(candidate,
                    accepted=accepted, forecast_bucket=bucket, ray_counts=counts,
                    candidate_source=source,
                    reason="positive_gain" if accepted else "insufficient_gain_or_travel_cost"))
                if accepted:
                    candidates.append(candidate)
        candidates.sort(key=lambda c:(-c["score"],c["arrival_s"],c["length_m"]))
        self.plan_diagnostics["accepted_count"]=len(candidates)
        return candidates[:8], blocker, "Positive visibility gain" if candidates else self.route_diagnostics.get("reason","No viewpoint improves estimated visibility")
