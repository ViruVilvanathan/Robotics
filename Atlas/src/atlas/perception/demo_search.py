"""Bounded, map-conditioned search and advisory next-best-view for estimated demos.

This is a conditional heuristic, not a calibrated posterior or physical navigation.
The surveyed EvidenceSession and legacy planner are unchanged.
"""
from collections import Counter, deque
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
START_RESOLVE_M = .10  # small demo placement discrepancy; never bridge occupied/unknown
BODY_HEIGHT_FRACTIONS = (.20,.40,.60,.80,.95)
HEADING_WINDOW_S = 1.
MIN_HEADING_SPEED = .15
NEGATIVE_EVIDENCE_S = .75
MAX_NEW_VISIBILITY_CELLS = 4096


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

    def reset_motion(self):
        self.motion_history.clear()
        self.missing_since_ns = self.evidence_ns = None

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
            return
        if self.evidence_ns is None or stamp-self.evidence_ns>300_000_000:
            self.missing_since_ns=stamp
        self.evidence_ns=stamp

    def _heading_prior(self, anchor, filter_, gap):
        short=min(gap,SHORT_S)
        projected=filter_.predict(anchor,anchor.time_ns+int(short*1e9))
        base=anchor.P[:2,:2]
        P=projected.P[:2,:2]+np.eye(2)*SEARCH_DIFFUSION*max(0.,gap-SHORT_S)
        history=[v for ns,v in self.motion_history if 0<=anchor.time_ns-ns<=HEADING_WINDOW_S*1e9]
        # No reliable heading for initialization, stationary targets or inconsistent motion.
        if len(history)<3 or self.motion_history[-1][0]-self.motion_history[0][0]<250_000_000:
            return projected.mean[:2],P,None,0.
        velocities=np.asarray(history)
        v=velocities.mean(axis=0)
        speed=float(np.linalg.norm(v))
        coherence=speed/max(1e-9,float(np.linalg.norm(velocities,axis=1).mean()))
        if speed<MIN_HEADING_SPEED or coherence<.55:
            return projected.mean[:2],P,None,0.
        direction=v/speed
        confidence=min(1.,speed/.45)*coherence
        # Preserve measurement uncertainty, suppress only added transverse growth.
        # Confidence decays with time so a turn/reversal remains plausible.
        strength=confidence*np.exp(-max(0.,gap-SHORT_S)/3.)
        basis=np.column_stack((direction,[-direction[1],direction[0]]))
        eig,vec=np.linalg.eigh((P-base+(P-base).T)/2)
        increment=(vec*np.maximum(eig,0.))@vec.T
        shrink=basis@np.diag([1.,np.sqrt(1.-.75*strength)])@basis.T
        P=base+shrink@increment@shrink.T
        travel=short+.5*min(max(0.,gap-SHORT_S),SHORT_S)
        mean=anchor.mean[:2]+direction*min(speed,TARGET_SPEED_M_S)*travel
        return mean,P,direction,float(strength)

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
                # Clearly observable only with >=3 heights and >=2 upper-body samples.
                clear=(matrix.sum(axis=1)>=3)&(matrix[:,-3:].sum(axis=1)>=2)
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
                    clear &= (reliable.sum(axis=1)>=3)&(reliable[:,-3:].sum(axis=1)>=2)
                # Values below 1 are ambiguous and only receive a soft penalty.
                value=np.where(clear,1.,.7*value)
            else:
                value=.7*value
            self.visibility_cache[idx]=value
        return np.nan_to_num(self.visibility_cache,nan=0.)

    def distribution(self, anchor, filter_, stamp):
        """Conditional mass on known reachable floor, with explicit excluded mass.

        Directional growth uses recent observed velocity. Sustained absence
        discounts readily detectable cells. Neither model is calibrated.
        """
        self.distribution_diagnostics={}
        if len(self.cells) == 0:
            return None
        gap = max(0., (stamp-anchor.time_ns)/1e9)
        mean,P,direction,strength=self._heading_prior(anchor,filter_,gap)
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
        if direction is not None:
            # Soft forward preference, never delete reverse hypotheses.
            along=(self.xy-anchor.mean[:2])@direction
            forward=.5+.5*np.tanh(along/max(.15,float(np.sqrt(direction@anchor.P[:2,:2]@direction))))
            density*=1.-.70*strength*(1.-forward)
        total = density.sum()
        if total <= 1e-12:
            return None
        mass = min(1., float(total*self.r**2/(2*np.pi*np.sqrt(np.linalg.det(P+np.eye(2)*1e-9)))))
        missing=0. if self.evidence_ns is None else (self.evidence_ns-self.missing_since_ns)/1e9
        excluded=0.
        removed=0.
        negative=missing>=NEGATIVE_EVIDENCE_S
        future=max(0.,(stamp-self.evidence_ns)/1e9) if self.evidence_ns is not None else 0.
        if negative:
            vis=self._detectability(reachable)
            # Do not pretend we have future negative observations. The
            # current visibility penalty fades over the arrival horizon.
            # Only current, clearly observable cells are conditionally excluded.
            memory=float(np.exp(-future/1.5))
            weight=1.-memory*vis*.85
            if future<=.05:
                weight[vis>=1.]=0.
                excluded=float(density[vis>=1.].sum()/total)
            density*=weight
            removed=1.-float(density.sum()/total)
        self.distribution_diagnostics=dict(heading_xy=direction.tolist() if direction is not None else None,
            heading_strength=strength,mean_xy=mean.tolist(),covariance_xy=P.tolist(),
            missing_identity_s=missing,negative_evidence_active=negative,
            clearly_visible_prior_fraction=excluded,negative_evidence_removed_fraction=removed,
            visibility_cache_cells=int(np.isfinite(self.visibility_cache).sum()),
            future_offset_s=future)
        remaining=density.sum()
        if remaining<=max(1e-12,1e-6*total):
            return None
        return density/remaining, mass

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
                    policy="heading_visibility_conditioned",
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
        routes = {}
        for c in pool:
            # The segment to the first adjacent cell stays inside the union of
            # the clear start cell and that adjacent cell; avoid a spurious
            # turn to the current cell centre.
            raw = [robot_xy]+[self.origin+(np.asarray(q)+.5)*self.r for q in _path(prev,start,c)[1:]]
            route = compress_route(raw)
            length, transit, heading = route_cost(route,yaw)
            # Offset is an operator pickup/reposition, not part of the clear route.
            transit += gap/SPEED_M_S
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
            states=np.where(inside,self.voxels.state[safe[:,:,0],safe[:,:,1],safe[:,:,2]],-1)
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

    def plan(self, anchor, filter_, now_ns, robot_xy, yaw):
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
            visibility_policy="equal_weight_body_height_samples",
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
                    base,base_counts=self._visibility(self.camera_xyz[:2],yaw,targets,diagnostics=True,sample_matrix=True) if len(targets) else (np.zeros((0,len(self.visibility_heights)),bool),{})
                    sample_cache[bucket]=(targets,base)
                    self.plan_diagnostics["forecast_samples"][str(bucket)]=dict(offset_s=bucket*.5,
                        xy=targets.tolist(),baseline_ray_counts=base_counts)
                targets,base=sample_cache[bucket]
                if len(targets)==0:
                    self.plan_diagnostics["rejected_no_samples"]+=1
                    continue
                new,counts=self._visibility(position,h,targets,diagnostics=True,sample_matrix=True)
                visible=float(new.mean())
                baseline=float(base.mean())
                gain=visible-baseline
                score=gain-.025*arrival
                accepted=score>0 and gain>=1/SAMPLES
                candidate=dict(xy=position.tolist(),yaw_rad=h,path_xy=route.tolist(),
                    length_m=length,arrival_s=arrival,visible_fraction=visible,
                    recovery_proxy=visible,baseline_visible_fraction=baseline,
                    visibility_gain=gain,newly_visible_fraction=float((new&~base).mean()),
                    score=score, action="rotate" if length<1e-6 else "translate",
                    visibility_policy="equal_weight_body_height_samples",
                    visibility_heights_m=self.visibility_heights.tolist(),
                    start_resolution_offset_m=self.route_diagnostics["start_resolution_offset_m"] if length>1e-6 else 0.,
                    resolved_walking_start_xy=route[0].tolist())
                self.plan_diagnostics["evaluated"].append(dict(candidate,
                    accepted=accepted, forecast_bucket=bucket, ray_counts=counts,
                    reason="positive_gain" if accepted else "insufficient_gain_or_travel_cost"))
                if accepted:
                    candidates.append(candidate)
        candidates.sort(key=lambda c:(-c["score"],c["arrival_s"],c["length_m"]))
        self.plan_diagnostics["accepted_count"]=len(candidates)
        return candidates[:8], blocker, "Positive visibility gain" if candidates else self.route_diagnostics.get("reason","No viewpoint improves estimated visibility")
