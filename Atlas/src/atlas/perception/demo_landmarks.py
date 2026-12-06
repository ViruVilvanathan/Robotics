"""Identity-associated height landmarks, with a conservative full-box fallback."""
import numpy as np
import cv2
from .geometry import Footpoint, ground_measurement, HeightLandmark, height_measurement, GroundMeasurement, backproject_z


def _full_box_measurement(loc, obs, camera, uid, now_ns, max_age_s, voxels):
    """Project visible feet, then check the expected head pixel using known height.

    Both endpoints must belong to a complete upright person. A box is not a
    skeleton: internal occlusion can still fool this heuristic. Do not treat
    a cropped/partial box as a new measurement or fuse correlated endpoints.
    """
    height = float(camera["target_height_m"])
    if not 1.2 <= height <= 2.3:
        raise ValueError("Invalid configured target height")
    item = dict(kind="bbox_height_checked_ground", height_m=height,
                model="upright_full_box", height_validated=False)
    diag = [item]
    try:
        if (obs.get("identity_accepted") is not True or
                obs.get("feet_proxy_enabled") is not True or
                obs.get("footpoint_kind") != "bbox_bottom_proxy"):
            raise ValueError("Full-body feet proxy unavailable")
        box = np.asarray(obs.get("bbox_xyxy"), float)
        w, h = camera["image_size"]
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("Invalid person box")
        x1, y1, x2, y2 = box
        if not (3 < x1 < x2 < w-3 and 3 < y1 < y2 < h-3 and y2-y1 >= 24):
            raise ValueError("Clipped or too small person box")
        if (x2-x1) > .9*(y2-y1):
            raise ValueError("Box inconsistent with upright person")
        raw = np.array([(x1+x2)/2, y2])
        K = loc.K
        D = np.asarray(camera["distortion"], float)
        uv = cv2.undistortPoints(raw.reshape(1,1,2), K, D, P=K).reshape(2)
        sigma = float(camera["pixel_sigma"])
        m = ground_measurement(
            loc, Footpoint(loc.ref, uid, uv, np.eye(2)*sigma**2, True, True),
            now_ns=now_ns, max_age_s=max_age_s, floor_sigma_m=.10,
            model_sigma_m=.35)
        if voxels.index([*m.xy, .20]) is None:
            raise ValueError("Projected footpoint outside estimated map")
        sigma_major = float(np.sqrt(np.linalg.eigvalsh(m.R)[-1]))
        if sigma_major > 2.0:
            raise ValueError("Ground projection too ill-conditioned")
        # Reproject the top of the assumed vertical segment at the ground
        # estimate. This works for a pitched camera, unlike f*H/pixel_height.
        T = loc.T_WC
        head_cam = T[:3,:3].T @ (np.array([*m.xy, height])-T[:3,3])
        if head_cam[2] <= 0:
            raise ValueError("Expected head behind camera")
        projected, _ = cv2.projectPoints(head_cam.reshape(1,3), np.zeros(3),
                                         np.zeros(3), K, D)
        expected = projected.reshape(2)
        observed = np.array([raw[0], y1])
        error = float(np.linalg.norm(expected-observed))
        # Provisional relative pixel tolerance for detector box, assumed pose
        # and standing-height variation. Must be tuned on independent trials.
        tolerance = max(2*sigma, .25*(y2-y1))
        item.update(raw_uv=raw.tolist(), expected_head_uv=expected.tolist(),
                    observed_head_uv=observed.tolist(), head_residual_px=error,
                    head_tolerance_px=float(tolerance), xy=m.xy.tolist(),
                    covariance=m.R.tolist(), sigma_major_m=sigma_major)
        if not np.isfinite(expected).all() or error > tolerance:
            raise ValueError("Box inconsistent with standing height")
        # One measurement only: head is a consistency check, not independent
        # evidence. Partial observations leave the filter in prediction mode.
        return m, dict(item, uv=raw.tolist(), method=item["kind"],
                       height_consistent=True), diag
    except ValueError as exc:
        item["rejected"] = str(exc)
        return None, None, diag


# Standing anthropometric approximations; uncertainty includes posture.
LANDMARKS={"ankle_midpoint":(.04,.08), "nose":(.925,.12), "shoulder_midpoint":(.815,.13)}


def _keypoint_measurement(loc, obs, camera, uid, now_ns, max_age_s, voxels):
    height=float(camera["target_height_m"])
    if not 1.2<=height<=2.3:
        raise ValueError("Invalid configured target height")
    K=loc.K
    D=np.asarray(camera["distortion"],float)
    diag=[]
    options=[]
    width,image_h=camera["image_size"]
    for lm in obs.get("height_landmarks",[]):
        name=lm.get("kind")
        if name not in LANDMARKS:
            continue
        conf=float(lm["confidence"])
        raw=np.asarray(lm["uv"],float)
        if raw.shape!=(2,) or not np.isfinite(raw).all() or not np.isfinite(conf) or conf<.60 or not (3<raw[0]<width-3 and 3<raw[1]<image_h-3):
            diag.append(dict(kind=name,rejected="low confidence or clipped landmark"))
            continue
        ratio,sigma=LANDMARKS[name]
        options.append((name,raw,height*ratio,sigma,conf))
    # No inferred head-top from box edges.
    valid=[]
    for name,raw,z,sigma,conf in options:
        item=dict(kind=name,raw_uv=raw.tolist(),height_m=z,height_sigma_m=sigma,confidence=conf)
        diag.append(item)
        try:
            uv=cv2.undistortPoints(raw.reshape(1,1,2),K,D,P=K).reshape(2)
            ray=loc.T_WC[:3,:3]@np.linalg.solve(K,[*uv,1.])
            item["ray_world_unit"]=(ray/np.linalg.norm(ray)).tolist()
            cov=np.eye(2)*(float(camera["pixel_sigma"])/max(conf,.6))**2
            if name=="bbox_bottom_proxy":
                m=ground_measurement(loc,Footpoint(loc.ref,uid,uv,cov,True,True),now_ns=now_ns,
                    max_age_s=max_age_s,floor_sigma_m=.10,model_sigma_m=.35)
            else:
                m=height_measurement(loc,HeightLandmark(loc.ref,uid,uv,cov,True),
                    height_m=z,height_sigma_m=sigma,now_ns=now_ns,max_age_s=max_age_s)
            item.update(xy=m.xy.tolist(),covariance=m.R.tolist(),sigma_major_m=float(np.sqrt(np.linalg.eigvalsh(m.R)[-1])))
            if voxels.index([*m.xy,.20]) is None:
                raise ValueError("Projected landmark outside estimated map")
            if item["sigma_major_m"]>2.0:
                raise ValueError("Landmark projection too ill-conditioned")
            valid.append((m,item))
        except ValueError as exc:
            item["rejected"]=str(exc)
    if not valid:
        return None,None,diag
    # Select one best-conditioned independent measurement, not a fusion of correlated pose errors.
    m,item=min(valid,key=lambda v:v[1]["sigma_major_m"])
    return m,dict(item,uv=item["raw_uv"],method=item["kind"]),diag


def _ray_states(voxels, camera_xyz, endpoints):
    """Return 1 clear, 2 blocked by known occupancy, 0 indeterminate."""
    states = np.zeros(len(endpoints), dtype=np.uint8)
    shape = np.asarray(voxels.state.shape)
    for start in range(0, len(endpoints), 24):
        delta = endpoints[start:start+24] - camera_xyz
        n = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1) /
                                  (voxels.resolution * .25)).astype(int))
        if n.max() > 20000:
            continue
        t = np.minimum(np.arange(n.max()+1)[None, :] / n[:, None], 1.)
        xyz = camera_xyz + delta[:, None, :] * t[:, :, None]
        idx = np.floor((xyz - voxels.origin) / voxels.resolution).astype(np.intp)
        inside = ((idx >= 0) & (idx < shape)).all(axis=2)
        safe = np.clip(idx, 0, shape-1)
        values = np.where(inside, voxels.state[tuple(safe.transpose(2,0,1))], 0)
        states[start:start+len(delta)] = np.where((values == 2).any(axis=1), 2,
                                                  np.where((values == 1).all(axis=1), 1, 0))
    return states


def refine_width(loc, camera, box, xy, R, voxels):
    """Compare bounded candidate ground positions using projected visible extent.

    Returns (xy, covariance, diagnostics). Width is the spatial prior, not a
    second independent observation. No correction is made on ambiguous map
    evidence; the filter is never given a smaller covariance by this function.
    An upright target and approximate static map are assumptions, not truth.
    """
    xy, R, box = np.asarray(xy,float), np.asarray(R,float), np.asarray(box,float)
    height = float(camera["target_height_m"])
    w, h = camera["image_size"]
    diag = dict(policy="visible_body_extent_v1", refined=False)
    if not np.isfinite(height) or height <= 0:
        return xy, R, dict(diag, reason="invalid_target_height")
    # Prior-centered metric lattice, not room-specific offsets or pixel depths.
    values, axes = np.linalg.eigh(R)
    L = axes @ np.diag(np.sqrt(np.maximum(values, 1e-9)))
    offsets = np.array([(a,b) for a in (-3,-1.5,0,1.5,3)
                        for b in (-3,-1.5,0,1.5,3) if (a,b)!=(0,0)])
    candidates = np.vstack((xy, xy+offsets@L.T))
    # Image endpoint height hypotheses improve sampling under camera pitch/roll.
    T = loc.T_WC
    center = T[:3,3]
    D = np.asarray(camera["distortion"],float)
    for v,z in ((box[1],height),(box[3],0.)):
        if 3 < v < h-3:
            uv = cv2.undistortPoints(np.array([[(box[0]+box[2])/2,v]],float).reshape(1,1,2),
                                      loc.K,D,P=loc.K).reshape(2)
            ray = T[:3,:3] @ np.linalg.solve(loc.K,[*uv,1.])
            if abs(ray[2]) > 1e-6:
                depth = (z-center[2])/ray[2]
                if .2 <= depth <= 7.:
                    candidates = np.vstack((candidates,(center+depth*ray)[:2]))
    delta = candidates-xy
    # Heavy-tailed prior: apparent width is a weak, potentially biased cue.
    prior = 2.*np.log1p(np.einsum('ni,ij,nj->n',delta,np.linalg.inv(R),delta)/4.)
    # Upright centerline samples, excluding floor contact. This is deliberately
    # a coarse silhouette proxy, not a body pose or segmentation model.
    heights = height*np.linspace(.06,1.,13)
    points = np.concatenate((np.repeat(candidates[:,None,:],len(heights),axis=1),
                             np.broadcast_to(heights[None,:,None],(len(candidates),len(heights),1))),axis=2)
    local = (points-center)@T[:3,:3]
    uv,_ = cv2.projectPoints(local.reshape(-1,3),np.zeros(3),np.zeros(3),loc.K,D)
    uv = uv.reshape(len(candidates),len(heights),2)
    eligible = (local[:,:,2]>.2)&(local[:,:,2]<=7.) & np.isfinite(uv).all(axis=2)
    # Evaluate rays only within the horizontal image; vertical clipping is
    # accounted for by clipping the projected visible envelope to the image.
    eligible &= (uv[:,:,0]>=0)&(uv[:,:,0]<w)
    ray_state = np.zeros(eligible.shape,np.uint8)
    ray_state[eligible] = _ray_states(voxels,center,points[eligible])
    costs = np.full(len(candidates),np.nan)
    visible_count = np.zeros(len(candidates),int)
    for i, p in enumerate(candidates):
        idx = voxels.index([*p,.20])
        if idx is None or not eligible[i].any():
            continue
        # Unknown rays are not treated as blocked, and do not supply a score.
        if (ray_state[i,eligible[i]]==0).any():
            continue
        if voxels.state[idx]==2:
            costs[i] = 12.
            continue
        visible = eligible[i] & (ray_state[i]==1)
        visible_count[i] = int(visible.sum())
        if not visible.any():
            costs[i] = 12.
            continue
        predicted = uv[i,visible,1]
        lo, hi = float(predicted.min()), float(predicted.max())
        if hi<0 or lo>h:
            costs[i] = 12.
            continue
        lo,hi = max(0.,lo),min(float(h),hi)
        # Scale-aware slack accounts for stature, detector edges, pose, and
        # discretized visibility. Use a robust bounded cost, not a hard gate.
        sigma = max(2*float(camera["pixel_sigma"]),.10*(box[3]-box[1]),1.)
        # Pose and anthropometry are systematic; keep the evidence soft. A
        # tolerance proportional to the *predicted* body size would reward
        # spuriously near candidates with enormous projected bodies.
        pose = np.asarray(camera.get("pose_cov", np.zeros((6,6))),float)
        depth = float(np.median(local[i,visible,2]))
        sigma = max(sigma, .5*float(loc.K[1,1])*np.hypot(
            np.sqrt(max(0.,pose[2,2]))/depth,
            np.sqrt(max(0.,pose[3,3],pose[4,4]))))
        u = float(np.mean(uv[i,visible,0]))
        sigma_u = max(sigma,.25*(box[2]-box[0]))
        residual = np.array([(lo-box[1])/sigma,(hi-box[3])/sigma,
                             (u-(box[0]+box[2])/2)/sigma_u])
        costs[i] = min(12.,float(np.sum(np.log1p(residual**2))))
    known = np.isfinite(costs)
    diag.update(candidates=len(candidates),known_candidates=int(known.sum()),
                fully_blocked_or_inconsistent_candidates=int((known & (visible_count==0)).sum()))
    if not known[0]:
        return xy,R,dict(diag,reason="baseline_visibility_indeterminate")
    scores = np.where(known, prior+costs,np.inf)
    best = int(np.argmin(scores))
    diag.update(baseline_cost=float(costs[0]),best_cost=float(scores[best]),
                best_visible_samples=int(visible_count[best]),
                best_xy=candidates[best].tolist())
    # A correction must materially outperform the prior, and must have actual
    # visible body support. Approximate maps never force a depth assignment.
    refined = bool(best!=0 and scores[0]-scores[best]>=.75 and visible_count[best]>=2)
    chosen = candidates[best] if refined else xy
    if not refined and costs[0]<1.:
        return xy,R,dict(diag,reason="baseline_geometry_consistent")
    # Preserve the input error floor and uncertainty about competing hypotheses.
    # Weight unknown candidates by a neutral geometry cost rather than zero mass.
    weights = np.exp(-prior-np.where(known,costs,costs[0]))
    weights /= weights.sum()
    d = candidates-chosen
    spread = np.einsum('n,ni,nj->ij',weights,d,d)
    cov = R+spread
    return chosen,(cov+cov.T)/2,dict(diag,refined=refined,reason="geometry_supported" if refined else "no_decisive_geometry",
        shift_m=float(np.linalg.norm(chosen-xy)))


def spatial_covariance_floor(P, R):
    """Preserve systematic XY uncertainty across correlated video frames.

    Add only the positive eigenspace of the deficit; the PSD increment cannot
    invalidate the full position/velocity covariance or erase cross terms.
    """
    P = np.array(P, float, copy=True)
    deficit = np.asarray(R,float)-P[:2,:2]
    eigen, axes = np.linalg.eigh((deficit+deficit.T)/2)
    P[:2,:2] += (axes*np.maximum(eigen,0.))@axes.T
    return (P+P.T)/2


def _width_measurement(loc, obs, camera, uid, now_ns, max_age_s, voxels):
    """Cheap apparent-width range proxy; vertical clipping is allowed.

    This is an uncertain estimate, not metric validation. Apparent width
    changes with body orientation, arms, clothing and occlusion.
    """
    item=dict(kind="bbox_width_proxy", model="assumed_apparent_body_width",
              height_validated=False)
    diag=[item]
    try:
        if not loc.valid or not 0 <= (now_ns-loc.ref.capture_ns)/1e9 <= max_age_s:
            raise ValueError("Stale or invalid camera evidence")
        box=np.asarray(obs.get("bbox_xyxy"),float)
        w,h=camera["image_size"]
        if box.shape!=(4,) or not np.isfinite(box).all():
            raise ValueError("Invalid person box")
        x1,y1,x2,y2=box
        # Width cannot be inferred from a horizontally truncated box.
        if not (3<x1<x2<w-3 and 0<=y1<y2<=h and x2-x1>=24 and y2-y1>=24):
            raise ValueError("Horizontal clipping or insufficient box size")
        physical=float(camera.get("target_width_m",.45))
        if not .25<=physical<=.8:
            raise ValueError("Invalid apparent body width")
        raw=np.array([(x1+x2)/2,(y1+y2)/2])
        points=np.array([[x1,raw[1]],raw,[x2,raw[1]]],float)
        left,uv,right=cv2.undistortPoints(points.reshape(-1,1,2),loc.K,
                           np.asarray(camera["distortion"],float),P=loc.K).reshape(-1,2)
        pixels=float(right[0]-left[0])
        if pixels<24:
            raise ValueError("Insufficient undistorted width")
        depth=float(loc.K[0,0]*physical/pixels)
        if not .20<=depth<=7.:
            raise ValueError("Width range outside demo limits")
        point=backproject_z(loc,uv,depth)
        item.update(raw_uv=raw.tolist(),undistorted_uv=uv.tolist(),width_px=pixels,
                    assumed_width_m=physical,optical_depth_m=depth,
                    vertical_clipped=bool(y1<=3 or y2>=h-3),xy=point[:2].tolist())
        if voxels.index([*point[:2],.20]) is None:
            raise ValueError("Width projection outside estimated map")
        # Propagate pixel, scale and assumed-pose uncertainty. Apparent-width
        # variability is deliberately large; this is a low-cost proxy.
        Kinv=np.linalg.inv(loc.K)
        rot=loc.T_WC[:3,:3]
        ray=rot@Kinv@np.r_[uv,1.]
        pixel_sigma=float(camera["pixel_sigma"])
        j_pixel=(depth*rot@Kinv[:,:2])[:2]
        depth_sigma=depth*np.hypot(.12/physical, np.sqrt(2)*pixel_sigma/pixels)
        delta=point-loc.T_WC[:3,3]
        skew=np.array([[0,-delta[2],delta[1]],[delta[2],0,-delta[0]],[-delta[1],delta[0],0]])
        j_pose=np.column_stack((np.eye(3),-skew))[:2]
        pixel_cov=np.diag([pixel_sigma**2,max(pixel_sigma,.20*(y2-y1))**2])
        R=j_pixel@pixel_cov@j_pixel.T+depth_sigma**2*np.outer(ray[:2],ray[:2])+j_pose@loc.pose_cov@j_pose.T+np.eye(2)*.35**2
        R=(R+R.T)/2
        major=float(np.sqrt(np.linalg.eigvalsh(R)[-1]))
        item.update(covariance=R.tolist(),sigma_major_m=major)
        if major>2.:
            raise ValueError("Width projection too uncertain")
        xy=point[:2]
        if "target_height_m" in camera:
            xy,R,geometry=refine_width(loc,camera,box,xy,R,voxels)
            item.update(width_prior_xy=point[:2].tolist(),geometry_refinement=geometry,
                        xy=xy.tolist(),covariance=R.tolist(),
                        sigma_major_m=float(np.sqrt(np.linalg.eigvalsh(R)[-1])))
        m=GroundMeasurement(loc.ref,uid,xy,R)
        return m,dict(item,uv=raw.tolist(),method=item["kind"]),diag
    except ValueError as exc:
        item["rejected"]=str(exc)
        return None,None,diag


def choose_measurement(loc, obs, camera, uid, now_ns, max_age_s, voxels):
    if obs.get("identity_accepted") is not True:
        return None,None,[dict(rejected="Identity not approved")]
    m,measurement,diag=_keypoint_measurement(loc,obs,camera,uid,now_ns,max_age_s,voxels)
    if m is not None:
        return m,measurement,diag
    m,measurement,box_diag=_full_box_measurement(loc,obs,camera,uid,now_ns,max_age_s,voxels)
    if m is not None or "target_width_m" not in camera:
        return m,measurement,diag+box_diag
    m,measurement,width_diag=_width_measurement(loc,obs,camera,uid,now_ns,max_age_s,voxels)
    return m,measurement,diag+box_diag+width_diag
