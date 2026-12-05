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
        m=GroundMeasurement(loc.ref,uid,point[:2],R)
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
