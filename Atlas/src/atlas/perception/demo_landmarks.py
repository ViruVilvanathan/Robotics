"""Height-assisted estimates for upright, identity-associated people."""
import numpy as np
import cv2
from .geometry import HeightLandmark, Footpoint, height_measurement, ground_measurement

# Standing anthropometric approximations; uncertainty includes posture.
LANDMARKS={"ankle_midpoint":(.04,.08), "nose":(.925,.12), "shoulder_midpoint":(.815,.13)}


def choose_measurement(loc, obs, camera, uid, now_ns, max_age_s, voxels):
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
    # No inferred head-top from box edges. A complete box is a fallback only.
    if obs.get("feet_proxy_enabled") is True and obs.get("footpoint_kind")=="bbox_bottom_proxy":
        options.append(("bbox_bottom_proxy",np.asarray(obs["uv"],float),0.,.10,1.))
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
