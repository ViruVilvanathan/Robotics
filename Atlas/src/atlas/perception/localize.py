"""Localize a stationary physical camera from manually matched surveyed landmarks.

Fit and held-out points are independent physical landmarks. Reprojection is
not independent camera-pose ground truth; supplied covariance is experimental.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .capture import calibration
from .scene import SceneBundle
from .geometry import covariance


def localize(K,D,fit,holdout,max_error_px=4.):
    import cv2
    def points(rows,n):
        xyz=np.asarray([r["world_xyz_m"] for r in rows],float)
        uv=np.asarray([r["uv"] for r in rows],float)
        if len(rows)<n or xyz.shape!=(len(rows),3) or uv.shape!=(len(rows),2) or not np.isfinite(xyz).all() or not np.isfinite(uv).all():
            raise ValueError("Insufficient or invalid surveyed correspondences")
        return xyz,uv
    X,u=points(fit,6)
    H,h=points(holdout,3)
    if np.linalg.matrix_rank(X-X.mean(0))<3:
        raise ValueError("Use noncoplanar fit landmarks for this baseline")
    if np.min(np.linalg.norm(H[:,None]-X[None,:],axis=-1))<.03:
        raise ValueError("Held-out landmark duplicates fit landmark")
    if not np.isfinite(max_error_px) or max_error_px<=0:
        raise ValueError("Invalid reprojection gate")
    ok,r,t,inliers=cv2.solvePnPRansac(X,u,K,D,iterationsCount=500,
                                       reprojectionError=max_error_px,
                                       confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers)<6:
        raise ValueError("PnP failed or too few inliers")
    i=inliers.ravel()
    r,t=cv2.solvePnPRefineLM(X[i],u[i],K,D,r,t)
    R=cv2.Rodrigues(r)[0]
    if np.any((np.vstack((X[i],H))@R.T+t.reshape(3))[:,2]<=0):
        raise ValueError("Landmark behind camera")
    def errors(x,y):
        pred=cv2.projectPoints(x,r,t,K,D)[0].reshape(-1,2)
        return np.linalg.norm(pred-y,axis=1)
    fit_err=errors(X[i],u[i]); held_err=errors(H,h)
    if max(fit_err.max(),held_err.max())>max_error_px:
        raise ValueError("Held-out/inlier reprojection check failed")
    T=np.eye(4)
    T[:3,:3]=R.T
    T[:3,3]=(-R.T@t).ravel()
    return T,dict(inliers=len(i),fit_count=len(X),heldout_errors_px=held_err.tolist(),
                  fit_inlier_errors_px=fit_err.tolist(),max_error_px=max_error_px)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("scene","calibration","landmarks","source-id","output"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--translation-sigma-m",required=True,type=float)
    p.add_argument("--rotation-sigma-rad",required=True,type=float)
    p.add_argument("--pixel-sigma",required=True,type=float)
    args=p.parse_args()
    sigmas=[args.translation_sigma_m,args.rotation_sigma_rad,args.pixel_sigma]
    if not np.isfinite(sigmas).all() or min(sigmas)<=0:
        raise ValueError("Supply positive experimentally justified uncertainty")
    scene=SceneBundle.load(args.scene).require_metric()
    c,K,D=calibration(args.calibration)
    rows=json.loads(Path(args.landmarks).read_text())
    T,report=localize(K,D,rows["fit"],rows["holdout"])
    P=covariance(np.diag([sigmas[0]**2]*3+[sigmas[1]**2]*3),6)
    config=dict(map_id=scene.meta["map_id"],source_id=args.source_id,
                calibration_id=c["calibration_id"],image_size=[c["width"],c["height"]],
                K=K.tolist(),distortion=D.tolist(),T_WC=T.tolist(),
                pose_kind="surveyed_stationary_physical",pose_cov=P.tolist(),
                pixel_sigma=sigmas[2],localization=report,
                covariance_status="operator supplied, not calibrated by PnP")
    with Path(args.output).open("x") as f:
        json.dump(config,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
