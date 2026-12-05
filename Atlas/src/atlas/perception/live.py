"""Read-only local identity observation client and experimental top-down viewer.

Requires same-host monotonic clock, calibrated raw webcam pixels and a surveyed
metric scene. No control request is sent to the perception service or robot.
The feet-visible switch is an operator assumption, NOT automated pose detection.
"""
import argparse
from dataclasses import asdict
import json
import time
from pathlib import Path
from urllib.parse import urlencode, quote
from urllib.request import urlopen
import numpy as np
from .capture import calibration
from .scene import SceneBundle
from .grid import VoxelMap, from_scene
from .geometry import FrameRef, Footpoint, ground_measurement
from .localize import Relocalizer
from .belief import ConstantVelocity
from .planner import plan


def accepted_box(state, *, now_ns, max_age_s):
    """Reproduce the published binding gate, not appearance match alone.

    The remote service does not yet publish its accepted observation explicitly.
    Its exact-frame identity and tracker records are checked together here.
    """
    p=state.get("pipeline",{})
    e=p.get("identity") or {}
    if (p.get("source")!="webcam" or p.get("status")!="running" or
        p.get("frame_stale",True) or p.get("detector_status")!="OK" or
        e.get("status")!="MATCH" or not e.get("target_uid") or
        e.get("target_uid")!=state.get("target_id") or
        e.get("candidate_track_id") is None or
        e.get("candidate_track_id")!=e.get("bound_track_id") or
        e.get("error_code") or e.get("unknown_reason") or
        e.get("source_id")!="webcam:"+str(p.get("run_id")) or
        e.get("frame_id")!=p.get("frame_id") or
        e.get("t_capture_ns")!=p.get("t_capture_ns")):
        return None
    stamp=p.get("t_capture_ns")
    if type(stamp) is not int or not 0<=(now_ns-stamp)/1e9<=max_age_s:
        return None
    matches=[t for t in p.get("tracks",[]) if t.get("track_id")==e["bound_track_id"]
        and t.get("frame_id")==p["frame_id"] and t.get("t_capture_ns")==stamp
        and t.get("observed") is True]
    if len(matches)!=1: return None
    box=np.asarray(matches[0].get("bbox_xyxy"),float)
    if box.shape!=(4,) or not np.isfinite(box).all(): return None
    w,h=p["image_size"]
    x1,y1,x2,y2=box
    if not (3<x1<x2<w-3 and 3<y1<y2<h-3): return None
    return box


def fetch(base,path,max_bytes):
    with urlopen(base+path,timeout=2) as r:
        data=r.read(max_bytes+1)
    if len(data)>max_bytes: raise ValueError("Response exceeds byte budget")
    return data


def run(args):
    import cv2
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    c,K,D=calibration(args.calibration)
    scene=SceneBundle.load(args.scene).require_metric()
    voxels=VoxelMap.load(args.voxels)
    if voxels.map_id!=scene.meta["map_id"]: raise ValueError("Map mismatch")
    localizer=Relocalizer(scene); kf=ConstantVelocity()
    belief=None; previous=None; camera=None; seen=[]; key=None
    feet=False
    fig, (ax, image)=plt.subplots(1,2,figsize=(11,5))
    def toggle(event):
        nonlocal feet
        if event.key=="f": feet=not feet
    fig.canvas.mpl_connect("key_press_event",toggle)
    plt.ion();plt.show()
    clear=voxels.ground_clearance(args.robot_height,args.robot_radius)
    extent=[voxels.origin[0],voxels.origin[0]+voxels.resolution*clear.shape[0],
            voxels.origin[1],voxels.origin[1]+voxels.resolution*clear.shape[1]]
    z0=max(0,int(np.floor((.12-voxels.origin[2])/voxels.resolution)))
    z1=min(voxels.state.shape[2]-1,int(np.floor((args.robot_height-voxels.origin[2])/voxels.resolution)))
    occ=(voxels.state[:,:,z0:z1+1]==2).any(axis=2)
    display=np.where(occ,0.,np.where(clear,1.,.5))
    base="http://127.0.0.1:"+str(args.port)
    with Path(args.log).open("x") as log:
        while plt.fignum_exists(fig.number):
            now=time.perf_counter_ns(); reason="no fresh frame"; candidates=[]
            try:
                state=json.loads(fetch(base,"/api/v1/state",4_000_000))
                p=state.get("pipeline",{}); token=p.get("frame_token")
                current=(p.get("run_id"),state.get("target_id"))
                if current!=key:
                    belief=None;seen=[];previous=None;camera=None;feet=False;key=current
                if p.get("status")!="running" or not p.get("stationary"):
                    camera=None;reason="paused: stationary camera required"
                elif token and token!=previous and p.get("source")=="webcam":
                    previous=token; camera=None
                    stamp=p["t_capture_ns"]
                    if c["camera_key"]!="webcam:"+str(p.get("camera")):
                        raise ValueError("Camera identity mismatch")
                    jpeg=fetch(base,"/api/v1/pipeline/frames/"+quote(token)+".jpg?"+
                               urlencode({"run_id":p["run_id"]}),12_000_000)
                    raw=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
                    if raw is None or raw.shape[:2]!=(c["height"],c["width"]):
                        raise ValueError("Camera resolution mismatch")
                    rgb=cv2.cvtColor(cv2.undistort(raw,K,D),cv2.COLOR_BGR2RGB)
                    image.clear();image.imshow(rgb);image.axis("off")
                    ref=FrameRef(p["run_id"],"webcam:"+p["run_id"],p["frame_id"],
                                 stamp,scene.meta["map_id"],c["calibration_id"])
                    camera,quality=localizer.localize(rgb,K,ref)
                    now=time.perf_counter_ns()
                    box=accepted_box(state,now_ns=now,max_age_s=args.max_age)
                    if box is not None and feet:
                        x1,y1,x2,y2=box
                        uv=cv2.undistortPoints(np.array([[[(x1+x2)/2,y2]]]),K,D,P=K).reshape(2)
                        obs=Footpoint(ref,key[1],uv,np.diag([9.,36.]),True,True)
                        m=ground_measurement(camera,obs,now_ns=now,max_age_s=args.max_age)
                        if belief is None or (m.ref.capture_ns-belief.last_observation_ns)/1e9>args.horizon:
                            belief=kf.initialize(m); reason="observed: initialized"
                            seen.append(m.xy.tolist())
                        else:
                            result=kf.update(belief,m);belief=result.belief
                            reason="observed" if result.accepted else "innovation rejected"
                            if result.accepted: seen.append(m.xy.tolist())
                        seen=seen[-500:]
                    else:
                        reason="no accepted full-body observation"
                if belief is not None and camera is not None and p.get("status")=="running":
                    now=time.perf_counter_ns()
                    if now>=belief.time_ns and (now-belief.last_observation_ns)/1e9<=args.horizon:
                        predicted=kf.predict(belief,now)
                        # Planner and display use a copy; never overwrite the filter with a forecast.
                        budget=args.horizon-predicted.gap_s
                        if budget>.05 and predicted.gap_s>.20:
                            candidates=plan(voxels,predicted,kf,robot_xy=args.robot_xy,
                                robot_yaw=args.robot_yaw,robot_radius=args.robot_radius,
                                robot_height=args.robot_height,camera_height=args.camera_height,
                                max_arrival_s=budget,samples=32,max_candidates=32)
                    else: predicted=None
                else: predicted=None
            except Exception as exc:
                camera=None;predicted=None;reason="REJECTED: "+str(exc)
            ax.clear();ax.imshow(display.T,origin="lower",extent=extent,cmap="gray",vmin=0,vmax=1)
            ax.plot(*args.robot_xy,"bs",label="Simulated base (fixed)")
            if camera is not None:
                ax.plot(*camera.T_WC[:2,3],"g^",label="Physical camera (last localized frame)")
            if seen: ax.plot(*np.asarray(seen).T,"k.-",label="Accepted measurements")
            if predicted is not None:
                radii,angle=predicted.ellipse()
                ax.add_patch(Ellipse(predicted.mean[:2],*(2*radii),angle=np.rad2deg(angle),
                                    fill=False,color="orange",lw=2,label="Model 95% ellipse"))
                ax.plot(*predicted.mean[:2],"o",color="orange")
            if candidates and candidates[0].score>0:
                ax.plot(*np.asarray(candidates[0].path_xy).T,"b--",label="Planned only")
            ax.set_aspect("equal");ax.set_xlabel("World x (m)");ax.set_ylabel("World y (m)")
            ax.set_title(reason[:90]);ax.legend(loc="upper right",fontsize=7)
            image.set_title("Full feet assumed: "+str(feet)+" | f to toggle")
            row=dict(t_ns=time.perf_counter_ns(),reason=reason,session=key,frame_token=previous,
                     camera_T_WC=camera.T_WC.tolist() if camera else None,
                     belief_mean=predicted.mean.tolist() if predicted else None,
                     covariance=predicted.P.tolist() if predicted else None,
                     last_observation_ns=belief.last_observation_ns if belief else None,
                     selected_view=asdict(candidates[0]) if candidates and candidates[0].score>0 else None,
                     mode="operator_assisted_live_planning_not_execution")
            log.write(json.dumps(row,allow_nan=False)+"\n");log.flush()
            plt.pause(.1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="command",required=True)
    g=s.add_parser("voxels")
    g.add_argument("--scene",required=True);g.add_argument("--output",required=True)
    g.add_argument("--lower",nargs=3,type=float,required=True);g.add_argument("--upper",nargs=3,type=float,required=True)
    g.add_argument("--resolution",type=float,default=.15);g.add_argument("--stride",type=int,default=8)
    r=s.add_parser("live")
    for k in ("scene","voxels","calibration","log"): r.add_argument("--"+k,required=True)
    r.add_argument("--port",type=int,default=8000)
    r.add_argument("--robot-xy",nargs=2,type=float,required=True)
    r.add_argument("--robot-yaw",type=float,required=True)
    r.add_argument("--robot-radius",type=float,default=.22);r.add_argument("--robot-height",type=float,default=.45)
    r.add_argument("--camera-height",type=float,default=1.15)
    r.add_argument("--max-age",type=float,default=.75);r.add_argument("--horizon",type=float,default=1.5)
    a=p.parse_args()
    if a.command=="voxels":
        v=from_scene(SceneBundle.load(a.scene),a.lower,a.upper,resolution=a.resolution,stride=a.stride)
        v.save(a.output);print(json.dumps(v.meta,indent=2))
    else: run(a)


if __name__=="__main__":
    main()
