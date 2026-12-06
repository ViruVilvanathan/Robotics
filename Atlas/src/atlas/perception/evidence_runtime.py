"""Atlas consumer for Peekabot atlas_frame JSONL events.

Surveyed operation is the default. Explicit opt-in estimated demo operation
uses an operator-declared stationary pose and an unvalidated occupancy map.
No simulated pose or pixel prediction is used as an observed footpoint.
"""
import argparse
import json
import sys
import time
import numpy as np
from .geometry import FrameRef, LocalizedCamera, Footpoint, ground_measurement
from .belief import Belief, ConstantVelocity
from .grid import VoxelMap, from_scene
from .scene import SceneBundle
from .planner import plan, planning_grid, occluding_voxel


class EvidenceSession:
    def __init__(self, scene, voxels, camera, *, mode="replay", max_age_s=1.,
                 max_gap_s=1.5, robot_xy=None, robot_yaw=0.,
                 prediction_horizon_s=None, estimated_demo=False):
        self.estimated_demo = estimated_demo is True
        if self.estimated_demo:
            estimated = "estimated_not_independently_validated"
            if (scene.meta.get("schema") != "peekabot-external-scene/1" or
                    scene.meta.get("metric_status") != estimated or
                    scene.meta.get("physical_safety_validated") is not False or
                    voxels.meta.get("metric_status") != estimated or
                    voxels.meta.get("demo_only") is not True or
                    voxels.meta.get("physical_safety_validated") is not False or
                    voxels.meta.get("source_map_id") != voxels.map_id or
                    camera.get("pose_kind") != "operator_assumed_stationary" or
                    camera.get("metric_status") != estimated or
                    camera.get("physical_safety_validated") is not False):
                raise ValueError("Explicit estimated demo provenance required")
        else:
            scene.require_metric()
        if (scene.meta["map_id"] != voxels.map_id or
                camera["map_id"] != voxels.map_id):
            raise ValueError("Camera, scene and voxel map must agree")
        if not self.estimated_demo and camera.get("pose_kind") != "surveyed_stationary_physical":
            raise ValueError("Explicit surveyed physical camera pose required")
        if prediction_horizon_s is None:
            prediction_horizon_s = min(1.5, max_gap_s)
        if (mode not in ("live", "replay") or
                not np.isfinite([max_age_s, max_gap_s, prediction_horizon_s]).all() or
                min(max_age_s, max_gap_s, prediction_horizon_s) <= 0 or
                prediction_horizon_s > max_gap_s):
            raise ValueError("Invalid runtime policy")
        self.camera, self.voxels, self.mode = camera, voxels, mode
        self.max_age_s, self.max_gap_s = max_age_s, max_gap_s
        self.prediction_horizon_s = prediction_horizon_s
        self.robot_xy, self.robot_yaw = robot_xy, robot_yaw
        self.filter = ConstantVelocity()
        self.demo_search = None
        self.last_observed = None
        if self.estimated_demo:
            from .demo_search import DemoSearch
            self.demo_search = DemoSearch(voxels, camera) if robot_xy is not None else None
            if self.demo_search is not None:
                self.demo_search._routes(robot_xy,robot_yaw)
        self.belief = None
        self.episode = None
        self.last_frame = -1
        self.last_ns = 0
        self.pose_invalidated = False
        self.pose_started = False
        self.last_plan_ns = None
        self.planning_grid_id = planning_grid(voxels)["grid_id"] if self.estimated_demo else None

    def checkpoint(self):
        """Persist only a live posterior backed by a physical observation."""
        belief = self.belief
        if self.estimated_demo or self.mode != "live" or belief is None or belief.status != "OBSERVED":
            raise ValueError("A current observed live belief is required")
        return dict(schema="atlas-belief-checkpoint/1", map_id=belief.map_id,
                    source_id=self.camera["source_id"], calibration_id=self.camera["calibration_id"],
                    episode_id=belief.session_id, target_uid=belief.target_uid,
                    frame_id=self.last_frame, time_ns=belief.time_ns, mean=belief.mean.tolist(),
                    P=belief.P.tolist(), observation_count=belief.observation_count)

    def restore_checkpoint(self, checkpoint):
        """Resume the same physical source after independently relocalizing it."""
        if (self.estimated_demo or self.mode != "live" or self.last_frame != -1 or
                checkpoint.get("schema") != "atlas-belief-checkpoint/1" or
                checkpoint.get("map_id") != self.voxels.map_id or
                checkpoint.get("source_id") != self.camera["source_id"] or
                checkpoint.get("calibration_id") != self.camera["calibration_id"]):
            raise ValueError("Checkpoint does not match this live map, camera and calibration")
        frame_id, stamp = checkpoint["frame_id"], checkpoint["time_ns"]
        if type(frame_id) is not int or frame_id < 0 or type(stamp) is not int:
            raise ValueError("Invalid checkpoint frame provenance")
        belief = Belief(checkpoint["target_uid"], checkpoint["episode_id"], checkpoint["map_id"],
                        stamp, stamp, checkpoint["mean"], checkpoint["P"],
                        checkpoint["observation_count"])
        self.belief = belief
        self.episode, self.last_frame, self.last_ns = belief.session_id, frame_id, stamp

    def consume(self, event, now_ns=None):
        if event.get("kind") != "atlas_frame":
            return None
        p = event["payload"]
        started_ns=time.perf_counter_ns()
        # A worker can receive the configured camera position after construction.
        # Never fall back to the surveyed planner merely because CLI XY was absent.
        if self.estimated_demo and self.demo_search is None and self.robot_xy is not None:
            from .demo_search import DemoSearch
            self.demo_search=DemoSearch(self.voxels,self.camera)
            self.demo_search._routes(self.robot_xy,self.robot_yaw)
        if (event.get("schema") != "peekabot-episode/1" or
                p.get("contract") != "atlas-frame/1" or
                p["source_id"] != self.camera["source_id"] or
                p["image_size"] != self.camera["image_size"]):
            raise ValueError("Evidence contract/source/calibration mismatch")
        if p["source_kind"] not in ("video", "webcam"):
            raise ValueError("Unsupported source")
        if self.mode == "live" and p["source_kind"] != "webcam":
            raise ValueError("Recorded video cannot be live evidence")
        episode = event["episode_id"]
        if self.episode not in (None, episode):
            raise ValueError("New episode requires a new session")
        stamp = (int(p["motion_ns"])+1 if p["source_kind"] == "video"
                 else event["t_capture_ns"])
        fid = event["frame_id"]
        if fid <= self.last_frame or stamp <= self.last_ns:
            raise ValueError("Duplicate/reordered evidence")
        self.episode, self.last_frame, self.last_ns = episode, fid, stamp
        ref = FrameRef(episode, p["source_id"], fid, stamp,
                       self.voxels.map_id, self.camera["calibration_id"])
        uid = p["target_uid"]
        if self.belief is not None:
            gap_s = (stamp - self.belief.last_observation_ns) / 1e9
            if self.belief.target_uid != uid or gap_s > self.max_gap_s:
                self.belief = None
                self.last_plan_ns = None
                if self.demo_search is not None:
                    self.demo_search.reset_motion()
        if p["stationary"]:
            self.pose_started = True
        elif self.pose_started:
            self.pose_invalidated = True
        age_now = (time.perf_counter_ns() if now_ns is None else now_ns) if self.mode == "live" else stamp
        reason = "no_identity_observation"
        obs = p["observation"]
        accepted = False
        measurement = None
        innovation_sq = None
        landmark_diagnostics = []
        if self.pose_invalidated:
            reason = "camera_pose_invalidated"
            self.belief = None
        elif not self.pose_started:
            reason = "waiting_for_stationary_declaration"
        elif not 0 <= (age_now-stamp)/1e9 <= self.max_age_s:
            reason = "stale_or_future_frame"
        elif uid and obs and obs.get("identity_accepted") is True:
            if self.estimated_demo and "target_height_m" in self.camera:
                from .demo_landmarks import choose_measurement
                loc=LocalizedCamera(ref,self.camera["K"],self.camera["T_WC"],self.camera["pose_cov"],True)
                m,measurement,landmark_diagnostics=choose_measurement(loc,obs,self.camera,uid,age_now,self.max_age_s,self.voxels)
                reason="no_usable_box_projection"
                if m is not None:
                    idx=self.voxels.index([*m.xy,.20])
                    measurement["map_index"]=[int(v) for v in idx]
                    measurement["shared_walkable"]=bool(self.demo_search.clear[idx[:2]]) if self.demo_search is not None else None
                    if self.belief is None or self.belief.gap_s>self.prediction_horizon_s or (stamp-self.belief.last_observation_ns)/1e9>self.prediction_horizon_s:
                        # Reinitialize spatial velocity after a long absence; identity is still verified.
                        self.belief=self.filter.initialize(m)
                        accepted=True
                    else:
                        update=self.filter.update(self.belief,m)
                        self.belief,accepted=update.belief,update.accepted
                        innovation_sq=update.mahalanobis_sq
                    reason="observed_"+measurement["method"] if accepted else "innovation_rejected"
            elif obs.get("feet_proxy_enabled") is not True:
                reason = "footpoint_proxy_not_enabled_or_clipped"
            elif obs.get("footpoint_kind") != "bbox_bottom_proxy":
                reason = "unsupported_footpoint"
            else:
                import cv2
                K = np.asarray(self.camera["K"], float)
                D = np.asarray(self.camera["distortion"], float)
                raw = np.asarray(obs["uv"], float).reshape(1,1,2)
                uv = cv2.undistortPoints(raw,K,D,P=K).reshape(2)
                loc = LocalizedCamera(ref,K,self.camera["T_WC"],
                                      self.camera["pose_cov"],True)
                foot = Footpoint(ref,uid,uv,
                                 np.eye(2)*float(self.camera["pixel_sigma"])**2,
                                 True,True)
                try:
                    m = ground_measurement(loc,foot,now_ns=age_now,
                                           max_age_s=self.max_age_s,
                                           floor_sigma_m=.10 if self.estimated_demo else .03,
                                           model_sigma_m=.35 if self.estimated_demo else .05)
                    measurement = dict(xy=m.xy.tolist(), covariance=m.R.tolist(), uv=uv.tolist())
                    if self.estimated_demo:
                        idx=self.voxels.index([*m.xy,.20])
                        measurement["map_index"]=[int(v) for v in idx] if idx is not None else None
                        measurement["shared_walkable"]=bool(self.demo_search.clear[idx[:2]]) if idx is not None and self.demo_search is not None else None
                        if idx is None:
                            raise ValueError("Estimated footpoint outside demo map")
                    if self.belief is None:
                        self.belief = self.filter.initialize(m)
                        accepted = True
                    else:
                        update = self.filter.update(self.belief,m)
                        self.belief,accepted = update.belief,update.accepted
                        innovation_sq = update.mahalanobis_sq
                    reason = "observed_proxy" if accepted else "innovation_rejected"
                except ValueError as exc:
                    reason = str(exc)
        if accepted and measurement is not None and measurement.get("method")=="bbox_width_proxy":
            # Width/pose/model errors are correlated across consecutive frames.
            # Prevent repeated observations from erasing their uncertainty.
            from dataclasses import replace
            from .demo_landmarks import spatial_covariance_floor
            P=spatial_covariance_floor(self.belief.P,np.asarray(measurement["covariance"],float))
            self.belief=replace(self.belief,P=P)
        if accepted:
            self.last_observed = self.belief
        elif self.belief is None:
            self.last_observed = None
        if self.demo_search is not None:
            if accepted:
                self.demo_search.observe(self.belief)
            missing=(uid is not None and reason=="no_identity_observation" and
                     p["stationary"] and not self.pose_invalidated and
                     0 <= (age_now-stamp)/1e9 <= self.max_age_s)
            self.demo_search.evidence(stamp,missing)
        if self.belief is not None and self.belief.time_ns < stamp:
            self.belief = self.filter.predict(self.belief,stamp)
        out = dict(schema="atlas-belief/1",mode=self.mode,episode_id=episode,
                   frame_id=fid,time_ns=stamp,map_id=self.voxels.map_id,
                   target_uid=uid,reason=reason,measurement_accepted=accepted,
                   camera_pose_kind=self.camera["pose_kind"],
                   status="UNKNOWN",belief=None,candidates=[],
                   estimated_demo=self.estimated_demo, planning_grid_id=self.planning_grid_id,
                   physical_safety_validated=False)
        if self.estimated_demo:
            out["ground_measurement"] = measurement
            out["innovation_mahalanobis_sq"] = innovation_sq
            out["landmark_diagnostics"] = landmark_diagnostics
            out["debug"] = dict(search_initialized=self.demo_search is not None,
                capture_age_ms=(age_now-stamp)/1e6, calibration_id=self.camera["calibration_id"],
                stationary=p["stationary"], frame_observation=obs,
                pose_error=(p.get("pose_diagnostics") or {}).get("error"),
                pose_inference=(p.get("pose_diagnostics") or {}),
                robot_xy=list(self.robot_xy) if self.robot_xy is not None else None,
                robot_yaw=float(self.robot_yaw),filter_q=self.filter.q,
                before_prediction_ms=(time.perf_counter_ns()-started_ns)/1e6)
        b = self.belief
        if b is None:
            return out
        # Never show a stale frame as a current observed live belief.
        if self.mode=="live" and not 0 <= (age_now-stamp)/1e9 <= self.max_age_s:
            return out
        radii,angle = b.ellipse()
        out.update(status=b.status,belief=dict(mean=b.mean.tolist(),P=b.P.tolist(),
                   gap_s=b.gap_s,observations=b.observation_count,
                   ellipse95_m=radii.tolist(),angle_rad=angle))
        deadline_ns = b.last_observation_ns + int(self.max_gap_s * 1e9)
        out["search_deadline_ns"] = deadline_ns
        if b.status == "OBSERVED":
            self.last_plan_ns = None
        elif b.gap_s <= self.prediction_horizon_s:
            remaining_ns = max(0, b.last_observation_ns + int(self.prediction_horizon_s * 1e9) - stamp)
            out["predicted_trajectory"] = [
                dict(time_ns=forecast.time_ns, xy=forecast.mean[:2].tolist())
                for forecast in (self.filter.predict(b, stamp + remaining_ns * step // 4)
                                 for step in range(5))
            ]
        if b.status == "PREDICTED":
            out["prediction_phase"] = ("short_term" if b.gap_s <= self.prediction_horizon_s
                                       else "search_only")
            if self.estimated_demo and self.demo_search is not None and self.last_observed is not None:
                out["search_policy"] = "map_conditioned"
                # An identity-approved person with unusable geometry is not an
                # occlusion. Do not draw a hidden-person region or plan a search.
                if obs and obs.get("identity_accepted") is True:
                    out["search_region"]=None
                    out["planning_reason"]="Identity visible; spatial measurement rejected"
                    out["plan_time_ns"]=stamp
                    self.last_plan_ns=None
                else:
                    out["search_region"] = self.demo_search.region(self.last_observed,self.filter,stamp)
                    if out["search_region"] is None:
                        out["planning_reason"]="No consistent map-supported search region"
                        out["plan_time_ns"]=stamp
                        self.last_plan_ns=None
                    elif self.demo_search.missing_since_ns is None or stamp-self.demo_search.missing_since_ns<750_000_000:
                        out["planning_reason"]="Confirming continuous identity loss"
                        out["plan_time_ns"]=stamp
                        self.last_plan_ns=None
                    out["debug"]["search_conditioning"]=dict(self.demo_search.distribution_diagnostics)
                out["debug"]["anchor"]=self.demo_search.anchor_diagnostics
            elif self.estimated_demo:
                try:
                    out["occluder"] = occluding_voxel(self.voxels,
                        np.asarray(self.camera["T_WC"])[:3,3], b.mean[:2])
                except ValueError:
                    out["occluder"] = None
        if (self.robot_xy is not None and b.status=="PREDICTED" and
                (not self.estimated_demo or (self.demo_search is not None and
                 self.demo_search.missing_since_ns is not None and
                 stamp-self.demo_search.missing_since_ns>=750_000_000 and
                 out.get("search_region") is not None)) and
                (self.last_plan_ns is None or stamp-self.last_plan_ns>=500_000_000)):
            self.last_plan_ns = stamp
            # Simulated pose only. Bound workload and remaining prediction horizon.
            remaining=(deadline_ns-age_now)/1e9
            if remaining>0 and self.demo_search is not None and self.last_observed is not None:
                plan_started=time.perf_counter_ns()
                try:
                    out["candidates"],out["occluder"],out["planning_reason"] = self.demo_search.plan(
                        self.last_observed,self.filter,age_now,self.robot_xy,self.robot_yaw,max_arrival_s=remaining)
                except ValueError as exc:
                    out["planning_reason"] = str(exc)
                out["plan_time_ns"] = stamp
                out["plan_execution"] = "estimated_advisory"
                out["planning_diagnostics"]=self.demo_search.plan_diagnostics
                out["debug"]["plan_ms"]=(time.perf_counter_ns()-plan_started)/1e6
                out["plan_valid_until_ns"] = min(deadline_ns, stamp+1_500_000_000)
            elif remaining>0 and not self.estimated_demo:
                from dataclasses import asdict
                # Arrival predictions include elapsed capture/processing delay.
                planning_belief = self.filter.predict(b, age_now)
                # The default robot policy stays unchanged. Demo proposals are
                # advisory only and use the declared camera height/FOV.
                extra = {}
                if self.estimated_demo:
                    extra = dict(camera_height=float(self.camera["T_WC"][2][3]),
                                 horizontal_fov_deg=float(self.camera["horizontal_fov_deg"]),
                                 vertical_fov_deg=float(self.camera["vertical_fov_deg"]))
                try:
                    candidates=plan(self.voxels,planning_belief,self.filter,robot_xy=self.robot_xy,
                        robot_yaw=self.robot_yaw,max_arrival_s=remaining,
                        max_candidates=32,samples=32,**extra)
                except ValueError as exc:
                    if not self.estimated_demo:
                        raise
                    out["planning_reason"] = str(exc)
                    candidates = []
                out["candidates"]=[asdict(c) for c in candidates if c.score > 0][:8]
                out["plan_execution"]="simulation_only"
                out["plan_time_ns"] = stamp
        return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    grid=sub.add_parser("grid")
    grid.add_argument("--scene",required=True)
    grid.add_argument("--lower",nargs=3,type=float,required=True)
    grid.add_argument("--upper",nargs=3,type=float,required=True)
    grid.add_argument("--resolution",type=float,default=.15)
    grid.add_argument("--output",required=True)
    run=sub.add_parser("consume")
    for key in ("scene","voxels","camera"):
        run.add_argument("--"+key,required=True)
    run.add_argument("--mode",choices=["live","replay"],default="replay")
    run.add_argument("--robot-xy",nargs=2,type=float)
    run.add_argument("--robot-yaw",type=float,default=0.)
    args=parser.parse_args()
    scene=SceneBundle.load(args.scene)
    if args.command=="grid":
        from_scene(scene,args.lower,args.upper,resolution=args.resolution).save(args.output)
        return
    with open(args.camera) as f:
        camera=json.load(f)
    runtime=EvidenceSession(scene,VoxelMap.load(args.voxels),camera,
        mode=args.mode,robot_xy=args.robot_xy,robot_yaw=args.robot_yaw)
    for line in sys.stdin:
        out=runtime.consume(json.loads(line))
        if out is not None:
            print(json.dumps(out,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
