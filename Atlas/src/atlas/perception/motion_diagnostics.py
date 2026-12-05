"""Timestamp-aligned visible-motion forecasts and diagnostic residuals.

Errors are against later camera-derived measurements, not physical ground truth.
No prediction is ever used as an observation or fed back into the filter.
"""
from collections import deque
import math

HORIZONS=(.5,1.,1.5)
ISSUE_NS=250_000_000
MATCH_NS=120_000_000
TRAIL_GAP_NS=300_000_000


class MotionDiagnostics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.key=None
        self.first_ns=None
        self.last_observed_ns=None
        self.last_issue_ns=None
        self.pending=deque(maxlen=64)
        self.errors={h:deque(maxlen=40) for h in HORIZONS}
        self.first_errors={h:[] for h in HORIZONS}
        self.later_errors={h:deque(maxlen=40) for h in HORIZONS}
        self.stationary_errors={h:deque(maxlen=40) for h in HORIZONS}
        self.last_comparisons={}
        self.segments=deque(maxlen=8)

    def update(self,out,posterior,filter_):
        key=(out["episode_id"],out["map_id"],out["target_uid"])
        if self.key!=key:
            self.reset()
            self.key=key
        stamp=out["time_ns"]
        observed=out["status"]=="OBSERVED" and out["measurement_accepted"] and posterior is not None
        raw=out.get("ground_measurement")
        comparisons=[]
        if observed and raw:
            if self.first_ns is None:
                self.first_ns=stamp
            # Never connect visible track segments across missing observations.
            if self.last_observed_ns is None or stamp-self.last_observed_ns>TRAIL_GAP_NS or not self.segments:
                self.segments.append(deque(maxlen=160))
            self.last_observed_ns=stamp
            self.segments[-1].append(dict(time_ns=stamp,xy=posterior.mean[:2].tolist()))
            remain=deque(maxlen=64)
            for pred in self.pending:
                due=pred["target_ns"]
                if stamp<due:
                    remain.append(pred)
                    continue
                if stamp-due>MATCH_NS:
                    continue
                h=pred["horizon_s"]
                point=raw["xy"]
                distance=math.dist(point,pred["xy"])
                stationary_error=math.dist(point,pred["origin_xy"])
                comparison=dict(pred,observation_ns=stamp,observation_xy=point,
                    error_m=distance,stationary_error_m=stationary_error,
                    time_offset_ms=(stamp-due)/1e6,measurement_method=raw.get("method"))
                self.errors[h].append(distance)
                self.stationary_errors[h].append(stationary_error)
                if len(self.first_errors[h])<10:
                    self.first_errors[h].append(distance)
                else:
                    self.later_errors[h].append(distance)
                self.last_comparisons[h]=comparison
                comparisons.append(comparison)
            self.pending=remain
        else:
            # A gap breaks the visible trail even when shorter than the gap threshold.
            self.last_observed_ns=None
            self.pending=deque((p for p in self.pending if stamp-p["target_ns"]<=MATCH_NS),maxlen=64)
        forecasts=[]
        if observed and raw and posterior.observation_count>=3 and stamp-self.first_ns>=ISSUE_NS:
            for h in HORIZONS:
                future=filter_.predict(posterior,stamp+int(h*1e9))
                radii,angle=future.ellipse()
                forecasts.append(dict(horizon_s=h,issued_ns=stamp,target_ns=future.time_ns,
                    xy=future.mean[:2].tolist(),origin_xy=posterior.mean[:2].tolist(),
                    ellipse95_m=radii.tolist(),angle_rad=angle))
            if self.last_issue_ns is None or stamp-self.last_issue_ns>=ISSUE_NS:
                self.pending.extend(forecasts)
                self.last_issue_ns=stamp
        metrics={}
        for h,errors in self.errors.items():
            first=self.first_errors[h]
            if errors:
                later=self.later_errors[h]
                baseline=self.stationary_errors[h]
                metrics[str(h)]=dict(samples=len(errors),mean_error_m=sum(errors)/len(errors),
                    first_mean_error_m=sum(first)/len(first),first_samples=len(first),
                    later_mean_error_m=sum(later)/len(later) if later else None,later_samples=len(later),
                    stationary_mean_error_m=sum(baseline)/len(baseline))
        return dict(schema="atlas-motion-diagnostics/1",observed=observed,
            position_xy=posterior.mean[:2].tolist() if observed else None,
            measurement_xy=raw["xy"] if observed and raw else None,
            velocity_xy=posterior.mean[2:].tolist() if observed else None,
            speed_m_s=float(math.hypot(*posterior.mean[2:])) if observed else None,
            forecasts=forecasts,comparisons=comparisons,
            latest_comparison=self.last_comparisons.get(1.) if observed else None,
            metrics=metrics,trail_segments=[list(s) for s in self.segments],
            reference="later_camera_projection_not_ground_truth")
