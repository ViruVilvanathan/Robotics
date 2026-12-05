"""Metric camera geometry. No inference, localization, or synthetic fallbacks.

World: right handed, +Z up, floor z=0 unless specified. Camera: OpenCV
+X right, +Y down, +Z forward. T_WC maps optical coordinates to world.
Pixels must already be undistorted with the supplied K. All times are
host monotonic nanoseconds within one acquisition session.
"""
from dataclasses import dataclass
import numpy as np


def _array(value, shape, name):
    a = np.array(value, dtype=float, copy=True)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite shape {shape}")
    a.setflags(write=False)
    return a


def covariance(value, n, name="covariance"):
    a = _array(value, (n, n), name)
    if not np.allclose(a, a.T, atol=1e-10, rtol=0):
        raise ValueError(f"{name}: not symmetric")
    if np.linalg.eigvalsh(a).min() < -1e-10:
        raise ValueError(f"{name}: not positive semidefinite")
    return a


@dataclass(frozen=True)
class FrameRef:
    session_id: str
    source_id: str
    frame_id: int
    capture_ns: int
    map_id: str
    calibration_id: str

    def __post_init__(self):
        if not all((self.session_id, self.source_id, self.map_id, self.calibration_id)):
            raise ValueError("Frame provenance required")
        if type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError("Invalid frame ID")
        if type(self.capture_ns) is not int or self.capture_ns <= 0:
            raise ValueError("Invalid monotonic timestamp")


@dataclass(frozen=True)
class LocalizedCamera:
    ref: FrameRef
    K: np.ndarray
    T_WC: np.ndarray
    # Translation metres, then world-axis rotation radians, at camera center.
    pose_cov: np.ndarray
    valid: bool

    def __post_init__(self):
        k = _array(self.K, (3, 3), "K")
        t = _array(self.T_WC, (4, 4), "T_WC")
        r = t[:3, :3]
        if (min(k[0, 0], k[1, 1]) <= 0 or
                not np.allclose(k[2], [0, 0, 1]) or
                not np.allclose(t[3], [0, 0, 0, 1]) or
                not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or
                not np.isclose(np.linalg.det(r), 1, atol=1e-6)):
            raise ValueError("Invalid camera intrinsics or rigid transform")
        object.__setattr__(self, "K", k)
        object.__setattr__(self, "T_WC", t)
        object.__setattr__(self, "pose_cov", covariance(self.pose_cov, 6, "pose_cov"))


@dataclass(frozen=True)
class Footpoint:
    ref: FrameRef
    target_uid: str
    uv: np.ndarray
    pixel_cov: np.ndarray
    identity_accepted: bool
    feet_visible: bool

    def __post_init__(self):
        if not self.target_uid:
            raise ValueError("Target UID required")
        object.__setattr__(self, "uv", _array(self.uv, (2,), "uv"))
        object.__setattr__(self, "pixel_cov", covariance(self.pixel_cov, 2, "pixel_cov"))


@dataclass(frozen=True)
class GroundMeasurement:
    ref: FrameRef
    target_uid: str
    xy: np.ndarray
    R: np.ndarray

    def __post_init__(self):
        if not self.target_uid:
            raise ValueError("Target UID required")
        object.__setattr__(self, "xy", _array(self.xy, (2,), "xy"))
        object.__setattr__(self, "R", covariance(self.R, 2, "R"))
        if np.linalg.eigvalsh(self.R).min() <= 0:
            raise ValueError("Measurement covariance must be positive definite")


def backproject_z(camera, uv, depth_z_m):
    """Backproject optical-axis Z, not Euclidean range."""
    if not camera.valid or not np.isfinite(depth_z_m) or depth_z_m <= 0:
        raise ValueError("Invalid camera localization or depth")
    ray = np.linalg.solve(camera.K, [* _array(uv, (2,), "uv"), 1.0])
    return camera.T_WC[:3, :3] @ (depth_z_m * ray) + camera.T_WC[:3, 3]


def _intersection(k, transform, uv, floor_z, max_range, *, allow_upward=False):
    ray = transform[:3, :3] @ np.linalg.solve(k, [uv[0], uv[1], 1.0])
    ray /= np.linalg.norm(ray)
    center = transform[:3, 3]
    if allow_upward:
        if abs(ray[2]) < .10:
            raise ValueError("Landmark ray nearly parallel to height plane")
    elif ray[2] >= -0.05:
        raise ValueError("Ray parallel to floor or above horizon")
    distance = (floor_z - center[2]) / ray[2]
    if not 0 < distance <= max_range:
        raise ValueError("Floor intersection outside valid range")
    return (center + distance * ray)[:2]


@dataclass(frozen=True)
class HeightLandmark:
    ref: FrameRef
    target_uid: str
    uv: np.ndarray
    pixel_cov: np.ndarray
    identity_accepted: bool

    def __post_init__(self):
        if not self.target_uid:
            raise ValueError("Target UID required")
        object.__setattr__(self,"uv",_array(self.uv,(2,),"uv"))
        object.__setattr__(self,"pixel_cov",covariance(self.pixel_cov,2,"pixel_cov"))


def height_measurement(camera, obs, *, height_m, height_sigma_m, now_ns,
                       max_age_s, max_range_m=7., model_sigma_m=.35):
    if not isinstance(obs,HeightLandmark) or not np.isfinite(height_m) or height_m<0:
        raise ValueError("Invalid height landmark")
    return _plane_measurement(camera,obs,now_ns=now_ns,max_age_s=max_age_s,
        floor_z_m=height_m,floor_sigma_m=height_sigma_m,max_range_m=max_range_m,
        model_sigma_m=model_sigma_m,allow_upward=True)


def ground_measurement(camera: LocalizedCamera, obs: Footpoint, *,
                       now_ns: int, max_age_s: float, floor_z_m=0.0,
                       floor_sigma_m=0.03, max_range_m=15.0,
                       model_sigma_m=0.05) -> GroundMeasurement:
    if not isinstance(obs,Footpoint) or not obs.feet_visible:
        raise ValueError("Missing fresh identity-approved localized footpoint")
    return _plane_measurement(camera,obs,now_ns=now_ns,max_age_s=max_age_s,
        floor_z_m=floor_z_m,floor_sigma_m=floor_sigma_m,max_range_m=max_range_m,
        model_sigma_m=model_sigma_m)


def _plane_measurement(camera, obs, *,
                       now_ns: int, max_age_s: float, floor_z_m=0.0,
                       floor_sigma_m=0.03, max_range_m=15.0,
                       model_sigma_m=0.05, allow_upward=False) -> GroundMeasurement:
    """First-order pixel, SE(3), floor and model-error propagation.

    Exact provenance required; rejected inputs produce no measurement.
    Model sigma is a configurable error floor, not a calibrated accuracy claim.
    Scale uncertainty is not yet modeled: caller must validate metric map first.
    """
    if (not camera.valid or camera.ref != obs.ref or not obs.identity_accepted):
        raise ValueError("Missing fresh identity-approved localized footpoint")
    if (not np.isfinite([max_age_s, floor_z_m, floor_sigma_m, max_range_m,
                         model_sigma_m]).all() or max_age_s <= 0 or
            floor_sigma_m < 0 or max_range_m <= 0 or model_sigma_m <= 0):
        raise ValueError("Invalid measurement policy")
    age = (now_ns - obs.ref.capture_ns) / 1e9
    if not 0 <= age <= max_age_s:
        raise ValueError("Stale or future observation")
    k, t, uv = camera.K, camera.T_WC, obs.uv
    mean = _intersection(k, t, uv, floor_z_m, max_range_m,allow_upward=allow_upward)
    # Analytic Jacobian with local world-axis rotation perturbations.
    ray = t[:3, :3] @ np.linalg.solve(k, [uv[0], uv[1], 1.0])
    center = t[:3, 3]
    z = ray[2]
    alpha = (floor_z_m - center[2]) / z
    d_ray = t[:3, :3] @ np.linalg.inv(k)[:, :2]
    j_ray = alpha * (np.eye(3) - np.outer(ray, [0., 0., 1.]) / z)
    j_pixel = (j_ray @ d_ray)[:2]
    skew = np.array([[0., -ray[2], ray[1]],
                     [ray[2], 0., -ray[0]],
                     [-ray[1], ray[0], 0.]])
    j_translation = (np.eye(3) - np.outer(ray, [0., 0., 1.]) / z)[:2]
    j_pose = np.column_stack((j_translation, (-j_ray @ skew)[:2]))
    j_floor = ray[:2] / z
    R = (j_pixel @ obs.pixel_cov @ j_pixel.T +
         j_pose @ camera.pose_cov @ j_pose.T +
         floor_sigma_m**2 * np.outer(j_floor, j_floor) +
         model_sigma_m**2 * np.eye(2))
    return GroundMeasurement(obs.ref, obs.target_uid, mean, (R + R.T) / 2)
