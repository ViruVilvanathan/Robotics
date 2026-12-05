"""Timestamped planar constant-velocity belief. No observations are invented."""
from dataclasses import dataclass
import numpy as np
from .geometry import GroundMeasurement, _array, covariance


@dataclass(frozen=True)
class Belief:
    target_uid: str
    session_id: str
    map_id: str
    time_ns: int
    last_observation_ns: int
    mean: np.ndarray  # [x, y, vx, vy] in metres, metres/second
    P: np.ndarray
    observation_count: int

    def __post_init__(self):
        if (not all((self.target_uid, self.session_id, self.map_id)) or
                not 0 < self.last_observation_ns <= self.time_ns or
                self.observation_count < 1):
            raise ValueError("Invalid belief provenance")
        object.__setattr__(self, "mean", _array(self.mean, (4,), "mean"))
        object.__setattr__(self, "P", covariance(self.P, 4, "P"))

    @property
    def status(self):
        return "OBSERVED" if self.time_ns == self.last_observation_ns else "PREDICTED"

    @property
    def gap_s(self):
        return (self.time_ns - self.last_observation_ns) / 1e9

    def ellipse(self, probability=0.95):
        """Semi-axes metres and major-axis angle radians (Gaussian assumption)."""
        if not 0 < probability < 1:
            raise ValueError("Invalid probability")
        eig, vec = np.linalg.eigh(self.P[:2, :2])
        order = np.argsort(eig)[::-1]
        radii = np.sqrt(np.maximum(eig[order], 0) * (-2 * np.log1p(-probability)))
        major = vec[:, order[0]]
        return radii, float(np.arctan2(major[1], major[0]))


@dataclass(frozen=True)
class UpdateResult:
    belief: Belief
    accepted: bool
    mahalanobis_sq: float


class ConstantVelocity:
    """Continuous white-acceleration model; q in m^2/s^3, actual elapsed time."""
    def __init__(self, q=0.5, velocity_sigma=1.5, gate_chi2=9.21034):
        if not np.isfinite([q, velocity_sigma, gate_chi2]).all() or min(q, velocity_sigma, gate_chi2) <= 0:
            raise ValueError("Invalid filter settings")
        self.q = q
        self.velocity_sigma = velocity_sigma
        self.gate_chi2 = gate_chi2

    def initialize(self, m: GroundMeasurement):
        P = np.zeros((4, 4))
        P[:2, :2] = m.R
        P[2:, 2:] = np.eye(2) * self.velocity_sigma**2
        return Belief(m.target_uid, m.ref.session_id, m.ref.map_id,
                      m.ref.capture_ns, m.ref.capture_ns,
                      np.r_[m.xy, 0., 0.], P, 1)

    def predict(self, b: Belief, time_ns: int):
        if time_ns < b.time_ns:
            raise ValueError("Cannot predict backwards")
        dt = (time_ns - b.time_ns) / 1e9
        I = np.eye(2)
        F = np.block([[I, dt*I], [np.zeros((2, 2)), I]])
        Q = self.q * np.block([[dt**3/3*I, dt**2/2*I],
                               [dt**2/2*I, dt*I]])
        P = F @ b.P @ F.T + Q
        return Belief(b.target_uid, b.session_id, b.map_id, time_ns,
                      b.last_observation_ns, F @ b.mean, (P+P.T)/2,
                      b.observation_count)

    def update(self, b: Belief, m: GroundMeasurement):
        if ((m.target_uid, m.ref.session_id, m.ref.map_id) !=
                (b.target_uid, b.session_id, b.map_id) or
                m.ref.capture_ns <= b.last_observation_ns or
                m.ref.capture_ns < b.time_ns):
            raise ValueError("Wrong target/map/session or duplicate/reordered measurement")
        p = self.predict(b, m.ref.capture_ns)
        H = np.c_[np.eye(2), np.zeros((2, 2))]
        innovation = m.xy - H @ p.mean
        S = H @ p.P @ H.T + m.R
        d2 = float(innovation @ np.linalg.solve(S, innovation))
        if d2 > self.gate_chi2:
            return UpdateResult(p, False, d2)
        K = np.linalg.solve(S, H @ p.P).T
        A = np.eye(4) - K @ H
        # Joseph form preserves positive semidefiniteness.
        P = A @ p.P @ A.T + K @ m.R @ K.T
        posterior = Belief(p.target_uid, p.session_id, p.map_id, p.time_ns,
                           p.time_ns, p.mean + K @ innovation, (P+P.T)/2,
                           p.observation_count + 1)
        return UpdateResult(posterior, True, d2)
