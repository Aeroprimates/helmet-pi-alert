"""3-state vertical Kalman filter fusing world-frame vertical acceleration and barometer.

State x = [height_m, velocity_m_s, accel_bias_m_s2]^T.
Supports:
- High-rate IMU prediction (e.g. 25-50 Hz) using AHRS-derived a_z_world
- Low-rate barometer measurement updates (e.g. 5 Hz) with outlier gating
- Zero-Velocity Updates (ZUPT) when IMU confirms stillness
- Graceful barometer-only operation when replaying legacy summary JSONLs
- Slow environmental barometer drift tracking while stationary or calmly wearing
"""
from dataclasses import dataclass
import math


def baro_relative_height(pressure_hpa, reference_hpa):
    """Standard atmosphere height (m) relative to reference pressure (hPa)."""
    return 44330.0 * (1.0 - (pressure_hpa / reference_hpa) ** 0.190294957)


@dataclass(frozen=True)
class VerticalState:
    height_m: float
    velocity_m_s: float
    accel_bias_m_s2: float
    height_std_m: float
    baro_raw_height_m: float | None
    baro_accepted: bool


class VerticalKalmanFilter:
    def __init__(self, baro_var=0.025, accel_process_var=0.35, bias_process_var=0.002,
                 zupt_var=0.008, gate_sigma=4.5):
        self.baro_var = max(0.005, float(baro_var))
        self.accel_process_var = float(accel_process_var)
        self.bias_process_var = float(bias_process_var)
        self.zupt_var = float(zupt_var)
        self.gate_sigma = float(gate_sigma)
        self.reset()

    def reset(self, initial_height=0.0, baro_var=None):
        if baro_var is not None:
            self.baro_var = max(0.005, float(baro_var))
        self.x = [float(initial_height), 0.0, 0.0]
        # 3x3 symmetric covariance matrix stored as list of lists
        self.P = [
            [0.25, 0.0, 0.0],
            [0.0, 0.25, 0.0],
            [0.0, 0.0, 0.05],
        ]
        self.last_t = None
        self.last_baro_height = None
        self.initialized = False

    def initialize(self, t, height_m, baro_var=None):
        self.reset(initial_height=height_m, baro_var=baro_var)
        self.last_t = t
        self.last_baro_height = height_m
        self.initialized = True

    def shift_height(self, delta_m):
        """Shift height state seamlessly (e.g., for slow barometer drift absorption)."""
        self.x[0] += delta_m

    def predict(self, t, a_z_world=0.0, dt=None):
        """Propagate state forward by dt seconds using vertical linear acceleration."""
        if not self.initialized:
            self.last_t = t
            return
        if dt is None:
            dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        if dt <= 0.0:
            return
        dt = min(dt, 0.5)

        h, v, b = self.x
        a_eff = max(-25.0, min(25.0, float(a_z_world))) - b
        dt2 = dt * dt
        half_dt2 = 0.5 * dt2

        # State prediction
        self.x[0] = h + v * dt + half_dt2 * a_eff
        # Mild velocity leak prevents unbounded drift during barometer outages
        self.x[1] = (v + a_eff * dt) * math.exp(-0.08 * dt)
        self.x[2] = max(-1.5, min(1.5, b * math.exp(-0.02 * dt)))

        # F = [[1, dt, -0.5*dt^2], [0, 1, -dt], [0, 0, 1]]
        F = (
            (1.0, dt, -half_dt2),
            (0.0, 1.0, -dt),
            (0.0, 0.0, 1.0),
        )
        # FP = F * P
        P = self.P
        FP = [[0.0, 0.0, 0.0] for _ in range(3)]
        for i in range(3):
            for j in range(3):
                FP[i][j] = F[i][0] * P[0][j] + F[i][1] * P[1][j] + F[i][2] * P[2][j]

        # P_new = FP * F^T + Q
        qa = self.accel_process_var
        qb = self.bias_process_var
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        Q = (
            (0.25 * dt4 * qa, 0.5 * dt3 * qa, 0.0),
            (0.5 * dt3 * qa, dt2 * qa, 0.0),
            (0.0, 0.0, dt * qb),
        )
        Pn = [[0.0, 0.0, 0.0] for _ in range(3)]
        for i in range(3):
            for j in range(3):
                Pn[i][j] = (FP[i][0] * F[j][0] + FP[i][1] * F[j][1]
                            + FP[i][2] * F[j][2] + Q[i][j])
        # Enforce symmetry
        for i in range(3):
            for j in range(i + 1, 3):
                avg = 0.5 * (Pn[i][j] + Pn[j][i])
                Pn[i][j] = Pn[j][i] = avg
        self.P = Pn

    def _scalar_update(self, idx, z, r_var, gate_sigma=None):
        """Kalman update for a single state component H = e_idx^T."""
        y = z - self.x[idx]
        s = self.P[idx][idx] + r_var
        if s <= 1e-12:
            return False
        if gate_sigma is not None and abs(y) > gate_sigma * math.sqrt(s):
            return False

        K = [self.P[i][idx] / s for i in range(3)]
        for i in range(3):
            self.x[i] += K[i] * y
        self.x[2] = max(-1.5, min(1.5, self.x[2]))

        # Joseph-like symmetric covariance update: P = (I - K H) P
        P = self.P
        Pn = [[0.0, 0.0, 0.0] for _ in range(3)]
        for i in range(3):
            ki = K[i]
            for j in range(3):
                Pn[i][j] = P[i][j] - ki * P[idx][j]
        for i in range(3):
            Pn[i][i] = max(1e-8, Pn[i][i])
            for j in range(i + 1, 3):
                avg = 0.5 * (Pn[i][j] + Pn[j][i])
                Pn[i][j] = Pn[j][i] = avg
        self.P = Pn
        return True

    def update_barometer(self, t, baro_height_m):
        """Fuse a barometer height observation (meters relative to reference)."""
        self.last_baro_height = baro_height_m
        if not self.initialized:
            self.initialize(t, baro_height_m)
            return True
        if self.last_t is not None and t > self.last_t:
            self.predict(t, a_z_world=0.0)
        accepted = self._scalar_update(0, baro_height_m, self.baro_var, gate_sigma=self.gate_sigma)
        if not accepted:
            # If the filter somehow diverged badly from sustained real baro height,
            # allow soft pull with inflated variance so it never locks out forever.
            accepted = self._scalar_update(0, baro_height_m, self.baro_var * 16.0, gate_sigma=None)
        return accepted

    def update_zupt(self, strength=1.0):
        """Zero-velocity pseudo-measurement when the helmet is confirmed stationary."""
        if not self.initialized or strength <= 0.0:
            return
        r_eff = self.zupt_var / max(0.1, min(1.0, strength))
        self._scalar_update(1, 0.0, r_eff, gate_sigma=None)

    def state(self, baro_accepted=True):
        return VerticalState(
            height_m=self.x[0],
            velocity_m_s=self.x[1],
            accel_bias_m_s2=self.x[2],
            height_std_m=math.sqrt(max(0.0, self.P[0][0])),
            baro_raw_height_m=self.last_baro_height,
            baro_accepted=baro_accepted,
        )
