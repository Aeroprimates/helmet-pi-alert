"""Adaptive 6-DOF Mahony quaternion AHRS in pure Python.

Tracks 3D orientation (body -> world) without gimbal lock, separates gravity
from linear acceleration, and decomposes gyroscope angular velocity into
world-vertical yaw (head turn) vs. perpendicular tipping rate (pitch/roll).
"""
from dataclasses import dataclass
import math


GRAVITY_STANDARD = 9.80665


def vec_norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def vec_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def angle_between_deg(u, v):
    """Angle in degrees [0, 180] between two 3D vectors, or None if degenerate."""
    if u is None or v is None:
        return None
    nu = vec_norm(u)
    nv = vec_norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return None
    cos_val = max(-1.0, min(1.0, vec_dot(u, v) / (nu * nv)))
    return math.degrees(math.acos(cos_val))


def quat_from_up_vector(accel):
    """Return unit quaternion q such that R(q)^T * (0, 0, 1) == normalize(accel)."""
    norm = vec_norm(accel)
    if norm < 1e-6:
        return (1.0, 0.0, 0.0, 0.0)
    ax, ay, az = accel[0] / norm, accel[1] / norm, accel[2] / norm
    if az < -0.99999:
        return (0.0, 1.0, 0.0, 0.0)
    # Shortest-arc quaternion rotating (ax, ay, az) -> (0, 0, 1)
    w = 1.0 + az
    x = ay
    y = -ax
    z = 0.0
    qn = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / qn, x / qn, y / qn, z / qn)


@dataclass(frozen=True)
class AHRSSample:
    t: float
    quaternion: tuple[float, float, float, float]
    up_body: tuple[float, float, float]
    linear_accel_body: tuple[float, float, float]
    linear_accel_mag: float
    a_z_world: float
    yaw_rate_rad_s: float
    tilt_rate_rad_s: float
    gyro_mag_rad_s: float
    pitch_deg: float
    roll_deg: float
    accel_trust: float


class MahonyAHRS:
    """Adaptive 6-DOF Mahony filter with dynamic linear-acceleration gating.

    Convention:
    - Android/phyphox accelerometer at rest reads reaction force pointing UP
      in world frame: a_body ~= g_ref * R(q)^T * e_z.
    - q = (w, x, y, z) maps body vectors to world frame: v_world = R(q) * v_body.
    """

    def __init__(self, kp=1.6, ki=0.05, gravity_ref=GRAVITY_STANDARD,
                 gyro_bias=(0.0, 0.0, 0.0), max_integral=0.15):
        self.kp = kp
        self.ki = ki
        self.gravity_ref = gravity_ref
        self.gyro_bias = tuple(float(v) for v in gyro_bias)
        self.max_integral = max_integral
        self.q = (1.0, 0.0, 0.0, 0.0)
        self.integral_err = [0.0, 0.0, 0.0]
        self.initialized = False
        self.last_t = None

    def reset(self, gravity_ref=None, gyro_bias=None, initial_accel=None):
        if gravity_ref is not None and 7.0 <= gravity_ref <= 12.5:
            self.gravity_ref = float(gravity_ref)
        if gyro_bias is not None:
            self.gyro_bias = tuple(float(v) for v in gyro_bias)
        self.integral_err = [0.0, 0.0, 0.0]
        self.last_t = None
        if initial_accel is not None and vec_norm(initial_accel) > 1e-3:
            self.q = quat_from_up_vector(initial_accel)
            self.initialized = True
        else:
            self.q = (1.0, 0.0, 0.0, 0.0)
            self.initialized = False

    def up_vector(self):
        """Estimated world +Z (up) unit vector expressed in body frame: R(q)^T e_z."""
        w, x, y, z = self.q
        return (
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        )

    def _accel_weight(self, accel_norm):
        """Down-weight accelerometer correction during strong linear acceleration."""
        if accel_norm < 1e-6:
            return 0.0
        rel_dev = abs(accel_norm - self.gravity_ref) / self.gravity_ref
        if rel_dev <= 0.08:
            return 1.0
        if rel_dev >= 0.35:
            return 0.0
        # Smooth cosine roll-off between 8% and 35% gravity deviation
        u = (rel_dev - 0.08) / (0.35 - 0.08)
        return 0.5 * (1.0 + math.cos(math.pi * u))

    def update(self, t, accel, gyro, dt=None):
        """Process one synchronized IMU sample (accel in m/s^2, gyro in rad/s)."""
        ax, ay, az = float(accel[0]), float(accel[1]), float(accel[2])
        gx = float(gyro[0]) - self.gyro_bias[0]
        gy = float(gyro[1]) - self.gyro_bias[1]
        gz = float(gyro[2]) - self.gyro_bias[2]

        a_norm = math.sqrt(ax * ax + ay * ay + az * az)

        if not self.initialized:
            if 5.0 <= a_norm <= 15.0:
                self.q = quat_from_up_vector((ax, ay, az))
                self.initialized = True
            self.last_t = t
            return self._build_sample(t, (ax, ay, az), (gx, gy, gz), 1.0)

        if dt is None:
            dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t

        # Guard against duplicate or pathological timestamps
        if dt <= 0.0:
            return self._build_sample(t, (ax, ay, az), (gx, gy, gz), self._accel_weight(a_norm))
        if dt > 0.5:
            # Large gap: re-align cleanly if near 1g, else cap step
            if 0.85 * self.gravity_ref <= a_norm <= 1.15 * self.gravity_ref:
                self.q = quat_from_up_vector((ax, ay, az))
                self.integral_err = [0.0, 0.0, 0.0]
            return self._build_sample(t, (ax, ay, az), (gx, gy, gz), self._accel_weight(a_norm))

        trust = self._accel_weight(a_norm)
        wx, wy, wz = gx, gy, gz

        if trust > 0.0 and a_norm > 1e-6:
            inv_a = 1.0 / a_norm
            am = (ax * inv_a, ay * inv_a, az * inv_a)
            up = self.up_vector()
            ex, ey, ez = vec_cross(am, up)

            if self.ki > 0.0 and trust > 0.5:
                lim = self.max_integral
                self.integral_err[0] = max(-lim, min(lim, self.integral_err[0] + self.ki * trust * ex * dt))
                self.integral_err[1] = max(-lim, min(lim, self.integral_err[1] + self.ki * trust * ey * dt))
                self.integral_err[2] = max(-lim, min(lim, self.integral_err[2] + self.ki * trust * ez * dt))

            kp_eff = self.kp * trust
            wx += kp_eff * ex + self.integral_err[0]
            wy += kp_eff * ey + self.integral_err[1]
            wz += kp_eff * ez + self.integral_err[2]

        # Exact exponential-map / midpoint-accurate quaternion integration for small dt
        w, x, y, z = self.q
        omega_norm = math.sqrt(wx * wx + wy * wy + wz * wz)
        half_theta = 0.5 * omega_norm * dt
        if half_theta > 1e-8:
            c = math.cos(half_theta)
            s = math.sin(half_theta) / omega_norm
            dqw, dqx, dqy, dqz = c, wx * s, wy * s, wz * s
            nw = w * dqw - x * dqx - y * dqy - z * dqz
            nx = w * dqx + x * dqw + y * dqz - z * dqy
            ny = w * dqy - x * dqz + y * dqw + z * dqx
            nz = w * dqz + x * dqy - y * dqx + z * dqw
            qn = math.sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
            if qn > 1e-12:
                self.q = (nw / qn, nx / qn, ny / qn, nz / qn)

        return self._build_sample(t, (ax, ay, az), (gx, gy, gz), trust)

    def _build_sample(self, t, accel, gyro_corr, trust):
        up = self.up_vector()
        ax, ay, az = accel
        ux, uy, uz = up
        g = self.gravity_ref
        lin = (ax - g * ux, ay - g * uy, az - g * uz)
        lin_mag = vec_norm(lin)
        a_z_world = (ax * ux + ay * uy + az * uz) - g

        gx, gy, gz = gyro_corr
        gyro_mag = math.sqrt(gx * gx + gy * gy + gz * gz)
        yaw_rate = gx * ux + gy * uy + gz * uz
        tilt_sq = max(0.0, gyro_mag * gyro_mag - yaw_rate * yaw_rate)
        tilt_rate = math.sqrt(tilt_sq)

        # Standard tilt Euler angles from gravity vector (for human-readable diagnostics)
        pitch_deg = math.degrees(math.atan2(-ux, math.sqrt(uy * uy + uz * uz)))
        roll_deg = math.degrees(math.atan2(uy, uz))

        return AHRSSample(
            t=t,
            quaternion=self.q,
            up_body=up,
            linear_accel_body=lin,
            linear_accel_mag=lin_mag,
            a_z_world=a_z_world,
            yaw_rate_rad_s=yaw_rate,
            tilt_rate_rad_s=tilt_rate,
            gyro_mag_rad_s=gyro_mag,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            accel_trust=trust,
        )
