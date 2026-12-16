"""Mounting-invariant physical feature extraction for helmet wear detection.

Supports two operating modes seamlessly:
1. High-rate raw mode (50 Hz / 25 Hz raw accel/gyro/pressure arrays):
   Runs continuous 6-DOF Mahony AHRS + 3-state Vertical Kalman Filter,
   computing gravity-separated linear acceleration, world-vertical step cadence,
   tilt stability, yaw-vs-tilt decomposition, and stillness score.
2. Legacy summary fallback mode (replaying old summary-only JSONLs):
   Extracts compatible features from pre-aggregated 1-second metrics and
   drives the Kalman filter with barometer + ZUPT so old vs. new algorithms
   can still be benchmarked side-by-side on historical logs.
"""
from collections import deque
from dataclasses import dataclass
import math
from statistics import median

from ahrs import GRAVITY_STANDARD, angle_between_deg, vec_norm


def clamp01(value):
    return 0.0 if value <= 0.0 else 1.0 if value >= 1.0 else value


def soft_score(value, low, high):
    """Smooth ramp from 0 at <= low to 1 at >= high (or reversed if low > high)."""
    if low == high:
        return 1.0 if value >= high else 0.0
    return clamp01((value - low) / (high - low))


def step_frequency_from_az(trace):
    """Estimate walking step cadence (Hz) from world-frame vertical linear accel."""
    if len(trace) < 8:
        return 0.0
    peaks = []
    for left, (stamp, val), right in zip(trace, trace[1:], trace[2:]):
        if val < 0.75 or val <= left[1] or val < right[1]:
            continue
        if peaks and stamp - peaks[-1][0] < 0.28:
            if val > peaks[-1][1]:
                peaks[-1] = (stamp, val)
        else:
            peaks.append((stamp, val))
    if len(peaks) < 4 or trace[-1][0] - peaks[-1][0] > 0.95:
        return 0.0
    periods = [b[0] - a[0] for a, b in zip(peaks[-4:], peaks[-3:])]
    period = median(periods)
    if not 0.30 <= period <= 1.15:
        return 0.0
    if any(abs(p - period) > 0.28 * period for p in periods):
        return 0.0
    return 1.0 / period


@dataclass(frozen=True)
class CalibrationBaseline:
    reference_pressure_hpa: float
    gravity_ref_m_s2: float
    gyro_bias_rad_s: tuple[float, float, float]
    table_accel_limit_m_s2: float
    table_gyro_limit_rad_s: float
    table_axis_limit_m_s2: float | None
    baro_noise_std_m: float
    initial_up_body: tuple[float, float, float] | None


@dataclass(frozen=True)
class FrameFeatures:
    t: float
    dt: float
    raw_mode: bool
    height_m: float
    baro_height_m: float
    velocity_m_s: float
    height_std_m: float
    up_body: tuple[float, float, float] | None
    pitch_deg: float | None
    roll_deg: float | None
    linear_accel_rms_m_s2: float
    gyro_rms_rad_s: float
    accel_axis_variation_m_s2: float | None
    gyro_peak_rad_s: float
    tilt_rate_peak_rad_s: float
    yaw_rate_peak_rad_s: float
    yaw_ratio: float
    linear_jerk_peak_m_s3: float
    jerk_at_tilt_m_s3: float
    tilt_stability_deg: float
    step_hz: float
    stillness_score: float
    carry_swing_score: float
    quiet: bool


class FeatureExtractor:
    """Maintains rolling high-rate traces for step cadence and window statistics."""

    def __init__(self, window_s=1.0, step_window_s=3.5):
        self.window_s = float(window_s)
        self.step_window_s = float(step_window_s)
        self.reset()

    def reset(self):
        self.ahrs_window = deque(maxlen=512)
        self.az_trace = deque(maxlen=512)
        self.prev_lin_accel = None
        self.prev_lin_t = None
        self.jerk_window = deque(maxlen=512)

    def ingest_ahrs_sample(self, ahrs_sample):
        """Record one AHRS sample into rolling feature buffers."""
        t = ahrs_sample.t
        if self.ahrs_window and t < self.ahrs_window[-1].t:
            self.reset()

        self.ahrs_window.append(ahrs_sample)
        while self.ahrs_window and t - self.ahrs_window[0].t > self.window_s:
            self.ahrs_window.popleft()

        if self.az_trace and t - self.az_trace[-1][0] > 0.25:
            self.az_trace.clear()
        self.az_trace.append((t, ahrs_sample.a_z_world))
        while self.az_trace and t - self.az_trace[0][0] > self.step_window_s:
            self.az_trace.popleft()

        if self.prev_lin_accel is not None and self.prev_lin_t is not None:
            dt = t - self.prev_lin_t
            if 0.004 <= dt <= 0.15:
                jerk = math.dist(self.prev_lin_accel, ahrs_sample.linear_accel_body) / dt
                self.jerk_window.append((0.5 * (t + self.prev_lin_t), jerk))
        self.prev_lin_accel = ahrs_sample.linear_accel_body
        self.prev_lin_t = t
        while self.jerk_window and t - self.jerk_window[0][0] > self.window_s:
            self.jerk_window.popleft()

    @staticmethod
    def compute_stillness(linear_rms, gyro_rms, axis_var, tilt_rate_peak, baseline):
        """Return continuous stillness score in [0, 1] calibrated to surface noise floor."""
        if baseline is None:
            return 0.0
        # 1.0 when at or below calibrated table baseline; drops smoothly to 0 above ~4x limit
        g_lim = max(0.004, baseline.table_gyro_limit_rad_s)
        a_lim = max(0.03, baseline.table_accel_limit_m_s2)

        g_score = soft_score(gyro_rms, g_lim * 4.5, g_lim * 1.15)
        a_score = soft_score(linear_rms, a_lim * 4.0, a_lim * 1.2)
        t_score = soft_score(tilt_rate_peak, max(0.08, g_lim * 6.0), max(0.02, g_lim * 2.0))

        scores = [g_score, a_score, t_score]
        if axis_var is not None and baseline.table_axis_limit_m_s2 is not None:
            v_lim = max(0.025, baseline.table_axis_limit_m_s2)
            v_score = soft_score(axis_var, v_lim * 4.0, v_lim * 1.2)
            scores.append(v_score)

        # Stillness requires ALL axes/sensors to be simultaneously quiet (geometric/min blend)
        avg = sum(scores) / len(scores)
        worst = min(scores)
        return clamp01(0.65 * worst + 0.35 * avg)

    def extract_from_raw(self, t, dt, vert_state, baseline, config, fallback_sample=None):
        """Build FrameFeatures from the rolling AHRS window + VerticalKalmanFilter."""
        win = list(self.ahrs_window)
        if not win:
            return self.extract_from_summary(fallback_sample or {}, t, dt, vert_state, baseline, config)

        n = len(win)
        lin_rms = math.sqrt(sum(s.linear_accel_mag ** 2 for s in win) / n)
        gyro_rms = math.sqrt(sum(s.gyro_mag_rad_s ** 2 for s in win) / n)
        gyro_peak = max(s.gyro_mag_rad_s for s in win)

        # Compute axis variation of gravity-included equivalent or linear accel
        lin_vecs = [s.linear_accel_body for s in win]
        mean_lin = [sum(c) / n for c in zip(*lin_vecs)]
        axis_var = math.sqrt(sum(math.dist(v, mean_lin) ** 2 for v in lin_vecs) / n)
        if fallback_sample and fallback_sample.get('accel_axis_variation_m_s2') is not None:
            # Blend in raw accel axis variation (captures gentle gravity-direction drift too)
            axis_var = max(axis_var, float(fallback_sample['accel_axis_variation_m_s2']))

        peak_sample = max(win, key=lambda s: s.tilt_rate_rad_s)
        tilt_rate_peak = peak_sample.tilt_rate_rad_s
        yaw_rate_peak = max(abs(s.yaw_rate_rad_s) for s in win)
        denom = yaw_rate_peak + tilt_rate_peak
        yaw_ratio = (yaw_rate_peak / denom) if denom > 0.15 else 0.0

        jerks = list(self.jerk_window)
        linear_jerk_peak = max((v for _, v in jerks), default=0.0)
        nearby_jerks = [v for stamp, v in jerks if abs(stamp - peak_sample.t) <= 0.15]
        jerk_at_tilt = max(nearby_jerks, default=linear_jerk_peak)

        latest = win[-1]
        up_vectors = [s.up_body for s in win]
        mean_up_raw = [sum(c) / n for c in zip(*up_vectors)]
        mean_up_norm = vec_norm(mean_up_raw)
        mean_up = (
            (mean_up_raw[0] / mean_up_norm, mean_up_raw[1] / mean_up_norm, mean_up_raw[2] / mean_up_norm)
            if mean_up_norm > 1e-6 else latest.up_body
        )
        angles_from_mean = [angle_between_deg(u, mean_up) or 0.0 for u in up_vectors]
        tilt_stability_deg = math.sqrt(sum(a * a for a in angles_from_mean) / n)

        step_hz = step_frequency_from_az(list(self.az_trace))
        if step_hz == 0.0 and fallback_sample and fallback_sample.get('step_hz', 0.0) > 0:
            step_hz = float(fallback_sample['step_hz'])

        stillness = self.compute_stillness(lin_rms, gyro_rms, axis_var, tilt_rate_peak, baseline)

        # Hand-carrying swing signature: elevated roll/pitch oscillation & tipping relative to head wear
        swing_tilt = soft_score(tilt_stability_deg, 8.0, 22.0)
        swing_rate = soft_score(tilt_rate_peak, 0.7, 2.2) * (1.0 - soft_score(yaw_ratio, 0.55, 0.80))
        carry_swing = clamp01(0.6 * swing_tilt + 0.4 * swing_rate)

        quiet = (lin_rms <= config.accel_quiet_rms_m_s2
                 and gyro_rms <= config.gyro_quiet_rms_rad_s
                 and tilt_stability_deg <= config.quiet_tilt_stability_deg)

        return FrameFeatures(
            t=t,
            dt=dt,
            raw_mode=True,
            height_m=vert_state.height_m,
            baro_height_m=vert_state.baro_raw_height_m if vert_state.baro_raw_height_m is not None else vert_state.height_m,
            velocity_m_s=vert_state.velocity_m_s,
            height_std_m=vert_state.height_std_m,
            up_body=latest.up_body,
            pitch_deg=latest.pitch_deg,
            roll_deg=latest.roll_deg,
            linear_accel_rms_m_s2=lin_rms,
            gyro_rms_rad_s=gyro_rms,
            accel_axis_variation_m_s2=axis_var,
            gyro_peak_rad_s=gyro_peak,
            tilt_rate_peak_rad_s=tilt_rate_peak,
            yaw_rate_peak_rad_s=yaw_rate_peak,
            yaw_ratio=yaw_ratio,
            linear_jerk_peak_m_s3=linear_jerk_peak,
            jerk_at_tilt_m_s3=jerk_at_tilt,
            tilt_stability_deg=tilt_stability_deg,
            step_hz=step_hz,
            stillness_score=stillness,
            carry_swing_score=carry_swing,
            quiet=quiet,
        )

    def extract_from_summary(self, sample, t, dt, vert_state, baseline, config):
        """Legacy summary-only extraction (allows replaying v1 JSONLs in v2)."""
        a_rms = float(sample.get('accel_rms_m_s2', 0.0))
        g_rms = float(sample.get('gyro_rms_rad_s', 0.0))
        axis_var = sample.get('accel_axis_variation_m_s2')
        if axis_var is not None:
            axis_var = float(axis_var)

        gyro_peak = float(sample.get('gyro_peak_rad_s', g_rms))
        tilt_rate_peak = sample.get('tilt_rate_peak_rad_s')
        if tilt_rate_peak is None:
            tilt_rate_peak = gyro_peak
            yaw_rate_peak = 0.0
            yaw_ratio = 0.0
        else:
            tilt_rate_peak = float(tilt_rate_peak)
            yaw_sq = max(0.0, gyro_peak * gyro_peak - tilt_rate_peak * tilt_rate_peak)
            yaw_rate_peak = math.sqrt(yaw_sq)
            denom = yaw_rate_peak + tilt_rate_peak
            yaw_ratio = (yaw_rate_peak / denom) if denom > 0.15 else 0.0

        jerk_peak = float(sample.get('jerk_peak_m_s3', 0.0))
        jerk_at_tilt = float(sample.get('jerk_at_tilt_m_s3', jerk_peak))

        up_body = None
        pitch_deg = None
        roll_deg = None
        vec = sample.get('accel_mean_m_s2')
        if isinstance(vec, (list, tuple)) and len(vec) == 3:
            norm = vec_norm(vec)
            if 7.0 <= norm <= 12.5:
                ux, uy, uz = vec[0] / norm, vec[1] / norm, vec[2] / norm
                up_body = (ux, uy, uz)
                pitch_deg = math.degrees(math.atan2(-ux, math.sqrt(uy * uy + uz * uz)))
                roll_deg = math.degrees(math.atan2(uy, uz))

        # Approximate tilt stability from axis variation when raw stream is absent
        tilt_stability_deg = (
            math.degrees(math.asin(min(1.0, (axis_var or 0.0) / GRAVITY_STANDARD)))
            if axis_var is not None else 0.0
        )
        stillness = self.compute_stillness(a_rms, g_rms, axis_var, tilt_rate_peak, baseline)
        swing_tilt = soft_score(tilt_stability_deg, 8.0, 22.0)
        swing_rate = soft_score(tilt_rate_peak, 0.7, 2.2) * (1.0 - soft_score(yaw_ratio, 0.55, 0.80))
        carry_swing = clamp01(0.6 * swing_tilt + 0.4 * swing_rate)

        quiet = (a_rms <= config.accel_quiet_rms_m_s2
                 and g_rms <= config.gyro_quiet_rms_rad_s)

        return FrameFeatures(
            t=t,
            dt=dt,
            raw_mode=False,
            height_m=vert_state.height_m,
            baro_height_m=vert_state.baro_raw_height_m if vert_state.baro_raw_height_m is not None else vert_state.height_m,
            velocity_m_s=vert_state.velocity_m_s,
            height_std_m=vert_state.height_std_m,
            up_body=up_body,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            linear_accel_rms_m_s2=a_rms,
            gyro_rms_rad_s=g_rms,
            accel_axis_variation_m_s2=axis_var,
            gyro_peak_rad_s=gyro_peak,
            tilt_rate_peak_rad_s=tilt_rate_peak,
            yaw_rate_peak_rad_s=yaw_rate_peak,
            yaw_ratio=yaw_ratio,
            linear_jerk_peak_m_s3=jerk_peak,
            jerk_at_tilt_m_s3=jerk_at_tilt,
            tilt_stability_deg=tilt_stability_deg,
            step_hz=float(sample.get('step_hz', 0.0)),
            stillness_score=stillness,
            carry_swing_score=carry_swing,
            quiet=quiet,
        )
