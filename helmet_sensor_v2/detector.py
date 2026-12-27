"""End-to-end v2 helmet wear detector orchestrating calibration, AHRS, Kalman & FSM."""
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
import math
from statistics import median

from ahrs import GRAVITY_STANDARD, MahonyAHRS, vec_norm
from features import CalibrationBaseline, FeatureExtractor
from fsm_v2 import EvidenceFSM, Phase
from vertical_filter import VerticalKalmanFilter, baro_relative_height


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def percentile(values, q):
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def robust_limit(values, margin, ceiling):
    center = median(values)
    mad = median(abs(v - center) for v in values)
    return min(ceiling, center + max(margin, 4.0 * mad))


@dataclass(frozen=True)
class ConfigV2:
    calibration_s: float = 5.0
    max_gap_s: float = 1.5
    feature_window_s: float = 1.0
    # Calibration stillness gates
    accel_quiet_rms_m_s2: float = 0.8
    gyro_quiet_rms_rad_s: float = 0.35
    quiet_tilt_stability_deg: float = 12.0
    max_calibration_height_spread_m: float = 0.35
    table_accel_margin_m_s2: float = 0.03
    table_gyro_margin_rad_s: float = 0.004
    # AHRS & Kalman tuning
    ahrs_kp: float = 1.6
    ahrs_ki: float = 0.04
    kalman_accel_var: float = 0.40
    kalman_bias_var: float = 0.002
    kalman_zupt_var: float = 0.008
    baro_drift_tau_s: float = 45.0
    # Wear / removal / stillness thresholds (balanced mode)
    raised_height_m: float = 0.55
    confirm_worn_s: float = 1.0
    alert_after_s: float = 2.0
    fast_removal_min_s: float = 1.4
    settle_confirm_s: float = 0.85
    high_shelf_still_delay_s: float = 2.0
    require_worn_before_alert: bool = True
    gesture_window_s: float = 3.0
    removal_drop_m: float = 0.35
    removal_gyro_rad_s: float = 1.35
    removal_variation_m_s2: float = 2.2
    removal_tilt_deg: float = 50.0
    gentle_removal_tilt_deg: float = 55.0
    inversion_tilt_deg: float = 95.0
    removal_tilt_peak_rad_s: float = 2.0
    removal_jerk_m_s3: float = 16.0
    removal_lift_m: float = 0.10
    rewear_tilt_deg: float = 38.0
    rewear_height_tol_m: float = 0.26
    yaw_veto_ratio: float = 0.62
    stillness_high: float = 0.80
    stillness_mid: float = 0.55

    def __post_init__(self):
        positive_fields = (
            'calibration_s', 'max_gap_s', 'feature_window_s',
            'accel_quiet_rms_m_s2', 'gyro_quiet_rms_rad_s', 'quiet_tilt_stability_deg',
            'max_calibration_height_spread_m', 'table_accel_margin_m_s2', 'table_gyro_margin_rad_s',
            'ahrs_kp', 'kalman_accel_var', 'kalman_bias_var', 'kalman_zupt_var', 'baro_drift_tau_s',
            'raised_height_m', 'confirm_worn_s', 'alert_after_s', 'fast_removal_min_s',
            'settle_confirm_s', 'high_shelf_still_delay_s', 'gesture_window_s',
            'removal_drop_m', 'removal_gyro_rad_s', 'removal_variation_m_s2',
            'removal_tilt_deg', 'gentle_removal_tilt_deg', 'inversion_tilt_deg',
            'removal_tilt_peak_rad_s', 'removal_jerk_m_s3', 'removal_lift_m',
            'rewear_tilt_deg', 'rewear_height_tol_m',
        )
        for key in positive_fields:
            val = getattr(self, key)
            if not finite(val) or val <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not isinstance(self.require_worn_before_alert, bool):
            raise ValueError('require_worn_before_alert must be boolean')
        if not 0.0 <= self.ahrs_ki <= 2.0:
            raise ValueError('ahrs_ki must be in [0, 2]')
        if not 0.0 < self.stillness_mid < self.stillness_high <= 1.0:
            raise ValueError('0 < stillness_mid < stillness_high <= 1 required')
        if not 0.0 < self.yaw_veto_ratio < 1.0:
            raise ValueError('yaw_veto_ratio must be in (0, 1)')


def _interpolate_gyro(gyro_list, target_t):
    """Linearly interpolate (t, gx, gy, gz) at target_t."""
    if not gyro_list:
        return (0.0, 0.0, 0.0)
    times = [row[0] for row in gyro_list]
    idx = bisect_left(times, target_t)
    if idx <= 0:
        return tuple(gyro_list[0][1:4])
    if idx >= len(gyro_list):
        return tuple(gyro_list[-1][1:4])
    t0, gx0, gy0, gz0 = gyro_list[idx - 1]
    t1, gx1, gy1, gz1 = gyro_list[idx]
    if t1 <= t0:
        return (gx1, gy1, gz1)
    u = (target_t - t0) / (t1 - t0)
    return (gx0 + u * (gx1 - gx0), gy0 + u * (gy1 - gy0), gz0 + u * (gz1 - gz0))


def _valid_raw_rows(rows, width):
    if not isinstance(rows, list) or not rows:
        return None
    cleaned = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != width:
            return None
        if not all(finite(v) for v in row):
            return None
        cleaned.append(tuple(float(v) for v in row))
    return cleaned


class HelmetDetectorV2:
    """Physics-based 3D AHRS + Vertical Kalman + Evidence FSM helmet detector."""

    def __init__(self, config=None, calibrate_off_head=False):
        self.config = config or ConfigV2()
        self.calibration_authorized = calibrate_off_head
        self.session = None
        self.baseline = None
        self.last_t = None
        self.last_baro_t = None
        self.last_now = None
        self.last_accepted_now = None
        self.last_raw_accel_t = None
        self.last_raw_pressure_t = None

        self.cal_frames = deque(maxlen=4096)
        self.cal_raw_accel = deque(maxlen=4096)
        self.cal_raw_gyro = deque(maxlen=4096)

        self.ahrs = MahonyAHRS(kp=self.config.ahrs_kp, ki=self.config.ahrs_ki)
        self.vfilter = VerticalKalmanFilter(
            accel_process_var=self.config.kalman_accel_var,
            bias_process_var=self.config.kalman_bias_var,
            zupt_var=self.config.kalman_zupt_var,
        )
        self.extractor = FeatureExtractor(window_s=self.config.feature_window_s)
        self.fsm = EvidenceFSM(self.config)

    def _break_continuity(self):
        self.fsm.interrupt()
        self.extractor.reset()
        self.cal_frames.clear()
        self.cal_raw_accel.clear()
        self.cal_raw_gyro.clear()
        self.last_raw_accel_t = None
        self.last_raw_pressure_t = None
        self.ahrs.last_t = None
        self.vfilter.last_t = None

    def _invalidate_calibration(self):
        self._break_continuity()
        self.fsm.reset()
        self.baseline = None
        self.calibration_authorized = False
        self.ahrs.reset()
        self.vfilter.reset()

    def update(self, sample, now):
        previous = self.fsm.phase
        out = self._process(sample, now)
        out.update(
            fsm_state=self.fsm.phase.value,
            fsm_previous=previous.value if previous != self.fsm.phase else None,
            armed=self.fsm.armed,
            event_id=self.fsm.event_id,
            calibrated=self.baseline is not None,
        )
        return out

    def _process(self, sample, now):
        out = {
            'state': 'unknown',
            'reason': 'missing_or_stale_sensor',
            'should_notify': False,
            'relative_height_m': None,
            'duration_s': 0.0,
            'classification_kind': 'sensor_ahrs_kalman_fsm_v2',
            'activity': 'unknown',
            'usage': 'unknown',
        }
        if not finite(now):
            self._break_continuity()
            out['reason'] = 'invalid_local_time'
            return out
        if self.last_now is not None and (now < self.last_now or now - self.last_now > self.config.max_gap_s):
            self._break_continuity()
        self.last_now = now
        if self.last_accepted_now is not None and now - self.last_accepted_now > self.config.max_gap_s:
            self._break_continuity()
        if not isinstance(sample, dict):
            self._break_continuity()
            return out

        session = sample.get('session')
        if not isinstance(session, str) or not session:
            self._break_continuity()
            out['reason'] = 'missing_session'
            return out
        if self.session != session:
            if self.session is not None:
                self._invalidate_calibration()
            self.session = session
            self.last_t = None
            self.last_baro_t = None
            self.last_accepted_now = None
        if sample.get('fresh') is not True:
            self._break_continuity()
            return out

        t = sample.get('t')
        p = sample.get('pressure_hpa')
        a = sample.get('accel_rms_m_s2')
        g = sample.get('gyro_rms_rad_s')
        variation = sample.get('accel_axis_variation_m_s2')
        vector = sample.get('accel_mean_m_s2')
        steps = sample.get('step_hz', 0.0)

        if (not all(finite(v) for v in (t, p, a, g)) or t < 0 or not 300 <= p <= 1100
                or not 0 <= a <= 2000 or not 0 <= g <= 1000
                or not finite(steps) or not 0 <= steps <= 10
                or (variation is not None and (not finite(variation) or variation < 0))
                or (vector is not None and (not isinstance(vector, (list, tuple)) or len(vector) != 3
                                            or not all(finite(v) and abs(v) <= 2000 for v in vector)))):
            self._break_continuity()
            out['reason'] = 'invalid_sensor_values'
            return out

        raw_accel = _valid_raw_rows(sample.get('raw_accel'), 4)
        raw_gyro = _valid_raw_rows(sample.get('raw_gyro'), 4)
        raw_pressure = _valid_raw_rows(sample.get('raw_pressure'), 2)
        has_raw = raw_accel is not None and raw_gyro is not None

        # Track barometer clock and overall sensor clock separately:
        # 50 Hz accel_time is routinely 0.05-0.25 s ahead of 5 Hz pressure_time.
        if self.last_baro_t is not None and t < self.last_baro_t:
            self._invalidate_calibration()
            self.last_t = None
            self.last_baro_t = None
            out['reason'] = 'clock_reset_restart_and_recalibrate'
            return out

        eff_t = max(t, raw_accel[-1][0]) if has_raw else t
        if sample.get('raw_accel') == []:
            # A gyro/barometer-only update still carries the last accelerometer
            # time. Match the precision of the client's incremental raw rows.
            stamps = sample.get('sensor_times_s')
            if isinstance(stamps, dict) and finite(stamps.get('accel')):
                eff_t = max(t, round(stamps['accel'], 5))
        if self.last_t is not None and eff_t < self.last_t:
            self._invalidate_calibration()
            self.last_t = None
            self.last_baro_t = None
            out['reason'] = 'clock_reset_restart_and_recalibrate'
            return out
        if self.last_t is not None and eff_t == self.last_t:
            self.last_baro_t = t  # Pressure can advance while the IMU clock stands still.
            out['reason'] = 'duplicate_sample_waiting_for_new_data'
            return out

        dt = 0.25 if self.last_t is None else eff_t - self.last_t
        if self.last_t is not None and dt > self.config.max_gap_s:
            self._break_continuity()
            dt = 0.25
        self.last_baro_t = t
        self.last_t = eff_t
        self.last_accepted_now = now

        quiet = a <= self.config.accel_quiet_rms_m_s2 and g <= self.config.gyro_quiet_rms_rad_s
        out.update(accel_rms_m_s2=round(a, 4), gyro_rms_rad_s=round(g, 4), motion_quiet=quiet)
        if variation is not None:
            out['accel_axis_variation_m_s2'] = round(variation, 4)

        # ---- Phase 1: Off-head Stationary Calibration ----
        if self.baseline is None:
            return self._calibrate(sample, eff_t, p, a, g, variation, vector, raw_accel, raw_gyro, quiet, out)

        # ---- Phase 2: High-rate AHRS + Vertical Kalman Fusion ----
        baro_accepted = True
        if has_raw:
            baro_accepted = self._ingest_raw_chunk(raw_accel, raw_gyro, raw_pressure, eff_t, p)
            vert_state = self.vfilter.state(baro_accepted=baro_accepted)
            feat = self.extractor.extract_from_raw(eff_t, dt, vert_state, self.baseline, self.config, sample)
        else:
            # Summary-only fallback (e.g. replaying v1 JSONLs)
            baro_h = baro_relative_height(p, self.baseline.reference_pressure_hpa)
            baro_accepted = self.vfilter.update_barometer(eff_t, baro_h)
            vert_state = self.vfilter.state(baro_accepted=baro_accepted)
            feat = self.extractor.extract_from_summary(sample, eff_t, dt, vert_state, self.baseline, self.config)

        # Apply Zero-Velocity Update (ZUPT) when IMU confirms stillness
        if feat.stillness_score >= self.config.stillness_mid:
            self.vfilter.update_zupt(strength=feat.stillness_score)

        # Slow barometer drift absorption when resting dead-still on a stationary surface
        if (self.fsm.confirmed == Phase.STILL
                and feat.stillness_score >= self.config.stillness_high
                and abs(feat.velocity_m_s) < 0.08):
            drift = feat.baro_height_m - self.fsm.rest_height
            if abs(drift) < 0.25:
                step_drift = max(-0.015 * dt, min(0.015 * dt, drift * min(0.08, dt / self.config.baro_drift_tau_s)))
                self.fsm.rest_height += step_drift
                self.fsm.floor_offset += step_drift
                if self.fsm.worn_height is not None:
                    self.fsm.worn_height += step_drift

        # ---- Phase 3: Evidence-Accumulating FSM ----
        out['reference_pressure_hpa'] = round(self.baseline.reference_pressure_hpa, 4)
        self.fsm.step(feat, session, out)
        return out

    def _calibrate(self, sample, t, p, a, g, variation, vector, raw_accel, raw_gyro, quiet, out):
        if not self.calibration_authorized:
            self.fsm.phase = Phase.UNCALIBRATED
            out['reason'] = 'off_head_calibration_required'
            return out
        self.fsm.phase = Phase.CALIBRATING
        if not quiet:
            self.cal_frames.clear()
            self.cal_raw_accel.clear()
            self.cal_raw_gyro.clear()
            out['reason'] = 'calibration_waiting_for_stillness'
            return out

        self.cal_frames.append((t, p, a, g, variation, vector))
        if raw_accel:
            for row in raw_accel:
                if not self.cal_raw_accel or row[0] > self.cal_raw_accel[-1][0]:
                    self.cal_raw_accel.append(row)
        if raw_gyro:
            for row in raw_gyro:
                if not self.cal_raw_gyro or row[0] > self.cal_raw_gyro[-1][0]:
                    self.cal_raw_gyro.append(row)

        elapsed = t - self.cal_frames[0][0]
        out.update(reason='calibrating_off_head', calibration_progress_s=round(elapsed, 2))
        if elapsed < self.config.calibration_s or len(self.cal_frames) < 3:
            return out

        _, pressures, accels, gyros, variations, vectors = zip(*self.cal_frames)
        ref_p = median(pressures)
        heights = [baro_relative_height(v, ref_p) for v in pressures]
        if max(heights) - min(heights) > self.config.max_calibration_height_spread_m:
            self.cal_frames.clear()
            self.cal_raw_accel.clear()
            self.cal_raw_gyro.clear()
            out['reason'] = 'calibration_pressure_unstable'
            return out

        # Calibrate gyro static bias & local gravity magnitude from raw stream (or summary mean)
        if len(self.cal_raw_gyro) >= 10:
            bgx = median(r[1] for r in self.cal_raw_gyro)
            bgy = median(r[2] for r in self.cal_raw_gyro)
            bgz = median(r[3] for r in self.cal_raw_gyro)
            gyro_bias = (bgx, bgy, bgz)
        else:
            gyro_bias = (0.0, 0.0, 0.0)

        init_accel = None
        if len(self.cal_raw_accel) >= 10:
            ax_m = median(r[1] for r in self.cal_raw_accel)
            ay_m = median(r[2] for r in self.cal_raw_accel)
            az_m = median(r[3] for r in self.cal_raw_accel)
            init_accel = (ax_m, ay_m, az_m)
            g_ref = vec_norm(init_accel)
        else:
            valid_vecs = [v for v in vectors if v is not None]
            if valid_vecs:
                ax_m = median(v[0] for v in valid_vecs)
                ay_m = median(v[1] for v in valid_vecs)
                az_m = median(v[2] for v in valid_vecs)
                init_accel = (ax_m, ay_m, az_m)
                g_ref = vec_norm(init_accel)
            else:
                g_ref = GRAVITY_STANDARD
        if not 7.5 <= g_ref <= 12.0:
            g_ref = GRAVITY_STANDARD

        init_up = None
        if init_accel is not None and vec_norm(init_accel) > 1e-3:
            gn = vec_norm(init_accel)
            init_up = (init_accel[0] / gn, init_accel[1] / gn, init_accel[2] / gn)

        baro_mad = median(abs(h) for h in heights)
        baro_std = max(0.06, 1.4826 * baro_mad)

        valid_vars = [v for v in variations if v is not None]
        table_axis_limit = (
            percentile(valid_vars, 0.95) + self.config.table_accel_margin_m_s2
            if valid_vars else None
        )

        self.baseline = CalibrationBaseline(
            reference_pressure_hpa=ref_p,
            gravity_ref_m_s2=g_ref,
            gyro_bias_rad_s=gyro_bias,
            table_accel_limit_m_s2=robust_limit(accels, self.config.table_accel_margin_m_s2, self.config.accel_quiet_rms_m_s2),
            table_gyro_limit_rad_s=robust_limit(gyros, self.config.table_gyro_margin_rad_s, self.config.gyro_quiet_rms_rad_s),
            table_axis_limit_m_s2=table_axis_limit,
            baro_noise_std_m=baro_std,
            initial_up_body=init_up,
        )

        self.ahrs.reset(gravity_ref=g_ref, gyro_bias=gyro_bias, initial_accel=init_accel)
        self.vfilter.initialize(t, 0.0, baro_var=max(0.015, baro_std * baro_std))
        self.extractor.reset()
        self.calibration_authorized = False
        self.fsm.on_calibrated()
        self.cal_frames.clear()
        self.cal_raw_accel.clear()
        self.cal_raw_gyro.clear()

        out.update(
            reason='calibration_complete',
            reference_pressure_hpa=round(ref_p, 4),
            gravity_ref_m_s2=round(g_ref, 4),
            gyro_bias_rad_s=[round(v, 5) for v in gyro_bias],
            table_accel_limit_m_s2=round(self.baseline.table_accel_limit_m_s2, 4),
            table_gyro_limit_rad_s=round(self.baseline.table_gyro_limit_rad_s, 4),
            table_axis_limit_m_s2=None if table_axis_limit is None else round(table_axis_limit, 4),
            baro_noise_std_m=round(baro_std, 4),
        )
        return out

    def _ingest_raw_chunk(self, raw_accel, raw_gyro, raw_pressure, fallback_t, fallback_p):
        """Feed incremental new raw samples sequentially into AHRS and VerticalKalmanFilter."""
        new_accel = [r for r in raw_accel if self.last_raw_accel_t is None or r[0] > self.last_raw_accel_t]
        if not new_accel:
            new_accel = [raw_accel[-1]]

        # Merge barometer updates chronologically with IMU predictions
        baro_events = []
        if raw_pressure:
            for pt, pv in raw_pressure:
                if (self.last_raw_pressure_t is None or pt > self.last_raw_pressure_t) and 300 <= pv <= 1100:
                    baro_events.append((pt, pv))
        if not baro_events:
            if self.last_raw_pressure_t is None or fallback_t > self.last_raw_pressure_t:
                baro_events.append((fallback_t, fallback_p))

        baro_idx = 0
        baro_accepted = True
        ref_p = self.baseline.reference_pressure_hpa

        for row in new_accel:
            at, ax, ay, az = row
            gyro_xyz = _interpolate_gyro(raw_gyro, at)
            ahrs_s = self.ahrs.update(at, (ax, ay, az), gyro_xyz)
            self.extractor.ingest_ahrs_sample(ahrs_s)
            self.vfilter.predict(at, a_z_world=ahrs_s.a_z_world)
            self.last_raw_accel_t = at

            while baro_idx < len(baro_events) and baro_events[baro_idx][0] <= at:
                pt, pv = baro_events[baro_idx]
                baro_h = baro_relative_height(pv, ref_p)
                baro_accepted = self.vfilter.update_barometer(pt, baro_h)
                self.last_raw_pressure_t = pt
                baro_idx += 1

        while baro_idx < len(baro_events):
            pt, pv = baro_events[baro_idx]
            baro_h = baro_relative_height(pv, ref_p)
            baro_accepted = self.vfilter.update_barometer(pt, baro_h)
            self.last_raw_pressure_t = pt
            baro_idx += 1

        return baro_accepted
