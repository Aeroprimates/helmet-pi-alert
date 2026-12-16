"""Evidence-accumulating probabilistic / hysteresis FSM for helmet wear tracking.

Key improvements over v1:
1. Continuous belief tracking P(wearing, carrying, still) + smooth removal/rewear
   evidence accumulators instead of brittle single-frame binary gates.
2. Mounting-orientation invariant: anchors the upright gravity vector dynamically
   when entering wearing; works for bare-phone simulation or any helmet mount.
3. Surface-height invariant stillness: detects resting on ANY height table/shelf
   via calibrated IMU stillness noise floor rather than requiring exact calibration height.
4. Eliminates `unknown` flickering during walking, head-turns (yaw veto), crouching,
   and stair climbing while maintaining ~1.5-2.5s balanced removal detection.
5. Slow barometer drift tracking while calmly wearing or resting still.
"""
from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from statistics import median

from ahrs import angle_between_deg
from features import clamp01, soft_score


WORN = 'suspected_worn'
OFF = 'suspected_not_worn'


class Phase(str, Enum):
    UNCALIBRATED = 'uncalibrated'
    CALIBRATING = 'calibrating'
    WAITING_DATA = 'waiting_data'
    STILL = 'still'
    PUTTING_ON = 'putting_on'
    WEARING = 'wearing'
    REMOVING = 'removing'
    CARRYING = 'carrying'
    SETTLING = 'settling'
    CHECKING_OFF = 'checking_off'


@dataclass(frozen=True)
class HistoryPoint:
    t: float
    height: float
    velocity: float
    tilt_deg: float | None
    gyro_rms: float
    tilt_rate_peak: float
    yaw_ratio: float
    jerk_at_tilt: float
    stillness: float
    stepping: bool
    tipping_burst: bool
    tipping_turn: bool


def detect_stairs(history):
    """Require sustained walking cadence + distributed monotonic height change."""
    walking = [p for p in history if p.stepping and (p.tilt_deg is None or p.tilt_deg < 48.0)]
    if len(walking) < 4 or walking[-1].t - walking[0].t < 1.1:
        return None
    start, end = walking[0], walking[-1]
    change = end.height - start.height
    if abs(change) < 0.24:
        return None
    mid_t = 0.5 * (start.t + end.t)
    mid = min(walking, key=lambda p: abs(p.t - mid_t))
    progress = (mid.height - start.height) / change
    if not 0.15 <= progress <= 0.85:
        return None
    # Verify vertical velocity broadly matches direction
    avg_v = sum(p.velocity for p in walking) / len(walking)
    if change > 0 and avg_v < -0.10:
        return None
    if change < 0 and avg_v > 0.10:
        return None
    return 'stairs_up' if change > 0 else 'stairs_down'


class EvidenceFSM:
    def __init__(self, config):
        self.config = config
        self.event_count = 0
        self.reset()

    def reset(self):
        self.phase = Phase.UNCALIBRATED
        self.confirmed = Phase.UNCALIBRATED
        self.armed = not self.config.require_worn_before_alert
        self.event_id = None
        self.worn_height = None
        self.worn_up_ref = None
        self.floor_offset = 0.0
        self.carry_drop = None
        self.rest_height = 0.0
        self.history = deque(maxlen=256)
        self.beliefs = {'wearing': 0.0, 'carrying': 0.0, 'still': 1.0}
        self._clear_transient()

    def _clear_transient(self):
        self.history.clear()
        self.removal_score = 0.0
        self.removal_evidence = None
        self.removal_since = None
        self.rewear_score = 0.0
        self.rewear_since = None
        self.settle_elapsed = 0.0
        self.still_on_head_elapsed = 0.0
        self.check_off_elapsed = 0.0
        self.stairs_activity = None
        self.stairs_until = -1.0
        self.pickup_until = -1.0
        self.low_height_seen = None

    def interrupt(self):
        """On stream gap/pause, drop incomplete gestures while preserving confirmed state & alert latch."""
        self._clear_transient()
        if self.confirmed != Phase.UNCALIBRATED:
            self.phase = Phase.WAITING_DATA

    def on_calibrated(self):
        self._clear_transient()
        self.phase = self.confirmed = Phase.STILL
        self.rest_height = 0.0
        self.beliefs = {'wearing': 0.05, 'carrying': 0.05, 'still': 0.90}

    def _update_beliefs(self, obs_wear, obs_carry, obs_still, dt):
        """Exponentially blend state likelihoods into normalized beliefs."""
        alpha = clamp01(dt / 0.75)
        w = (1.0 - alpha) * self.beliefs['wearing'] + alpha * obs_wear
        c = (1.0 - alpha) * self.beliefs['carrying'] + alpha * obs_carry
        s = (1.0 - alpha) * self.beliefs['still'] + alpha * obs_still
        total = w + c + s
        if total <= 1e-9:
            self.beliefs = {'wearing': 0.34, 'carrying': 0.33, 'still': 0.33}
        else:
            self.beliefs = {'wearing': w / total, 'carrying': c / total, 'still': s / total}

    def _anchor_wearing(self, feat):
        self.worn_height = feat.height_m
        if feat.up_body is not None:
            self.worn_up_ref = feat.up_body
        self.armed = True
        self.event_id = None
        self.carry_drop = None
        self.removal_score = 0.0
        self.removal_evidence = None
        self.removal_since = None
        self.still_on_head_elapsed = 0.0
        self.rewear_score = 0.0
        self.rewear_since = None
        self.settle_elapsed = 0.0
        self.confirmed = Phase.WEARING
        self.phase = Phase.WEARING

    def _commit_off_head(self, target_phase, feat, session, out):
        if self.confirmed == Phase.WEARING and self.worn_height is not None:
            self.carry_drop = max(0.0, self.worn_height - feat.height_m)
        if target_phase == Phase.STILL:
            self.confirmed = Phase.STILL
            self.phase = Phase.STILL
            self.rest_height = feat.height_m
            self.low_height_seen = feat.height_m
            out['usage'] = 'still'
            out['activity'] = 'table'
            out['reason'] = 'surface_stillness_confirmed'
        elif target_phase == Phase.SETTLING:
            self.confirmed = Phase.CARRYING
            self.phase = Phase.SETTLING
            out['usage'] = 'unknown'
            out['activity'] = 'settling'
            out['reason'] = 'off_head_waiting_for_rest'
        else:
            self.confirmed = Phase.CARRYING
            self.phase = Phase.CARRYING
            if self.low_height_seen is None or feat.height_m < self.low_height_seen:
                self.low_height_seen = feat.height_m
            out['usage'] = 'carrying'
            out['activity'] = 'carrying'
            out['reason'] = 'removal_followed_by_carrying'

        out['state'] = OFF
        if not self.armed:
            out['reason'] = 'off_head_before_first_suspected_wear_no_alert'
        elif self.event_id is None:
            self.event_count += 1
            self.event_id = f"{session}:not-worn:{self.event_count}"
            out['should_notify'] = True
            out['reason'] = 'suspected_removal_confirmed'

    def _classify_point(self, feat, tilt_deg):
        mostly_yaw = feat.yaw_ratio >= self.config.yaw_veto_ratio and (tilt_deg is None or tilt_deg < 40.0)
        tipping_turn = (not mostly_yaw
                        and feat.gyro_rms_rad_s >= 0.42
                        and feat.tilt_rate_peak_rad_s >= 0.45)
        tipping_burst = (
            not mostly_yaw
            and (
                (feat.tilt_rate_peak_rad_s >= self.config.removal_tilt_peak_rad_s
                 and feat.jerk_at_tilt_m_s3 >= self.config.removal_jerk_m_s3
                 and (feat.accel_axis_variation_m_s2 is None or feat.accel_axis_variation_m_s2 >= 0.45))
                or (tipping_turn
                    and feat.gyro_rms_rad_s >= self.config.removal_gyro_rad_s
                    and (feat.accel_axis_variation_m_s2 or 0.0) >= self.config.removal_variation_m_s2
                    and feat.tilt_rate_peak_rad_s >= 0.75)
            )
        )
        return HistoryPoint(
            t=feat.t,
            height=feat.height_m,
            velocity=feat.velocity_m_s,
            tilt_deg=tilt_deg,
            gyro_rms=feat.gyro_rms_rad_s,
            tilt_rate_peak=feat.tilt_rate_peak_rad_s,
            yaw_ratio=feat.yaw_ratio,
            jerk_at_tilt=feat.jerk_at_tilt_m_s3,
            stillness=feat.stillness_score,
            stepping=feat.step_hz > 0.0,
            tipping_burst=tipping_burst,
            tipping_turn=tipping_turn,
        )

    def _handle_stairs(self, point, feat):
        # Immediately break out of stairs mode if a removal tilt/burst occurs
        if point.tipping_burst or (point.tilt_deg is not None and point.tilt_deg >= 45.0):
            self.stairs_activity = None
            self.stairs_until = -1.0
            return False

        if point.stepping:
            trend = detect_stairs(self.history)
            if trend is not None:
                self.stairs_activity = trend
                self.stairs_until = point.t + 0.6
        if self.stairs_activity is None:
            return False
        if point.t > self.stairs_until:
            self.stairs_activity = None
            self.stairs_until = -1.0
            return False

        # Abort immediately if vertical motion reverses sharply against stair direction
        if self.stairs_activity == 'stairs_up' and feat.velocity_m_s < -0.20:
            self.stairs_activity = None
            self.stairs_until = -1.0
            return False
        if self.stairs_activity == 'stairs_down' and feat.velocity_m_s > 0.20:
            self.stairs_activity = None
            self.stairs_until = -1.0
            return False

        # Cancel any transient removal accumulation during confirmed stair traversal
        self.removal_score = max(0.0, self.removal_score - 0.5)
        if self.removal_score < 0.1:
            self.removal_evidence = None
            self.removal_since = None

        if self.worn_height is not None and point.stepping:
            if self.confirmed == Phase.WEARING:
                delta = feat.height_m - self.worn_height
                if ((self.stairs_activity == 'stairs_up' and delta > 0.0)
                        or (self.stairs_activity == 'stairs_down' and delta < 0.0)):
                    self.floor_offset += delta
                    self.worn_height = feat.height_m
            elif self.confirmed == Phase.CARRYING and self.carry_drop is not None:
                new_head = feat.height_m + self.carry_drop
                delta = new_head - self.worn_height
                if ((self.stairs_activity == 'stairs_up' and delta > 0.0)
                        or (self.stairs_activity == 'stairs_down' and delta < 0.0)):
                    self.floor_offset += delta
                    self.worn_height = new_head
        return True

    def _removal_cue(self, point, feat, drop):
        """Inspect recent history + current frame for removal evidence.

        Returns (evidence_label, accumulation_rate_per_s) or (None, 0.0).
        Rate=0.60 confirms in ~1.67s; Rate=0.45 confirms in ~2.2s.
        """
        cfg = self.config
        tilt = point.tilt_deg
        near_head = [p for p in self.history if p.height >= self.worn_height - 0.22]

        # 1. Strong inversion (helmet upside-down or sideways > 95 deg)
        if tilt is not None and tilt >= cfg.inversion_tilt_deg:
            if any(p.tipping_burst or p.tipping_turn for p in near_head) or drop >= 0.15:
                return ('inversion', 0.65)
            return ('inversion', 0.52)

        # 2. Placed dead-still on ANY surface (table, desk, shelf)
        if feat.stillness_score >= cfg.stillness_high:
            if drop >= 0.20 or (tilt is not None and tilt >= 35.0):
                return ('surface_rest', 0.62)
            # Even at head height & upright, sustained dead-still sensor noise floor
            # indicates a shelf/table rather than a living human head.
            if self.still_on_head_elapsed >= cfg.high_shelf_still_delay_s:
                return ('surface_stillness', 0.55)

        # 3. Active gesture near head followed by height drop
        if drop >= cfg.removal_drop_m * 0.80:
            has_burst = any(p.tipping_burst and p.height - point.height >= cfg.removal_drop_m * 0.70
                            for p in near_head)
            if has_burst:
                return ('tilt_burst', 0.65)

            has_turn = any(p.tipping_turn and p.height - point.height >= cfg.removal_drop_m * 0.70
                           for p in near_head)
            if has_turn and tilt is not None and tilt >= cfg.removal_tilt_deg:
                return ('tilt_drop', 0.58)

            lifted = [p for p in near_head if p.height >= self.worn_height + cfg.removal_lift_m]
            if len(lifted) >= 2 and any(p.tipping_turn and p.t >= lifted[0].t for p in near_head):
                return ('lift_turn_drop', 0.60)

        # 4. Gentle/slow removal (no sharp burst): height dropped AND orientation diverged or swinging in hand
        if drop >= cfg.removal_drop_m:
            if tilt is not None and tilt >= cfg.gentle_removal_tilt_deg:
                return ('gentle_tilt_drop', 0.46)
            if feat.carry_swing_score >= 0.58 and (tilt is None or tilt >= 28.0):
                return ('carry_swing_drop', 0.44)

        # 5. Legacy recordings without orientation vector: dropped & quiet at table level
        if self.worn_up_ref is None and drop >= cfg.removal_drop_m and feat.stillness_score >= 0.75:
            return ('legacy_table', 0.55)

        # 6. Maintain an already-started removal while height remains well below head
        if self.removal_evidence is not None and drop >= 0.55 * cfg.removal_drop_m:
            if tilt is None or tilt >= 35.0 or feat.stillness_score >= cfg.stillness_high or self.removal_evidence in ('tilt_burst', 'lift_turn_drop', 'legacy_table'):
                return (self.removal_evidence, 0.50)

        return (None, 0.0)

    def _step_wearing(self, point, feat, dt, session, out):
        drop = self.worn_height - feat.height_m
        tilt = point.tilt_deg

        # Track sustained sensor-floor stillness even at head height (e.g. high shelf)
        if feat.stillness_score >= self.config.stillness_high:
            self.still_on_head_elapsed += dt
        else:
            self.still_on_head_elapsed = max(0.0, self.still_on_head_elapsed - 2.0 * dt)

        evidence, rate = self._removal_cue(point, feat, drop)

        if evidence is not None and rate > 0.0:
            if self.removal_since is None:
                self.removal_since = feat.t
            # Keep strongest/initial concrete evidence label
            if self.removal_evidence is None or evidence in ('tilt_burst', 'inversion', 'surface_rest'):
                self.removal_evidence = evidence
            self.removal_score = clamp01(self.removal_score + rate * dt)
            elapsed = feat.t - self.removal_since
            out['removal_evidence'] = self.removal_evidence
            out['duration_s'] = round(elapsed, 3)

            # Confirm removal once score saturates AND minimum dwell elapsed
            min_dwell = (self.config.fast_removal_min_s
                         if self.removal_evidence in ('tilt_burst', 'inversion', 'surface_rest')
                         else self.config.alert_after_s * 0.85)
            if self.removal_score >= 1.0 and elapsed >= min_dwell:
                self._update_beliefs(0.05, 0.45 if feat.stillness_score < 0.7 else 0.15,
                                     0.80 if feat.stillness_score >= 0.7 else 0.50, dt)
                if feat.stillness_score >= self.config.stillness_high:
                    self.settle_elapsed += dt
                    target = Phase.STILL if self.settle_elapsed >= self.config.settle_confirm_s else Phase.SETTLING
                elif feat.stillness_score >= self.config.stillness_mid:
                    target = Phase.SETTLING
                else:
                    target = Phase.CARRYING
                self._commit_off_head(target, feat, session, out)
                return

            # Still confirming removal
            if self.removal_score >= 0.20:
                self.phase = Phase.REMOVING
                out['state'] = 'unknown'
                out['usage'] = 'unknown'
                out['activity'] = 'settling' if feat.stillness_score >= self.config.stillness_mid else 'carrying'
                out['reason'] = 'confirming_suspected_not_worn'
                self._update_beliefs(0.35, 0.45, 0.20 if feat.stillness_score < 0.7 else 0.45, dt)
                return
        else:
            # Decay removal score rapidly when helmet returns upright / head-level
            decay = 1.4 if (drop < 0.20 and (tilt is None or tilt < 30.0)) else 0.65
            self.removal_score = max(0.0, self.removal_score - decay * dt)
            if self.removal_score <= 0.05:
                self.removal_evidence = None
                self.removal_since = None

        # Remained wearing! Determine informative sub-activity without flickering to unknown.
        self.phase = Phase.WEARING
        out['state'] = WORN
        out['usage'] = 'wearing'

        if drop >= self.config.removal_drop_m * 0.80:
            out['activity'] = 'crouching'
            out['reason'] = 'crouch_or_bend_kept_wearing'
        elif feat.step_hz > 0.0:
            out['activity'] = 'walking'
            out['reason'] = 'walking_kept_wearing'
        elif feat.yaw_ratio >= self.config.yaw_veto_ratio and feat.gyro_rms_rad_s >= 0.35:
            out['activity'] = 'head_turn'
            out['reason'] = 'head_turn_kept_wearing'
        elif not feat.quiet:
            out['activity'] = 'wearing_active'
            out['reason'] = 'active_motion_kept_wearing'
        else:
            out['activity'] = 'wearing'
            out['reason'] = 'stable_height_and_low_motion'

        # Slow barometer drift adaptation when calmly standing/walking upright on flat ground
        if (drop < 0.22 and abs(drop) < 0.22
                and (tilt is None or tilt < 25.0)
                and abs(feat.velocity_m_s) < 0.18
                and feat.stillness_score < self.config.stillness_high
                and self.removal_score == 0.0):
            alpha = min(0.06, dt / self.config.baro_drift_tau_s)
            delta = max(-0.015 * dt, min(0.015 * dt, (feat.height_m - self.worn_height) * alpha))
            self.worn_height += delta
            self.floor_offset += delta

        self._update_beliefs(0.92, 0.06, 0.02, dt)

    def _can_rewear(self, feat, tilt_deg):
        """Check whether current frame provides positive evidence for putting helmet on head."""
        cfg = self.config
        local_h = feat.height_m - self.floor_offset
        if feat.step_hz > 0.0:
            return False, 0.0

        # Calm enough to be resting on head
        calm = (feat.linear_accel_rms_m_s2 <= cfg.accel_quiet_rms_m_s2 * 1.4
                and feat.gyro_rms_rad_s <= cfg.gyro_quiet_rms_rad_s * 1.6
                and feat.tilt_stability_deg <= cfg.quiet_tilt_stability_deg * 1.4
                and abs(feat.velocity_m_s) <= 0.40)
        if not calm:
            return False, 0.0

        # Case A: First wear (no worn_height / worn_up_ref yet)
        if self.worn_height is None:
            if local_h >= cfg.raised_height_m and feat.height_std_m <= 0.45:
                return True, 1.0 / max(0.4, cfg.confirm_worn_s)
            return False, 0.0

        # Case B: Re-wearing after removal
        aligned = (self.worn_up_ref is None
                   or (tilt_deg is not None and tilt_deg <= cfg.rewear_tilt_deg))
        if not aligned:
            return False, 0.0

        near_head = abs(feat.height_m - self.worn_height) <= cfg.rewear_height_tol_m
        # Also allow re-wearing while seated if clearly lifted up from low resting/carrying point
        lifted_from_low = (
            self.low_height_seen is not None
            and (feat.height_m - self.low_height_seen) >= cfg.removal_drop_m * 0.90
            and local_h >= cfg.raised_height_m * 0.72
        )
        # Check recent ascent or righting in history (or already near head while active)
        recent_lift = any(feat.height_m - p.height >= 0.25 for p in self.history)
        recent_righted = (
            self.worn_up_ref is not None
            and any(p.tilt_deg is not None and p.tilt_deg >= 55.0 for p in self.history)
        )

        # Guard against a high shelf being re-classified as worn:
        # If it is already dead-still at table noise floor AND didn't just climb up, reject.
        if feat.stillness_score >= cfg.stillness_high and not (recent_lift or recent_righted):
            return False, 0.0

        if near_head or (lifted_from_low and (recent_lift or recent_righted or feat.stillness_score < cfg.stillness_mid)):
            return True, 1.0 / max(0.4, cfg.confirm_worn_s)
        return False, 0.0

    def _step_off_head(self, point, feat, dt, session, out):
        cfg = self.config
        tilt = point.tilt_deg

        # Track lowest height seen while off-head (for seated re-wear detection)
        if self.low_height_seen is None or feat.height_m < self.low_height_seen:
            self.low_height_seen = feat.height_m

        # 1. Check re-wear / first-wear evidence
        can_wear, wear_rate = self._can_rewear(feat, tilt)
        if can_wear:
            if self.rewear_since is None:
                self.rewear_since = feat.t
            self.rewear_score = clamp01(self.rewear_score + wear_rate * dt)
            elapsed = feat.t - self.rewear_since
            out['duration_s'] = round(elapsed, 3)
            if self.rewear_score >= 1.0 and elapsed >= cfg.confirm_worn_s * 0.85:
                self._anchor_wearing(feat)
                self._update_beliefs(0.92, 0.05, 0.03, dt)
                out.update(state=WORN, usage='wearing', activity='putting_on',
                           reason='stable_height_and_low_motion')
                return
            self.phase = Phase.PUTTING_ON
            out.update(state='unknown', usage='unknown', activity='putting_on',
                       reason='confirming_suspected_worn')
            self._update_beliefs(0.55, 0.35, 0.10, dt)
            return
        else:
            self.rewear_score = max(0.0, self.rewear_score - 1.5 * dt)
            if self.rewear_score <= 0.05:
                self.rewear_since = None

        # 2. Optional startup off-head alarm (when require_worn_before_alert=False)
        if self.armed and self.event_id is None:
            self.check_off_elapsed += dt
            out['duration_s'] = round(self.check_off_elapsed, 3)
            if self.check_off_elapsed <= cfg.alert_after_s:
                self.phase = Phase.CHECKING_OFF
                out.update(state='unknown', usage='unknown', activity='table' if feat.stillness_score >= cfg.stillness_high else 'carrying',
                           reason='confirming_suspected_not_worn')
                return

        # 3. Surface stillness vs carrying (surface-height invariant!)
        if feat.stillness_score >= cfg.stillness_high:
            self.settle_elapsed += dt
            self.pickup_until = -1.0
            if self.confirmed == Phase.STILL or self.settle_elapsed >= cfg.settle_confirm_s:
                self._commit_off_head(Phase.STILL, feat, session, out)
                self._update_beliefs(0.02, 0.08, 0.90, dt)
                return
            else:
                self._commit_off_head(Phase.SETTLING, feat, session, out)
                self._update_beliefs(0.03, 0.37, 0.60, dt)
                return

        if feat.stillness_score >= cfg.stillness_mid and self.confirmed == Phase.STILL:
            # Small table vibration (e.g. footsteps nearby) shouldn't immediately break STILL
            self._commit_off_head(Phase.STILL, feat, session, out)
            self._update_beliefs(0.02, 0.18, 0.80, dt)
            return

        # Active motion while off-head -> CARRYING
        self.settle_elapsed = 0.0
        moved = (feat.stillness_score < 0.45
                 or abs(feat.height_m - self.rest_height) > 0.14
                 or point.tipping_turn or point.tipping_burst)
        if moved or self.confirmed == Phase.CARRYING:
            self._commit_off_head(Phase.CARRYING, feat, session, out)
            self._update_beliefs(0.08, 0.84, 0.08, dt)
        else:
            self._commit_off_head(Phase.SETTLING, feat, session, out)
            self._update_beliefs(0.05, 0.45, 0.50, dt)

    def step(self, feat, session, out):
        """Advance FSM by one feature frame and populate diagnostic outputs."""
        tilt_deg = angle_between_deg(self.worn_up_ref, feat.up_body) if self.worn_up_ref is not None else None
        point = self._classify_point(feat, tilt_deg)
        self.history.append(point)
        while self.history and point.t - self.history[0].t > self.config.gesture_window_s:
            self.history.popleft()

        dt = max(0.01, min(1.0, feat.dt))
        out.update(
            tilt_deg=None if tilt_deg is None else round(tilt_deg, 1),
            pitch_deg=None if feat.pitch_deg is None else round(feat.pitch_deg, 1),
            roll_deg=None if feat.roll_deg is None else round(feat.roll_deg, 1),
            step_hz=round(feat.step_hz, 2),
            kalman_height_m=round(feat.height_m, 3),
            relative_height_m=round(feat.height_m, 3),
            baro_height_m=round(feat.baro_height_m, 3),
            vertical_velocity_m_s=round(feat.velocity_m_s, 3),
            floor_offset_m=round(self.floor_offset, 3),
            stillness_score=round(feat.stillness_score, 3),
            carry_swing_score=round(feat.carry_swing_score, 3),
            yaw_ratio=round(feat.yaw_ratio, 3),
            tilt_stability_deg=round(feat.tilt_stability_deg, 1),
            raw_mode=feat.raw_mode,
        )

        # Check stairs first (preserves confirmed wearing or carrying across floors)
        if self._handle_stairs(point, feat):
            out['activity'] = self.stairs_activity
            if self.confirmed == Phase.WEARING:
                self.phase = Phase.WEARING
                out.update(state=WORN, usage='wearing', reason='stairs_keep_prior_wear')
                self._update_beliefs(0.90, 0.08, 0.02, dt)
            elif self.confirmed == Phase.CARRYING:
                self._commit_off_head(Phase.CARRYING, feat, session, out)
                out['activity'] = self.stairs_activity
                self._update_beliefs(0.08, 0.88, 0.04, dt)
            else:
                out['reason'] = 'stairs_without_wear_confirmation'
        elif self.confirmed == Phase.WEARING:
            self._step_wearing(point, feat, dt, session, out)
        else:
            self._step_off_head(point, feat, dt, session, out)

        dominant_conf = max(self.beliefs.values())
        out.update(
            removal_score=round(self.removal_score, 3),
            rewear_score=round(self.rewear_score, 3),
            confidence=round(dominant_conf, 3),
            beliefs={k: round(v, 3) for k, v in self.beliefs.items()},
        )
