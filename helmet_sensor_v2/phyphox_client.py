"""Read-only phyphox client v2 with incremental 50Hz raw sample extraction.

Outputs BOTH:
1. All legacy v1 summary fields (so v2 JSONL logs remain 100% replayable by v1
   for apples-to-apples comparison in compare.py), AND
2. Incremental raw chunks (`raw_accel`, `raw_gyro`, `raw_pressure`) since the
   previous poll so v2 runs continuous sample-by-sample AHRS & Kalman fusion.
"""
from bisect import bisect_left
import json
import math
from statistics import median
import time
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

from detector import finite


def reject_constant(value):
    raise ValueError('Invalid JSON numeric constant: ' + value)


def step_frequency(trace):
    """Fallback step cadence from accel magnitude (keeps v1 JSONL compatibility)."""
    peaks = []
    for left, (stamp, value), right in zip(trace, trace[1:], trace[2:]):
        if value < 0.65 or value <= left[1] or value < right[1]:
            continue
        if peaks and stamp - peaks[-1][0] < 0.30:
            if value > peaks[-1][1]:
                peaks[-1] = (stamp, value)
        else:
            peaks.append((stamp, value))
    if len(peaks) < 4 or trace[-1][0] - peaks[-1][0] > 0.9:
        return 0.0
    periods = [b[0] - a[0] for a, b in zip(peaks[-4:], peaks[-3:])]
    period = median(periods)
    if period > 0.95 or any(abs(p - period) > 0.25 * period for p in periods):
        return 0.0
    return 1.0 / period


def motion_peaks(accel, gyro, includes_gravity):
    """Legacy summary peak features (kept for v1 replay compatibility)."""
    features = {'gyro_peak_rad_s': max(math.hypot(*v) for _, v in gyro)}
    jerks = []
    for (start, first), (end, last) in zip(accel, accel[1:]):
        dt = end - start
        if 0.004 <= dt <= 0.15:
            jerks.append(((start + end) / 2, math.dist(first, last) / dt))
    if jerks:
        features['jerk_peak_m_s3'] = max(value for _, value in jerks)
    if not includes_gravity:
        return features

    times = [stamp for stamp, _ in accel]
    tipping = []
    for stamp, rotation in gyro:
        index = bisect_left(times, stamp)
        neighbors = accel[max(0, index - 1):index + 1]
        nearest, vector = min(neighbors, key=lambda pair: abs(stamp - pair[0]))
        norm = math.hypot(*vector)
        if abs(stamp - nearest) > 0.08 or not 8 <= norm <= 11.5:
            continue
        yaw = sum(a * b for a, b in zip(vector, rotation)) / norm
        perpendicular = math.sqrt(max(0.0, sum(v * v for v in rotation) - yaw * yaw))
        tipping.append((stamp, perpendicular))
    if len(tipping) >= 3:
        peak_t, peak = max(tipping, key=lambda pair: pair[1])
        features['tilt_rate_peak_rad_s'] = peak
        nearby = [value for stamp, value in jerks if abs(stamp - peak_t) <= 0.15]
        if nearby:
            features['jerk_at_tilt_m_s3'] = max(nearby)
    return features


class PhyphoxClientV2:
    FIELDS = ('accel_x', 'accel_y', 'accel_z', 'accel_time',
              'gyro_x', 'gyro_y', 'gyro_z', 'gyro_time', 'pressure_hpa', 'pressure_time')

    def __init__(self, config):
        self.url = config['phyphox_url'].rstrip('/')
        parts = urlsplit(self.url)
        if (parts.scheme not in ('http', 'https') or not parts.hostname
                or parts.query or parts.fragment or parts.username):
            raise ValueError('Use the http(s) URL shown in phyphox, without credentials/query.')
        self.mapping = config['buffers']
        if set(self.mapping) != set(self.FIELDS) or not all(isinstance(v, str) and v for v in self.mapping.values()):
            raise ValueError('buffers must map all ten configured sensor fields to names')
        self.timeout = config.get('timeout_s', 2.0)
        self.max_age = config.get('stale_after_s', 1.5)
        self.max_sensor_skew_s = config.get('max_sensor_skew_s', 5.0)
        if not finite(self.max_sensor_skew_s) or self.max_sensor_skew_s <= 0:
            raise ValueError('max_sensor_skew_s must be finite and positive')
        self.window = config.get('feature_window_s', 1.0)
        for value in (self.timeout, self.max_age, self.window):
            if not finite(value) or value <= 0:
                raise ValueError('Network timeout, stale age and feature window must be positive')
        self.includes_gravity = config.get('includes_gravity', True)
        if not isinstance(self.includes_gravity, bool):
            raise ValueError('includes_gravity must be boolean')
        self.record_raw_samples = bool(config.get('record_raw_samples', True))
        self.session = None
        self.generation = 0
        self.clocks = {}
        self.last_emitted = {'accel': None, 'gyro': None, 'pressure': None}

    def get_json(self, path):
        with urlopen(self.url + path, timeout=self.timeout) as response:
            body = response.read(2 * 1024 * 1024 + 1)
        if len(body) > 2 * 1024 * 1024:
            raise ValueError('Response exceeds 2 MiB; use bounded experiment buffers')
        data = json.loads(body.decode('utf-8'), parse_constant=reject_constant)
        if not isinstance(data, dict):
            raise ValueError('Expected a JSON object')
        return data

    def inspect(self):
        return self.get_json('/config')

    def validate_mapping(self):
        cfg = self.inspect()
        buffers = cfg.get('buffers')
        if not isinstance(buffers, list) or not all(isinstance(item, dict) and isinstance(item.get('name'), str) for item in buffers):
            raise ValueError('Invalid /config buffers list')
        available = {item['name'] for item in buffers}
        missing = sorted(set(self.mapping.values()) - available)
        if missing:
            raise ValueError('Missing buffers: ' + ', '.join(missing)
                             + '. Available: ' + ', '.join(sorted(available)))
        return cfg

    def invalidate(self):
        self.clocks.clear()
        self.last_emitted = {'accel': None, 'gyro': None, 'pressure': None}

    def _fresh(self, key, stamp, now):
        old = self.clocks.get(key)
        if old is None:
            self.clocks[key] = (stamp, now, False)
            return False
        previous, changed_at, advanced = old
        if stamp > previous:
            self.clocks[key] = (stamp, now, True)
            return True
        return advanced and now - changed_at <= self.max_age

    def _array(self, payload, field):
        buffers = payload.get('buffer')
        if not isinstance(buffers, dict):
            raise ValueError('Invalid buffer object')
        entry = buffers.get(self.mapping[field])
        if not isinstance(entry, dict):
            raise ValueError('Invalid buffer entry: ' + field)
        values = entry.get('buffer')
        if not isinstance(values, list) or not values or len(values) > 8192:
            raise ValueError('Missing/empty/oversized buffer: ' + field)
        return values

    def _slice_incremental(self, key, rows, overlap=0):
        """Return only rows newer than last_emitted[key], plus optional overlap rows for interpolation."""
        if not rows:
            return []
        last_t = self.last_emitted.get(key)
        if last_t is None:
            # First emission: keep at most the last 1.0s of samples to bound JSON size
            end_t = rows[-1][0]
            sliced = [r for r in rows if end_t - r[0] <= self.window]
        else:
            idx = 0
            while idx < len(rows) and rows[idx][0] <= last_t:
                idx += 1
            start = max(0, idx - overlap)
            sliced = rows[start:]
        self.last_emitted[key] = rows[-1][0]
        return sliced

    def _motion(self, payload, prefix, gravity):
        times = self._array(payload, prefix + '_time')
        axes = [self._array(payload, prefix + '_' + axis) for axis in ('x', 'y', 'z')]
        if any(len(a) != len(times) for a in axes):
            raise ValueError('Unaligned ' + prefix + ' buffers')
        if not all(finite(t) and t >= 0 for t in times) or any(b < a for a, b in zip(times, times[1:])):
            raise ValueError('Invalid/nonmonotonic ' + prefix + ' times')

        end = times[-1]
        samples = []
        vectors = []
        trace = []
        selected_times = []
        raw_rows = []

        for i, stamp in enumerate(times):
            if end - stamp > self.window and (prefix != 'accel' or end - stamp > 3.5):
                continue
            xyz = [axis[i] for axis in axes]
            if not all(finite(v) and abs(v) <= 2000 for v in xyz):
                raise ValueError('Invalid ' + prefix + ' axis')
            magnitude = math.sqrt(sum(v * v for v in xyz))
            if prefix == 'accel':
                if trace and stamp - trace[-1][0] > 0.25:
                    trace.clear()
                trace.append((stamp, magnitude - gravity))
            if end - stamp > self.window:
                continue
            samples.append((magnitude - gravity) ** 2)
            vectors.append(xyz)
            selected_times.append(stamp)
            raw_rows.append([round(stamp, 5), round(xyz[0], 5), round(xyz[1], 5), round(xyz[2], 5)])

        if (len(samples) < 3 or selected_times[-1] - selected_times[0] < self.window * 0.5
                or any(b - a > self.max_age for a, b in zip(selected_times, selected_times[1:]))):
            raise ValueError('Not enough continuous ' + prefix + ' samples; keep experiment running')

        features = {}
        if prefix == 'accel':
            count = len(vectors)
            centers = [sum(axis) / count for axis in zip(*vectors)]
            features['accel_axis_variation_m_s2'] = math.sqrt(sum(math.dist(xyz, centers) ** 2 for xyz in vectors) / count)
            features['step_hz'] = step_frequency(trace)
            if self.includes_gravity:
                features['accel_mean_m_s2'] = centers
        return end, math.sqrt(sum(samples) / len(samples)), features, list(zip(selected_times, vectors)), raw_rows

    def decode(self, payload, now, request_duration_s=0.0):
        """Pure-payload decode for live HTTP polling and unit tests."""
        if not isinstance(payload, dict):
            raise ValueError('Invalid JSON root')
        status = payload.get('status', {})
        if not isinstance(status, dict):
            raise ValueError('Invalid status object')
        if not finite(now) or not finite(request_duration_s) or request_duration_s < 0:
            raise ValueError('Invalid request clock')
        session = status.get('session')
        if not isinstance(session, str) or not session:
            raise ValueError('Missing session identifier')
        if session != self.session:
            self.session = session
            self.generation += 1
            self.invalidate()
        if status.get('measuring') is not True:
            self.invalidate()
            return {'session': f'{session}:{self.generation}', 'fresh': False,
                    'source_reason': 'phyphox_paused'}

        at, accel_rms, features, accel_pairs, raw_accel_all = self._motion(
            payload, 'accel', 9.80665 if self.includes_gravity else 0.0)
        gt, gyro_rms, _, gyro_pairs, raw_gyro_all = self._motion(payload, 'gyro', 0.0)
        features.update(motion_peaks(accel_pairs, gyro_pairs, self.includes_gravity))

        pressures = self._array(payload, 'pressure_hpa')
        ptimes = self._array(payload, 'pressure_time')
        if len(pressures) != len(ptimes):
            raise ValueError('Unaligned pressure buffers')
        pt, pressure = ptimes[-1], pressures[-1]
        if not finite(pt) or pt < 0 or not finite(pressure) or not 300 <= pressure <= 1100:
            raise ValueError('Invalid pressure or pressure timestamp')

        raw_pressure_all = [
            [round(ts, 5), round(pv, 5)]
            for ts, pv in zip(ptimes, pressures)
            if finite(ts) and ts >= 0 and finite(pv) and 300 <= pv <= 1100 and pt - ts <= self.window
        ]

        stamps = {'accel': at, 'gyro': gt, 'pressure': pt}
        rollback = any(key in self.clocks and stamp < self.clocks[key][0] for key, stamp in stamps.items())
        if rollback:
            self.generation += 1
            self.invalidate()
        fresh_flags = [self._fresh(k, stamp, now) for k, stamp in stamps.items()]
        # Sensor clocks can be offset even while all three streams keep advancing.
        # Allow one floating-point step at the inclusive boundary (e.g. 8.8 - 3.8).
        deadline = min(stamps.values()) + self.max_sensor_skew_s
        aligned = max(stamps.values()) <= math.nextafter(deadline, math.inf)
        fresh = all(fresh_flags) and aligned and request_duration_s <= self.max_age

        sample = {
            'session': f'{session}:{self.generation}',
            't': pt,
            'fresh': fresh,
            'pressure_hpa': pressure,
            'accel_rms_m_s2': accel_rms,
            'gyro_rms_rad_s': gyro_rms,
            **features,
            'sensor_times_s': stamps,
            'source_reason': 'live' if fresh else 'warming_up_or_stale_or_unaligned',
            'request_duration_s': round(request_duration_s, 3),
        }

        if self.record_raw_samples and fresh:
            sample['raw_accel'] = self._slice_incremental('accel', raw_accel_all, overlap=0)
            sample['raw_gyro'] = self._slice_incremental('gyro', raw_gyro_all, overlap=1)
            sample['raw_pressure'] = self._slice_incremental('pressure', raw_pressure_all, overlap=0)

        return sample

    def poll(self):
        start = time.monotonic()
        query = urlencode({name: 'full' for name in self.mapping.values()})
        payload = self.get_json('/get?' + query)
        now = time.monotonic()
        return self.decode(payload, now, now - start), now
