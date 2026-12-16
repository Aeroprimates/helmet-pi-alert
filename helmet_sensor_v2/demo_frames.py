"""Synthetic physics trace extracted from sensor v2 main.py."""
import math


def _height_to_pressure(height_m, ref_p=1013.25):
    return ref_p * (1.0 - height_m / 44330.0) ** (1.0 / 0.190294957)


def _rotate_up_by_pitch(pitch_rad):
    """World +Z in body frame after right-hand rotation by +pitch_rad around body +Y."""
    return (-math.sin(pitch_rad), 0.0, math.cos(pitch_rad))


def demo_frames():
    """Realistic 50Hz synthetic physics trace covering every key scenario:
    0-6s:   Stationary on table (calibration)
    6-9s:   Lift & put on head (tilted 90 deg mount angle to prove orientation invariance!)
    9-13s:  Standing worn + horizontal head-turning (pure yaw -> stays wearing)
    13-17s: Deep crouch & stand back up (stays wearing, activity=crouching)
    17-23s: Climb stairs up (+1.4m) & walk (stays wearing, floor_offset tracks)
    23-26s: Fast removal (tilt burst + drop) -> alert fires once, placed on DIFFERENT height table!
    26-30s: Resting dead-still on higher table (h=+0.35m above cal table -> STILL!)
    30-34s: Pick up & re-wear on head
    34-39s: Slow gentle removal into hand (tilt 68 deg + drop -> alert fires #2)
    39-41s: Stream disconnect & recovery
    """
    dt_imu = 0.02  # 50 Hz
    poll_dt = 0.20  # 5 Hz
    g = 9.80665
    gyro_bias = (0.012, -0.008, 0.005)
    total_polls = 210  # 42 seconds

    prev_h = 0.0
    prev_v = 0.0
    prev_pitch = 0.0

    def scenario_at(t):
        """Return (height_m, pitch_rad, yaw_rate, head_sway, stepping, table_still, fresh)."""
        if 39.2 <= t < 40.2:
            return (0.4, math.radians(158.0), 0.0, 0.0, False, False, False)
        if t < 6.0:
            # Flat on calibration table (pitch = 0 deg)
            return (0.0, 0.0, 0.0, 0.0, False, True, True)
        if t < 7.5:
            # Lift to head & rotate phone to side-mount 90 deg worn orientation
            u = (t - 6.0) / 1.5
            return (0.90 * u, math.radians(90.0) * u, 0.0, 0.05, False, False, True)
        if t < 10.5:
            # Worn upright (pitch = 90 deg relative to table!)
            return (0.90, math.radians(90.0), 0.0, 0.04, False, False, True)
        if t < 13.0:
            # Horizontal head turning left & right (strong pure yaw around world vertical!)
            yaw = 2.4 * math.sin(2.0 * math.pi * 0.8 * (t - 10.5))
            return (0.90, math.radians(90.0), yaw, 0.05, False, False, True)
        if t < 17.0:
            # Deep crouch down -0.65m and stand back up (head stays upright!)
            u = (t - 13.0) / 4.0
            drop = 0.65 * math.sin(math.pi * u)
            lean = math.radians(15.0) * math.sin(math.pi * u)
            return (0.90 - drop, math.radians(90.0) + lean, 0.0, 0.06, False, False, True)
        if t < 23.0:
            # Climb stairs up (+1.4m over 6s with 1.8Hz stepping)
            u = (t - 17.0) / 6.0
            return (0.90 + 1.40 * u, math.radians(90.0), 0.0, 0.06, True, False, True)
        if t < 24.2:
            # Fast removal: strong tilt burst + drop to higher table (+0.35m above new floor? h=1.65)
            u = (t - 23.0) / 1.2
            return (2.30 - 0.65 * u, math.radians(90.0 - 90.0 * u), 0.0, 0.15, False, False, True)
        if t < 29.5:
            # Resting dead-still on a HIGHER table (0.35m above floor_offset=1.4m -> h=1.75-ish, 1.65m)
            return (1.65, 0.0, 0.0, 0.0, False, True, True)
        if t < 31.0:
            # Pick up & re-wear
            u = (t - 29.5) / 1.5
            return (1.65 + 0.65 * u, math.radians(90.0 * u), 0.0, 0.08, False, False, True)
        if t < 34.0:
            # Worn again
            return (2.30, math.radians(90.0), 0.0, 0.04, False, False, True)
        if t < 36.0:
            # Slow gentle removal into hand (smooth tilt 68 deg + drop -0.55m, no sharp jerk)
            u = (t - 34.0) / 2.0
            return (2.30 - 0.55 * u, math.radians(90.0 + 68.0 * u), 0.0, 0.08, False, False, True)
        # Holding in hand tilted 68 deg from worn orientation
        return (1.75, math.radians(158.0), 0.0, 0.12, False, False, True)

    for poll_idx in range(total_polls):
        t_start = poll_idx * poll_dt
        t_end = (poll_idx + 1) * poll_dt
        raw_accel = []
        raw_gyro = []
        raw_pressure = []
        fresh = True

        n_steps = int(round(poll_dt / dt_imu))
        for k in range(1, n_steps + 1):
            ts = round(t_start + k * dt_imu, 5)
            h, pitch, yaw_rate, sway, stepping, table_still, is_fresh = scenario_at(ts)
            if not is_fresh:
                fresh = False
            v = (h - prev_h) / dt_imu
            a_z_true = max(-15.0, min(15.0, (v - prev_v) / dt_imu))
            pitch_rate = (pitch - prev_pitch) / dt_imu
            prev_h, prev_v, prev_pitch = h, v, pitch

            # Add realistic walking vertical acceleration pulse if stepping
            if stepping:
                a_z_true += 2.2 * math.sin(2.0 * math.pi * 1.8 * ts)

            # Subtle physiological head/hand micro-sway vs. table noise floor
            micro_g = 0.0005 * math.sin(23.0 * ts) if table_still else sway * math.sin(7.0 * ts)
            micro_a = 0.005 * math.cos(19.0 * ts) if table_still else sway * 1.8 * math.cos(5.3 * ts)

            up = _rotate_up_by_pitch(pitch)
            # Body-frame accel = (g + a_z_true) * up + small micro tremor
            ax = (g + a_z_true) * up[0] + micro_a
            ay = (g + a_z_true) * up[1] + 0.5 * micro_a
            az = (g + a_z_true) * up[2] - 0.3 * micro_a

            # Body-frame gyro = pitch_rate around Y + yaw_rate * up + calibrated bias
            gx = yaw_rate * up[0] + micro_g + gyro_bias[0]
            gy = pitch_rate + yaw_rate * up[1] + 0.7 * micro_g + gyro_bias[1]
            gz = yaw_rate * up[2] - 0.5 * micro_g + gyro_bias[2]

            raw_accel.append([ts, round(ax, 5), round(ay, 5), round(az, 5)])
            raw_gyro.append([ts, round(gx, 5), round(gy, 5), round(gz, 5)])

        h_end = prev_h
        p_end = _height_to_pressure(h_end)
        raw_pressure.append([round(t_end, 5), round(p_end, 5)])

        # Compute summary stats too (for v1 compatibility)
        a_mags = [math.sqrt(r[1] ** 2 + r[2] ** 2 + r[3] ** 2) - g for r in raw_accel]
        a_rms = math.sqrt(sum(v * v for v in a_mags) / len(a_mags))
        g_mags = [math.sqrt((r[1] - gyro_bias[0]) ** 2 + (r[2] - gyro_bias[1]) ** 2 + (r[3] - gyro_bias[2]) ** 2)
                  for r in raw_gyro]
        g_rms = math.sqrt(sum(v * v for v in g_mags) / len(g_mags))
        a_mean = [sum(r[i] for r in raw_accel) / len(raw_accel) for i in (1, 2, 3)]
        axis_var = math.sqrt(sum(math.dist(r[1:4], a_mean) ** 2 for r in raw_accel) / len(raw_accel))

        yield {
            'mode': 'synthetic_demo_v2',
            'now': round(t_end, 4),
            'sample': {
                'session': 'synthetic-demo-v2',
                't': round(t_end, 4),
                'fresh': fresh,
                'pressure_hpa': round(p_end, 5),
                'accel_rms_m_s2': round(a_rms, 5),
                'gyro_rms_rad_s': round(g_rms, 5),
                'accel_axis_variation_m_s2': round(axis_var, 5),
                'accel_mean_m_s2': [round(v, 4) for v in a_mean],
                'raw_accel': raw_accel,
                'raw_gyro': raw_gyro,
                'raw_pressure': raw_pressure,
            },
        }
