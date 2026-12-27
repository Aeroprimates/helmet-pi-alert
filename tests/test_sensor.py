from contextlib import redirect_stderr
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock, patch

import sensor


START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def config(**overrides):
    return {
        "sensor_dir": Path(sensor.__file__).resolve().parent / "helmet_sensor_v2",
        "sensor_url": "http://phone.invalid:8080",
        "zone_id": "test-area",
        "worker_id": "tester",
        "demo_start": START,
        **overrides,
    }


class SensorTimingTests(unittest.TestCase):
    def setUp(self):
        settings, _, self.Detector, self.Client, _ = sensor._load(config()["sensor_dir"], False)
        self.settings = {**settings, "phyphox_url": config()["sensor_url"]}

    @staticmethod
    def payload(accel, gyro, pressure):
        buffers = {"pressure_time": [pressure], "pressure_hpa": [1013.0]}
        for name, end in (("accel", accel), ("gyro", gyro)):
            buffers[name + "_time"] = [end - 0.5, end - 0.25, end]
            for axis in "xyz":
                buffers[name + "_" + axis] = [9.81 if name == "accel" and axis == "z" else 0] * 3
        return {
            "status": {"measuring": True, "session": "test"},
            "buffer": {key: {"buffer": values} for key, values in buffers.items()},
        }

    def test_latest_sensor_timestamps_allow_up_to_five_seconds(self):
        for times, expected in (
            ((10, 10, 5), True),
            ((8.8, 8.8, 3.8), True),
            ((5.94, 5.94, 0.94), True),
            ((5.940001, 5.94, 0.94), False),
            ((5, 10, 8), True),
            ((10, 5, 10), True),
            ((10, 10, 4.999), False),
            ((4.999, 10, 8), False),
            ((10, 4.999, 10), False),
        ):
            with self.subTest(times=times):
                client = self.Client(self.settings)
                initial = self.payload(*(t - 0.25 for t in times))
                self.assertFalse(client.decode(initial, now=0)["fresh"])
                sample = client.decode(self.payload(*times), now=0.25)
                self.assertEqual(sample["fresh"], expected)
                self.assertEqual("raw_accel" in sample, expected)

    def test_incremental_packet_without_new_accel_preserves_detector_clock(self):
        for stamp in (10, 9.999999):
            with self.subTest(stamp=stamp):
                client = self.Client(self.settings)
                detector = self.Detector(calibrate_off_head=True)
                client.decode(self.payload(9, 9, 4), now=0)
                first = client.decode(self.payload(stamp, 10, 5), now=1)
                self.assertEqual(detector.update(first, 1)["reason"], "calibrating_off_head")
                partial = client.decode(self.payload(stamp, 10.125, 5.25), now=1.25)
                self.assertTrue(partial["fresh"])
                self.assertEqual(partial["raw_accel"], [])
                self.assertEqual(detector.update(partial, 1.25)["reason"],
                                 "duplicate_sample_waiting_for_new_data")
                resumed = client.decode(self.payload(10.5, 10.5, 5.5), now=1.5)
                self.assertEqual(detector.update(resumed, 1.5)["calibration_progress_s"], 0.5)

    def test_incremental_packet_still_detects_clock_rollback(self):
        client = self.Client(self.settings)
        client.decode(self.payload(9, 9, 4), now=0)
        first = client.decode(self.payload(10, 10, 5), now=1)
        partial = client.decode(self.payload(10, 10.125, 5.25), now=1.25)
        # Exercise the detector's own guards, independently of client session resets.
        for rollback in ({"t": 5.125}, {"sensor_times_s": {"accel": 9.9}}):
            with self.subTest(rollback=rollback):
                detector = self.Detector(calibrate_off_head=True)
                detector.update(first, 1)
                detector.update(partial, 1.25)
                result = detector.update({**partial, **rollback}, 1.5)
                self.assertEqual(result["reason"], "clock_reset_restart_and_recalibrate")
                self.assertFalse(detector.calibration_authorized)

    def test_custom_skew_limit_and_invalid_values(self):
        client = self.Client({**self.settings, "max_sensor_skew_s": 0.5})
        client.decode(self.payload(9, 9, 8.5), now=0)
        self.assertTrue(client.decode(self.payload(10, 10, 9.5), now=1)["fresh"])
        self.assertFalse(client.decode(self.payload(11, 11, 10.4), now=2)["fresh"])
        for value in (0, -1, True, None, "5", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_sensor_skew_s"):
                self.Client({**self.settings, "max_sensor_skew_s": value})

    def test_skew_tolerance_does_not_extend_stale_or_http_limits(self):
        client = self.Client(self.settings)
        client.decode(self.payload(9, 9, 9), now=0)
        self.assertTrue(client.decode(self.payload(10, 10, 10), now=1)["fresh"])
        self.assertTrue(client.decode(self.payload(11.5, 11.5, 10), now=2.5)["fresh"])
        self.assertFalse(client.decode(self.payload(12, 12, 10), now=3)["fresh"])
        sample = client.decode(self.payload(14, 14, 14), now=5, request_duration_s=1.6)
        self.assertFalse(sample["fresh"])


class SensorTests(unittest.TestCase):
    def test_reconnect_checks_mapping_before_poll_and_clears_stale_state(self):
        stop = Mock()
        stop.is_set.return_value = False
        client = Mock()
        client.validate_mapping.side_effect = [OSError(), {}, {}]
        client.poll.side_effect = [({"fresh": True}, 1), ValueError(), ({"fresh": False}, 2)]
        with redirect_stderr(io.StringIO()):
            stream = sensor._poll(client, 0.2, stop)
            self.assertIsNone(next(stream)["sample"])
            self.assertTrue(next(stream)["sample"]["fresh"])
            self.assertIsNone(next(stream)["sample"])
            self.assertFalse(next(stream)["sample"]["fresh"])
            stop.is_set.return_value = True
            self.assertEqual(list(stream), [])
        self.assertEqual(client.validate_mapping.call_count, 3)
        self.assertEqual(client.invalidate.call_count, 2)

    def test_only_identical_fresh_packets_are_skipped(self):
        def sample(t, a=1, g=1, p=1, session="first", fresh=True):
            return ({"session": session, "fresh": fresh,
                     "sensor_times_s": {"accel": a, "gyro": g, "pressure": p}}, t)

        packets = [
            sample(1), sample(2), sample(3, 2), sample(4, 2, 2), sample(5, 2, 2, 2),
            sample(6, 2, 2, 2, session="new"),
            sample(7, fresh=False), sample(8, fresh=False), sample(9),
            OSError(), sample(11),
        ]
        client = Mock()
        client.poll.side_effect = packets
        stop = Mock()
        stop.is_set.side_effect = [False] * len(packets) + [True]
        with redirect_stderr(io.StringIO()):
            frames = list(sensor._poll(client, 0.2, stop))
        self.assertEqual([f["now"] if f["sample"] else None for f in frames],
                         [1, 3, 4, 5, 6, 7, 8, 9, None, 11])
        self.assertEqual(stop.wait.call_count, len(packets))

    def test_live_polling_uses_all_buffers_and_calibrates_before_alerting(self):
        self._check_live_polling(0.04)

    def test_live_polling_calibrates_and_alerts_at_five_second_skew(self):
        self._check_live_polling(5.0)

    def _check_live_polling(self, skew):
        # Present the same 50 Hz motion to the live decoder in phyphox HTTP format.
        settings, _, _, _, demo = sensor._load(config()["sensor_dir"], True)
        frames = iter(demo())
        clock = Mock(return_value=0)
        buffers = {name: [] for name in settings["buffers"].values()}
        stop = Mock()
        stop.is_set.return_value = False
        rows = []

        def fetch(url, timeout):
            if url == config()["sensor_url"] + "/config":
                return io.BytesIO(json.dumps({"buffers": [{"name": n} for n in buffers]}).encode())
            self.assertTrue(url.startswith(config()["sensor_url"] + "/get?"))
            # First response must cover at least half a second.
            count = 1 if buffers["pressure_time"] else 3
            if clock.return_value == 25.8:
                # A duplicate HTTP response right after the first removal.
                count = 0
                clock.return_value += 0.1
            for _ in range(count):
                frame = next(frames)
                clock.return_value = frame["now"]
                for channel, fields in (
                    ("raw_accel", ("accel_time", "accel_x", "accel_y", "accel_z")),
                    ("raw_gyro", ("gyro_time", "gyro_x", "gyro_y", "gyro_z")),
                    ("raw_pressure", ("pressure_time", "pressure_hpa")),
                ):
                    for sample in frame["sample"][channel]:
                        for name, value in zip(fields, sample):
                            # Shift the IMU forward to keep barometer times nonnegative.
                            if name in ("accel_time", "gyro_time"):
                                value = round(value + skew, 5)
                            buffers[name].append(value)
            payload = {
                "status": {"measuring": True, "session": "simulation"},
                "buffer": {k: {"buffer": v[-200:]} for k, v in buffers.items()},
            }
            return io.BytesIO(json.dumps(payload).encode())

        def record(row):
            rows.append(row)
            if clock.return_value == 42:
                stop.is_set.return_value = True

        with (redirect_stderr(io.StringIO()) as log,
              patch("phyphox_client.urlopen", side_effect=fetch),
              patch("time.monotonic", clock)):
            sensor.run(config(), record, stop)
        self.assertIn("校正完成", log.getvalue())
        self.assertEqual(len(rows), 208)  # First poll combines three of 210 frames.
        self.assertEqual(sum(r["result"]["should_notify"] for r in rows[:140]), 1)
        self.assertEqual(sum(r["result"]["should_notify"] for r in rows[140:]), 1)
        self.assertNotIn("raw_gyro", json.dumps(rows))
        row = next(r for r in rows if r["result"]["should_notify"])
        self.assertTrue(row["result"]["calibrated"])
        self.assertIsNotNone(datetime.fromisoformat(row["received_at"]).utcoffset())
        self.assertEqual(row["source"], "sensor")
        self.assertEqual(row["worker_id"], "tester")
        self.assertEqual(row["zone_id"], "test-area")
        self.assertEqual(row["mode"], "live_v2")

    def test_upstream_demo_emits_two_confirmed_removals(self):
        rows = []
        with redirect_stderr(io.StringIO()):
            sensor.run(config(demo=True), rows.append, threading.Event())
        json.dumps(rows, allow_nan=False)
        self.assertEqual(len(rows), 210)
        events = [row for row in rows if row["result"]["should_notify"]]
        self.assertEqual([datetime.fromisoformat(row["received_at"]) for row in events],
                         [START + timedelta(seconds=s) for s in (25.8, 37.4)])
        self.assertEqual(len({row["result"]["event_id"] for row in events}), 2)
        self.assertTrue(all(row["result"]["calibrated"] for row in events))
        self.assertFalse(any("sample" in row for row in rows))
