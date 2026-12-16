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
                            # The slower barometer trails the IMU by 40 ms.
                            buffers[name].append(value - 0.04 if name == "pressure_time" else value)
            payload = {
                "status": {"measuring": True, "session": "simulation"},
                "buffer": {k: {"buffer": v[-200:]} for k, v in buffers.items()},
            }
            return io.BytesIO(json.dumps(payload).encode())

        def record(row):
            rows.append(row)
            if len(rows) == 140:
                stop.is_set.return_value = True

        with (redirect_stderr(io.StringIO()) as log,
              patch("phyphox_client.urlopen", side_effect=fetch),
              patch("time.monotonic", clock)):
            sensor.run(config(), record, stop)
        self.assertIn("校正完成", log.getvalue())
        self.assertEqual(clock.return_value, 28.4)
        self.assertEqual(sum(r["result"]["should_notify"] for r in rows), 1)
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
