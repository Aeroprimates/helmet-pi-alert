import unittest

from fusion import Fusion, Observation, parse, timestamp


ZONE, WORKER = "ZONE-A", "W023"
CAMERA = {
    "source": "camera", "zone_id": ZONE, "worker_id": None,
    "observed_at": "2026-01-01T08:00:00+08:00", "helmet_state": "not_worn",
}
SENSOR = {
    "source": "sensor", "zone_id": ZONE, "worker_id": WORKER,
    "received_at": "2026-01-01T00:00:03Z",
    "result": {"state": "suspected_not_worn", "calibrated": True,
               "should_notify": True, "event_id": "removal-1"},
}


def camera(t, state="not_worn"):
    return Observation("camera", t, state)


def removal(t, event="removal-1"):
    return Observation("sensor", t, "removed", event)


def alerts(engine, *observations):
    return [alert for obs in observations if (alert := engine.feed(obs))]


class InputTests(unittest.TestCase):
    def test_taipei_camera_and_utc_phone_join_across_timezones(self):
        engine = Fusion("both", ZONE, WORKER)
        rows = [dict(CAMERA, observed_at=f"2026-01-01T08:00:0{i}.5+08:00") for i in range(4)]
        frames = [parse("camera", row, ZONE, WORKER) for row in rows]
        event = parse("sensor", SENSOR, ZONE, WORKER)
        alert, = alerts(engine, event, *frames)
        self.assertEqual(alert.time, event.time + 0.5)
        for detail in (ZONE, WORKER, "08:00:03", "影像無法辨識人員身分"):
            self.assertIn(detail, alert.text)

    def test_different_zone_or_worker_is_ignored(self):
        for row in (CAMERA, SENSOR):
            for change in ({"worker_id": "W024"}, {"zone_id": "ZONE-B"}):
                self.assertIsNone(parse(row["source"], dict(row, **change), ZONE, WORKER))

    def test_rejects_ambiguous_or_invalid_timestamps(self):
        for stamp in ("2026-01-01T08:00:00", "2026-01-01T08:00:00+08:65",
                      "2026-02-30T00:00:00Z", None):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                timestamp(stamp)

    def test_rejects_invalid_formats(self):
        for source, row in (
            ("camera", dict(CAMERA, extra=1)), ("camera", dict(CAMERA, helmet_state="off")),
            ("camera", SENSOR), ("sensor", dict(SENSOR, result={"should_notify": "false"})),
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                parse(source, row, ZONE, WORKER)

    def test_sensor_must_confirm_removal_even_when_off_head(self):
        row = dict(SENSOR, result=dict(SENSOR["result"], should_notify=False))
        idle = parse("sensor", row, ZONE, WORKER)
        self.assertIsNone(Fusion("sensor", ZONE, WORKER).feed(idle))
        engine = Fusion("both", ZONE, WORKER)
        # The detector emits should_notify only once. Subsequent idle readings
        # must preserve it while waiting for the camera threshold.
        event = parse("sensor", SENSOR, ZONE, WORKER)
        frames = [camera(event.time + i) for i in range(4)]
        self.assertEqual(len(alerts(engine, event, idle, *frames)), 1)

    def test_duplicate_poll_does_not_cancel_pending_removal(self):
        result = dict(state="unknown", calibrated=True, should_notify=False,
                      reason="duplicate_sample_waiting_for_new_data")
        duplicate = parse("sensor", dict(SENSOR, result=result), ZONE, WORKER)
        t = duplicate.time
        engine = Fusion("both", ZONE, WORKER)
        self.assertEqual(len(alerts(engine, removal(t - 1), duplicate,
                                    camera(t), camera(t + 2), camera(t + 3))), 1)

    def test_wearing_or_signal_loss_cancels_pending_removal(self):
        for change in ({"calibrated": False}, {"state": "suspected_worn"},
                       {"fsm_state": "wearing"}, {"state": "unknown"},
                       {"fsm_state": "waiting_data"}):
            with self.subTest(change=change):
                engine = Fusion("both", ZONE, WORKER)
                row = dict(SENSOR, result=dict(SENSOR["result"], **change))
                reset = parse("sensor", row, ZONE, WORKER)
                t = reset.time
                self.assertEqual(alerts(engine, removal(t - 1), reset,
                                        camera(t), camera(t + 2), camera(t + 3)), [])


class FusionTests(unittest.TestCase):
    def test_camera_duration_max_gap_and_one_alert_per_episode(self):
        engine = Fusion("camera", ZONE, WORKER)
        frames = [camera(t) for t in (0, 0, 2, 2.999, 3, 3, *range(4, 65))]
        alert, = alerts(engine, removal(0), *frames)
        self.assertEqual(alert.time, 3)
        self.assertNotIn(WORKER, alert.text)

    def test_camera_reset_requires_three_new_seconds(self):
        for state in ("worn", "unknown"):
            with self.subTest(state=state):
                engine = Fusion("camera", ZONE, WORKER)
                alert, = alerts(engine, camera(0), camera(2), camera(2.5, state),
                                camera(3), camera(5), camera(6))
                self.assertEqual(alert.time, 6)

    def test_camera_gap_and_late_readings(self):
        engine = Fusion("camera", ZONE, WORKER)
        alert, = alerts(engine, camera(0), camera(1), camera(3.125), camera(2, "worn"),
                        camera(5.125), camera(6.125))
        self.assertEqual(alert.time, 6.125)

    def test_sensor_duplicate_ids_and_cooldown_are_independent(self):
        engine = Fusion("sensor", ZONE, WORKER)
        result = alerts(engine, camera(0), camera(2), camera(3), removal(4),
                        removal(33.99, "burst"), removal(34, "new"),
                        removal(70, "burst"), removal(75), removal(80, "last"))
        self.assertEqual([alert.time for alert in result], [4, 34, 80])
        self.assertEqual(len({alert.key for alert in result}), 3)
        self.assertNotIn("相機", result[0].text)

    def test_both_needs_two_sources_and_complete_camera_duration(self):
        for observations in ([removal(3)], [camera(0), camera(2), camera(3)],
                             [removal(2), camera(0), camera(2), camera(2.999)]):
            self.assertEqual(alerts(Fusion("both", ZONE, WORKER), *observations), [])

    def test_join_window_is_inclusive_in_either_arrival_order(self):
        frames = [camera(10), camera(12), camera(13)]
        for offset in (-10.001, -10, 0, 10, 10.001):
            event = removal(13 + offset)
            pairs = []
            for sequence in ([event, *frames], [*frames, event]):
                engine = Fusion("both", ZONE, WORKER)
                pairs.append(alerts(engine, *sequence))
            with self.subTest(offset=offset):
                self.assertEqual(pairs[0], pairs[1])
                self.assertEqual(len(pairs[0]), int(abs(offset) <= 10))

    def test_ongoing_episode_can_match_a_later_removal_only_once(self):
        engine = Fusion("both", ZONE, WORKER)
        result = alerts(engine, *(camera(t) for t in range(20)), removal(19),
                        *(camera(t) for t in range(20, 55)), removal(54, "second"),
                        camera(55), camera(56))
        self.assertEqual([alert.time for alert in result], [19])

    def test_interrupted_source_must_supply_fresh_evidence(self):
        for source in ("sensor", "camera"):
            with self.subTest(source=source):
                engine = Fusion("both", ZONE, WORKER)
                self.assertEqual(alerts(engine, camera(0), camera(2), removal(2)), [])
                engine.interrupt(source)
                self.assertIsNone(engine.feed(camera(3)))
                self.assertIsNone(engine.feed(camera(5)))
                if source == "sensor":
                    self.assertIsNotNone(engine.feed(removal(6, "fresh")))
                else:
                    self.assertIsNotNone(engine.feed(camera(6)))

    def test_throttled_pair_stays_consumed_until_new_episode(self):
        engine = Fusion("both", ZONE, WORKER)
        # A second removal during cooldown accompanies a prolonged camera
        # episode. Neither that pair nor its duplicates may ring at expiry.
        result = alerts(engine, removal(0), camera(0), camera(2), camera(3),
                        camera(4, "worn"), removal(25, "burst"),
                        *(camera(t) for t in range(25, 36)), removal(36, "burst"),
                        camera(40), camera(42), camera(43), removal(44, "new"))
        self.assertEqual([alert.time for alert in result], [3, 44])
        self.assertNotEqual(result[0].key, result[1].key)
