from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr
import io
import json
from pathlib import Path
import sqlite3
import tempfile
from threading import Event
import unittest
from unittest.mock import patch
from uuid import UUID

import delivery


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        # All tests, including negative ones, are isolated from the network.
        https = patch("delivery.HTTPSConnection")
        self.addCleanup(https.stop)
        self.conn = https.start().return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.response.getheader.return_value = None
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "queue.sqlite"
        self.box = delivery.Outbox(self.path, "recipient-a", "test-token")
        self.logs = io.StringIO()
        stderr = redirect_stderr(self.logs)
        stderr.__enter__()
        self.addCleanup(stderr.__exit__, None, None, None)

    def deliver(self):
        with closing(sqlite3.connect(self.path)) as db:
            return self.box._deliver_one(db)

    def state(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT state,attempts,message FROM outbox").fetchone()

    def test_worker_sends_once(self):
        self.assertTrue(self.box.enqueue("zone", "incident", "測試訊息"))
        stop = Event()
        self.conn.request.side_effect = lambda *args: stop.set()
        self.box.run(stop)
        method, path, raw, headers = self.conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v2/bot/message/push"))
        self.assertEqual(json.loads(raw), {
            "to": "recipient-a", "messages": [{"type": "text", "text": "測試訊息"}]
        })
        self.assertEqual(headers["Authorization"], "Bearer test-token")
        self.assertEqual(UUID(headers["X-Line-Retry-Key"]).version, 4)
        self.assertEqual(self.state(), ("sent", 1, None))
        self.assertFalse(self.deliver())
        self.assertNotIn(b"test-token", self.path.read_bytes())
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)

    def test_dedup_and_cooldown_after_restart(self):
        with patch("delivery.time.time", return_value=100):
            self.assertTrue(self.box.enqueue("a", "1", "text"))
            self.assertTrue(self.box.enqueue("b", "1", "text"))
        restarted = delivery.Outbox(self.path, "recipient-a", "other-token")
        with patch("delivery.time.time", return_value=129):
            self.assertFalse(restarted.enqueue("a", "2", "text"))
        with patch("delivery.time.time", return_value=130):
            self.assertFalse(restarted.enqueue("a", "1", "text"))
            self.assertFalse(restarted.enqueue("a", "2", "text"))
            self.assertTrue(restarted.enqueue("a", "3", "text"))

    def test_concurrent_events_do_not_bypass_cooldown(self):
        with ThreadPoolExecutor(max_workers=5) as pool:
            outcomes = pool.map(lambda i: self.box.enqueue("zone", str(i), "text"), range(12))
            self.assertEqual(sum(outcomes), 1)

    def test_recipient_change_cannot_redirect_queued_alert(self):
        self.box.enqueue("zone", "1", "private-a")
        self.box = delivery.Outbox(self.path, "recipient-b", "other-token")
        self.assertFalse(self.deliver())
        self.assertTrue(self.box.enqueue("zone", "1", "private-b"))
        self.assertTrue(self.deliver())
        body = json.loads(self.conn.request.call_args.args[2])
        self.assertEqual(body["to"], "recipient-b")
        self.assertEqual(body["messages"][0]["text"], "private-b")

    def test_transport_failure_retries_with_original_key_after_restart(self):
        with patch("delivery.time.time", return_value=100):
            self.box.enqueue("zone", "1", "text")
            self.conn.request.side_effect = TimeoutError("test-token")
            self.assertTrue(self.deliver())
            self.assertFalse(self.deliver())
        self.assertNotIn("test-token", self.logs.getvalue())
        self.box = delivery.Outbox(self.path, "recipient-a", "test-token")
        self.conn.request.side_effect = None
        self.response.status = 409
        self.response.getheader.return_value = "prior-request-id"
        with patch("delivery.time.time", return_value=103):
            self.assertTrue(self.deliver())
        self.response.getheader.assert_called_with("x-line-accepted-request-id")
        self.assertEqual(self.state(), ("sent", 2, None))
        keys = [c.args[3]["X-Line-Retry-Key"] for c in self.conn.request.call_args_list]
        self.assertEqual(keys[0], keys[1])

    def test_409_without_acceptance_id_is_not_success(self):
        self.box.enqueue("zone", "1", "text")
        self.response.status = 409
        self.deliver()
        self.assertEqual(self.state(), ("dead", 1, None))

    def test_expired_message_never_reaches_network(self):
        with patch("delivery.time.time", return_value=0):
            self.box.enqueue("zone", "1", "text")
        self.assertTrue(self.deliver())
        self.conn.request.assert_not_called()
        self.assertEqual(self.state(), ("dead", 0, None))

    def test_retryable_errors_have_a_cap(self):
        with patch("delivery.time.time", return_value=0):
            self.box.enqueue("zone", "1", "text")
        for now, status in [(0, 429), (3, 500), (13, 408), (38, 503)]:
            self.response.status = status
            with patch("delivery.time.time", return_value=now):
                self.assertTrue(self.deliver())
        self.assertFalse(self.deliver())
        self.assertEqual(self.state(), ("dead", 4, None))

    def test_header_error_is_sanitized(self):
        self.conn.request.side_effect = ValueError("test-token")
        self.box.enqueue("zone", "1", "text")
        self.deliver()
        self.assertNotIn("test-token", self.logs.getvalue())
        self.assertEqual(self.state(), ("dead", 1, None))
