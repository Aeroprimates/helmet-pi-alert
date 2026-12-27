"""No devices, credentials, or external network access required."""
from argparse import Namespace
from contextlib import nullcontext, redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import app
from journal import Journal
import settings


class StationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_first_setup_keeps_secrets_private_and_reuses_them(self):
        path = self.folder / "config.json"
        with (patch("sys.stdin.isatty", return_value=True),
              patch("builtins.input", side_effect=["", "", "worker", "http://phone.local:8080"]),
              patch("getpass.getpass", side_effect=["U" + "f" * 32, "sample-only"])):
            config = settings.configure("both", path=path)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with patch("sys.stdin.isatty", return_value=False):
            self.assertEqual(config, settings.configure("both", path=path))
            self.assertEqual(config["device"], "/dev/video0")
            self.assertEqual(config["worker_id"], "worker")
            path.chmod(0o644)
            with self.assertRaises(ValueError):
                settings.configure("both", path=path)

    def test_phone_experiment_has_all_configured_channels(self):
        folder = app.ROOT / "helmet_sensor_v2"
        cfg = json.loads((folder / "config.example.json").read_text())
        tree = ElementTree.parse(folder / "helmet_sensor_50hz.phyphox")
        self.assertEqual(set(cfg["buffers"].values()),
                         {o.text for o in tree.findall("./input/sensor/output")})

    def test_journal_skips_old_rows_repairs_tail_and_rotates(self):
        path = self.folder / "camera.jsonl"
        path.write_bytes(b'{"old":true}\n{"incomplete":')
        row = {"source": "camera"}
        journal = Journal(self.folder, "camera", limit=1)
        self.addCleanup(journal.close)
        for _ in range(6):
            journal.append(row)
            self.assertEqual([json.loads(s) for s in journal.drain()], [row])
            self.assertEqual(journal.drain(), [])
        self.assertEqual(len(list(self.folder.glob("*.jsonl"))), 4)

    def test_all_demos_and_replay_without_settings(self):
        env = dict(os.environ, HOME=str(self.folder))
        def run(*args):
            return subprocess.run([str(app.ROOT / "run.sh"), *args], cwd=self.folder,
                                  env=env, capture_output=True, text=True, timeout=15)
        for mode in ("camera", "sensor", "both"):
            r = run(mode, "--demo")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("預覽告警 1 筆，未發送 LINE", r.stdout)
        prefix = ".local/state/helmet-pi-alert/demo/"
        r = run("--replay-camera", prefix + "camera.jsonl", "--replay-sensor", prefix + "sensor.jsonl")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("預覽告警 1 筆", r.stdout)
        self.assertNotEqual(run("--test-line", "--dry-run").returncode, 0)
        self.assertNotEqual(run("--test-line", "--replay-sensor", "x").returncode, 0)
        self.assertFalse((self.folder / ".config/helmet-pi-alert/config.json").exists())
        self.assertFalse(list(self.folder.rglob("*.sqlite")))

    def test_live_journals_to_line_with_mock_devices_and_transport(self):
        now = datetime.now(timezone.utc)
        sent = []
        config = dict(zone_id="zone", worker_id="phone", user_id="mock-user", token="fake")
        args = Namespace(mode="both", dry_run=False, no_preview=True)

        def camera(cfg, emit, stop):
            self.assertNotIn("token", cfg)
            for dt in (5, 4, 4, 3, 2, 1, 0):
                emit(dict(worker_id=None, source="camera", zone_id="zone", helmet_state="not_worn",
                          observed_at=(now - timedelta(seconds=dt)).isoformat()))
            deadline = time.monotonic() + 3
            while not sent and time.monotonic() < deadline:
                stop.wait(0.02)
            stop.set()

        def sensor(cfg, emit, stop):
            self.assertNotIn("user_id", cfg)
            for _ in range(3):
                emit(dict(source="sensor", zone_id="zone", worker_id="phone", received_at=now.isoformat(),
                          result=dict(should_notify=True, event_id="same")))
            stop.wait(5)

        with (patch.object(app, "STATE", self.folder), patch("camera.run", camera),
              patch("sensor.run", sensor), patch("signal.signal"), redirect_stdout(io.StringIO()),
              patch("delivery.push", side_effect=lambda *params: sent.append(params))):
            app.live(args, ("camera", "sensor"), config)
        self.assertEqual(len(sent), 1)
        self.assertIn("phone", sent[0][2])
        self.assertIn("相機", sent[0][2])
        for source, size in (("camera", 7), ("sensor", 3)):
            file = self.folder / "live" / (source + ".jsonl")
            self.assertEqual(len(file.read_text().splitlines()), size)
            self.assertNotIn(config["token"], file.read_text())

    def test_live_preview_defaults_to_camera_modes_only_and_can_be_disabled(self):
        def capture(cfg, emit, stop):
            stop.set()

        for mode, flags, expected in (("both", [], True), ("camera", [], True),
                                      ("sensor", [], False), ("camera", ["--no-preview"], False)):
            with (self.subTest(mode=mode, flags=flags), patch.object(app, "STATE", self.folder),
                  patch("sys.argv", ["app.py", mode, "--dry-run", *flags]),
                  patch("preview.open_window", return_value=nullcontext("viewer")) as window,
                  patch("camera.run", side_effect=capture) as camera,
                  patch("sensor.run", side_effect=capture),
                  patch("signal.signal"), redirect_stdout(io.StringIO())):
                sources = ("camera", "sensor") if mode == "both" else (mode,)
                app.live(app.arguments(), sources, {"zone_id": "test"})
                self.assertEqual(window.called, expected)
                if mode != "sensor":
                    self.assertEqual(camera.call_args.args[0].get("preview"), "viewer" if expected else None)
