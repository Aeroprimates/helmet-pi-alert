"""Feed phyphox observations through the pinned helmet_sensor_v2 detector."""

from datetime import datetime, timedelta, timezone
from http.client import HTTPException
import json
from pathlib import Path
import sys
import time


def _status(message):
    print(f"[sensor] {message}", file=sys.stderr, flush=True)


def _load(directory, demo):
    # Upstream modules use absolute sibling imports. Keep this path local to
    # loading the detector, and never invoke its independent LINE bridge.
    directory = Path(directory).resolve()
    settings = json.loads((directory / "config.example.json").read_text(encoding="utf-8-sig"))
    sys.path.insert(0, str(directory))
    try:
        from detector import ConfigV2, HelmetDetectorV2
        from phyphox_client import PhyphoxClientV2

        if demo:
            if not (directory / "demo_frames.py").is_file():
                raise FileNotFoundError("感測示範缺少 demo_frames.py，請重新安裝感測模組。")
            from demo_frames import demo_frames
        else:
            demo_frames = None
    finally:
        sys.path.remove(str(directory))
    return settings, ConfigV2, HelmetDetectorV2, PhyphoxClientV2, demo_frames


def _poll(client, interval, stop):
    connected = False
    delay = 1
    last_packet = None
    while not stop.is_set():
        start = time.monotonic()
        try:
            if not connected:
                client.validate_mapping()
            sample, now = client.poll()
        except (OSError, HTTPException, KeyError, TypeError, ValueError) as exc:
            client.invalidate()
            connected = False
            last_packet = None
            if delay == 1:
                _status(f"無法讀取資料（{type(exc).__name__}），請檢查網路、實驗檔及播放狀態。持續重試中。")
            yield {"now": time.monotonic(), "sample": None}
            stop.wait(delay)
            delay = min(delay * 2, 5)
            continue
        if not connected:
            _status("已連線，等待有效的量測資料。")
        connected = True
        delay = 1
        # phyphox can repeat a fresh response before the next acquisition.
        # Feeding an empty incremental IMU chunk back to v2 would make its
        # clock fall back to the older barometer timestamp. Preserve real
        # updates from any channel, plus all stale or paused observations.
        stamps = sample.get("sensor_times_s")
        packet = None
        if sample.get("fresh") and stamps:
            packet = (sample["session"], stamps.copy())
        if packet is None or packet != last_packet:
            last_packet = packet
            yield {"now": now, "sample": sample}
        stop.wait(max(0, interval - (time.monotonic() - start)))


def run(config, emit, stop):
    """Emit compact JSON-serializable rows. The caller owns storage and delivery."""
    demo = config.get("demo", False)
    settings, Config, Detector, Client, demo_frames = _load(config["sensor_dir"], demo)
    algorithm = Config(**settings["algorithm"])
    detector = Detector(algorithm, calibrate_off_head=True)
    if demo:
        frames = demo_frames()
    else:
        settings["phyphox_url"] = config["sensor_url"]
        _status(f"請取下安全帽，將裝置平放靜置約 {algorithm.calibration_s:g} 秒，等候校正完成。")
        frames = _poll(Client(settings), settings["poll_interval_s"], stop)

    last_state = None
    for frame in frames:
        if stop.is_set():
            break
        now = frame["now"]
        received = (config["demo_start"] + timedelta(seconds=now)
                    if demo else datetime.now(timezone.utc))
        result = detector.update(frame["sample"], now)
        emit({
            "source": "sensor",
            "worker_id": config["worker_id"],
            "zone_id": config["zone_id"],
            "mode": "synthetic_demo_v2" if demo else "live_v2",
            "received_at": received.isoformat(),
            "result": result,
        })
        state = result["fsm_state"]
        if result["reason"] == "calibration_complete":
            _status("校正完成，可以戴上安全帽。")
        elif result["reason"] in ("clock_reset_restart_and_recalibrate", "off_head_calibration_required"):
            # Never silently calibrate while the device may already be worn.
            raise RuntimeError("感測實驗已重置，請取下安全帽、平放裝置並重新啟動程式校正。")
        elif state != last_state:
            _status(f"狀態 {state}")
        last_state = state
