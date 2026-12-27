"""Run one Raspberry Pi helmet station, with an optional LINE delivery worker."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta
import hashlib
import heapq
import json
import os
from pathlib import Path
from queue import Queue
import signal
import sys
from threading import Event, Thread
import time
from uuid import uuid4

import camera
import delivery
import preview
from fusion import COOLDOWN, Fusion, TAIPEI, WINDOW, parse
from journal import Journal, encode
import sensor
from settings import MODEL, ROOT, SHA256, STATE, configure, identifier


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False, description="安全帽偵測與 LINE 告警。正式執行預設會推播。")
    parser.add_argument("mode", choices=("both", "camera", "sensor"), nargs="?", default="both",
                        help="雙來源交叉確認（預設）、僅相機或僅感測器")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--setup", action="store_true", help="重新設定並離開")
    group.add_argument("--demo", action="store_true", help="離線模擬，僅預覽")
    group.add_argument("--test-line", action="store_true", help="實際發送一則 LINE 測試訊息")
    group.add_argument("--check-camera", action="store_true", help="檢查模型與推論環境，無需 USB 相機")
    parser.add_argument("--dry-run", action="store_true", help="使用實機但不發送 LINE")
    parser.add_argument("--no-preview", action="store_true", help="不開啟相機即時視窗，偵測與通知照常運作")
    parser.add_argument("--replay-camera", type=Path, help="離線重播 camera JSONL")
    parser.add_argument("--replay-sensor", type=Path, help="離線重播 sensor v2 JSONL")
    parser.add_argument("--zone", default="ZONE-A", help="離線示範／重播的工區")
    parser.add_argument("--worker", default="W023", help="離線示範／重播的感測器工人 ID")
    args = parser.parse_args()
    args.replay = bool(args.replay_camera or args.replay_sensor)
    if args.replay:
        if args.demo or args.setup or args.test_line or args.check_camera:
            parser.error("重播不能與其他操作混用")
        if bool(args.replay_camera) != (args.mode != "sensor") or bool(args.replay_sensor) != (args.mode != "camera"):
            parser.error("請依模式提供對應檔案，both 需要兩個檔案")
    if args.dry_run and (args.test_line or args.setup):
        parser.error("--dry-run 不能搭配 --test-line 或 --setup")
    if not identifier(args.zone) or not identifier(args.worker):
        parser.error("工區及工人 ID 需為 1–64 個可列印字元")
    if not (args.replay or args.demo) and (args.zone != "ZONE-A" or args.worker != "W023"):
        parser.error("實機的工區及工人 ID 請用 --setup 設定")
    return args


def check_model():
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA256:
        raise ValueError("ONNX 雜湊不符，請重新取得完整模型。")


def records(path, source, engine):
    with path.open("rb") as handle:
        for n, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                obs = parse(source, json.loads(line), engine.zone, engine.worker)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"{path} 第 {n} 行資料格式錯誤") from exc
            if obs:
                yield obs


def offline(args, sources):
    engine = Fusion(args.mode, args.zone, args.worker)
    paths = {s: getattr(args, "replay_" + s) for s in sources}
    if args.demo:
        folder = STATE / "demo"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        start = datetime.now(TAIPEI).replace(microsecond=0)
        for source in sources:
            path = folder / (source + ".jsonl")
            paths[source] = path
            with path.open("wb") as f:
                if source == "camera":
                    # Two separate anonymous episodes, both within the same cooldown.
                    for second in (*range(24, 30), *range(34, 41)):
                        f.write(encode({"source": source, "zone_id": args.zone, "worker_id": None,
                                        "observed_at": (start + timedelta(seconds=second)).isoformat(),
                                        "helmet_state": "not_worn"}))
                else:
                    sensor.run({"demo": True, "demo_start": start, "sensor_dir": ROOT / "helmet_sensor_v2",
                                "zone_id": args.zone, "worker_id": args.worker},
                               lambda row: f.write(encode(row)), Event())
            print(f"示範資料 {path}")
    streams = [records(paths[s], s, engine) for s in sources]
    counts = {s: 0 for s in sources}
    alerts = 0
    for obs in heapq.merge(*streams, key=lambda item: item.time):
        counts[obs.source] += 1
        alert = engine.feed(obs)
        if alert:
            alerts += 1
            print("[預覽]", alert.text)
    print(f"符合工區及人員的資料 {counts}，預覽告警 {alerts} 筆，未發送 LINE。")
    if not all(counts.values()):
        raise ValueError("缺少符合條件的輸入，請檢查工區、工人 ID 或檔案。")


def live(args, sources, settings):
    engine = Fusion(args.mode, settings["zone_id"], settings.get("worker_id"))
    folder = STATE / ("dry-run" if args.dry_run else "live")
    print(f"模式 {args.mode}，{'僅預覽' if args.dry_run else 'LINE 推播啟用'}，紀錄 {folder}")
    if "camera" in sources:
        check_model()
    config = {k: v for k, v in settings.items() if k not in ("user_id", "token")}
    config.update(sensor_dir=ROOT / "helmet_sensor_v2", model=MODEL, demo=False)
    stop = Event()
    errors = Queue()
    threads = []

    def launch(name, target, *params):
        def guarded():
            try:
                target(*params)
                if not stop.is_set():
                    raise RuntimeError(f"{name} 提前結束")
            except Exception as exc:
                errors.put((name, exc))
                stop.set()
        thread = Thread(target=guarded, name=name, daemon=True)
        thread.start()
        threads.append(thread)

    with ExitStack() as stack:
        journals = {}
        for source in sources:
            journals[source] = Journal(folder, source)
            stack.callback(journals[source].close)
        box = None
        if not args.dry_run:
            box = delivery.Outbox(STATE / "outbox.sqlite", settings["user_id"], settings["token"], COOLDOWN)
        if "camera" in sources and not args.no_preview:
            config["preview"] = stack.enter_context(preview.open_window())
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        try:
            if box:
                launch("LINE", box.run, stop)
            for name in sources:
                producer = camera.run if name == "camera" else sensor.run
                launch(name, producer, config, journals[name].append, stop)
            while True:
                stopping = stop.wait(0.1)
                batch = []
                for source, journal in journals.items():
                    for line in journal.drain():
                        obs = parse(source, json.loads(line), engine.zone, engine.worker)
                        if obs and abs(time.time() - obs.time) <= WINDOW:
                            batch.append(obs)
                        elif obs:
                            engine.interrupt(source)
                            print(f"{source} 資料過期，已略過。", file=sys.stderr)
                for obs in sorted(batch, key=lambda item: item.time):
                    alert = engine.feed(obs)
                    if alert:
                        if not box:
                            print("[預覽]", alert.text)
                        elif box.enqueue(engine.zone, alert.key, alert.text):
                            print("[已排程]", alert.text)
                        else:
                            print("[略過] 事件重複或仍在冷卻中。")
                if stopping:
                    break
        finally:
            stop.set()
            for thread in threads:
                thread.join(timeout=12)
        if not errors.empty():
            name, exc = errors.get()
            raise RuntimeError(f"{name} 已停止：{exc}") from exc


def main():
    import fcntl

    os.umask(0o077)
    args = arguments()
    sources = ("camera", "sensor") if args.mode == "both" else (args.mode,)
    if args.check_camera:
        check_model()
        import numpy as np
        detector = camera.Detector(MODEL)
        boxes = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        print(f"ONNX SHA256、CPU 推論通過，測試影像輸出 {len(boxes)} 框。未連接相機。")
        return
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (STATE / "station.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("此帳號已有執行中的站台，請先停止。") from None
        if args.demo or args.replay:
            return offline(args, sources)
        config = configure(args.mode, args.setup, args.dry_run, args.test_line)
        if args.setup:
            return
        if args.test_line:
            delivery.push(config["user_id"], config["token"], "【連線測試】安全帽告警 LINE 推播測試。", uuid4())
            print("LINE 已接受測試訊息。")
            return
        live(args, sources, config)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, EOFError) as error:
        sys.exit(f"錯誤：{error}")
    except KeyboardInterrupt:
        sys.exit(130)
