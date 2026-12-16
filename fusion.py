"""Join one configured phone and a camera zone by event time, never by face."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import re

TAIPEI = timezone(timedelta(hours=8))
DURATION = 3
MAX_GAP = 2
WINDOW = 10
COOLDOWN = 30


def timestamp(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)", value
    ):
        raise ValueError("時間需為附時區的 ISO 8601")
    value = re.sub(r"\.(\d+)", lambda m: "." + m[1][:6].ljust(6, "0"), value)
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


@dataclass(frozen=True)
class Observation:
    source: str
    time: float
    state: str
    event: str = ""


def parse(source, row, zone, worker):
    """Original v7 five-column camera or original/compact v2 sensor frame."""
    if not isinstance(row, dict) or row.get("source", source) != source:
        raise ValueError("資料來源錯誤")
    if row.get("zone_id", zone) != zone or row.get("worker_id", worker) not in (None, worker):
        return None
    if source == "camera":
        if set(row) != {"source", "zone_id", "worker_id", "helmet_state", "observed_at"}:
            raise ValueError("相機事件必須含五欄")
        if row["helmet_state"] not in ("worn", "not_worn", "unknown"):
            raise ValueError("相機狀態錯誤")
        return Observation(source, timestamp(row["observed_at"]), row["helmet_state"])
    result = row.get("result")
    if (not isinstance(result, dict) or type(result.get("should_notify")) is not bool
            or row.get("worker_id", worker) != worker):
        raise ValueError("感測資料需包含 result.should_notify 及正確的工人 ID")
    when = timestamp(row.get("received_at"))
    state = result.get("state")
    duplicate = (result.get("reason") == "duplicate_sample_waiting_for_new_data"
                 and result.get("calibrated") is True and not result["should_notify"])
    if (result.get("calibrated") is False or state == "suspected_worn"
            or (state == "unknown" and not duplicate)
            or result.get("fsm_state") in ("wearing", "waiting_data")):
        return Observation(source, when, "reset")
    if result["should_notify"]:
        event = result.get("event_id") or f"at-{when}"
        if not isinstance(event, str):
            raise ValueError("感測事件 ID 錯誤")
        return Observation(source, when, "removed", event)
    return Observation(source, when, "idle")


@dataclass(frozen=True)
class Alert:
    time: float
    key: str
    text: str


class Fusion:
    """One instance per zone + phone. The two input clocks need not arrive in order."""
    def __init__(self, mode, zone, worker):
        self.mode, self.zone, self.worker = mode, zone, worker
        self.last = {}
        self.start = None
        self.consumed = False
        self.pending = None
        self.seen = set()
        self.last_alert = float("-inf")

    def interrupt(self, source):
        if source == "camera":
            self.start = None
        else:
            self.pending = None

    def feed(self, obs):
        if obs is None or self.mode not in ("both", obs.source):
            return None
        t = obs.time
        previous = self.last.get(obs.source, float("-inf"))
        if t < previous:
            return None
        self.last[obs.source] = t
        if obs.source == "camera":
            if obs.state != "not_worn":
                self.interrupt("camera")
                return None
            if t == previous:
                return None
            if self.start is None or t > previous + MAX_GAP:
                self.start, self.consumed = t, False
        else:
            if obs.state == "reset":
                self.interrupt("sensor")
                return None
            if obs.state != "removed" or obs.event in self.seen:
                return None
            self.seen.add(obs.event)
            self.pending = obs

        camera_time = self.last.get("camera")
        if self.mode != "sensor":
            if self.start is None or self.consumed or camera_time < self.start + DURATION:
                return None
        if self.mode != "camera":
            if not self.pending:
                return None
            if self.mode == "both" and abs(camera_time - self.pending.time) > WINDOW:
                return None
        # Consume both inputs even if throttled. A timer must not re-send an episode.
        event, self.pending = self.pending, None
        self.consumed = True
        when = max(t for t in (camera_time, event.time if event else None) if t is not None)
        if when < self.last_alert + COOLDOWN:
            return None
        self.last_alert = when
        identity = [self.mode, self.zone, self.start]
        lines = ["【安全帽告警】疑似未戴安全帽，請現場確認", f"工區：{self.zone}"]
        if self.mode != "camera":
            identity.extend([self.worker, event.event, event.time])
            lines.append(f"感測器：{self.worker} 確認取下（{clock(event.time)}）")
        if self.mode != "sensor":
            lines.append(f"相機：連續至少 {DURATION} 秒偵測到未戴帽（{clock(camera_time)}）")
            lines.append("影像無法辨識人員身分。")
        return Alert(when, json.dumps(identity, ensure_ascii=False), "\n".join(lines))


def clock(when):
    return datetime.fromtimestamp(when, TAIPEI).strftime("%Y-%m-%d %H:%M:%S 臺北時間")
