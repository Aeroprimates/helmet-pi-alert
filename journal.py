"""Per-source, size-limited JSONL journals, with a separate reader for new records."""
import json
from threading import Lock


def encode(row):
    # Keep the decision and diagnostic states, not the raw IMU samples.
    if row["source"] == "sensor":
        result = row["result"]
        keys = ("state", "fsm_state", "should_notify", "event_id", "reason", "calibrated", "armed")
        row = dict(row, result={key: result[key] for key in keys if key in result})
    return (json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


class Journal:
    def __init__(self, folder, source, limit=16 * 1024 * 1024):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = folder / (source + ".jsonl")
        self.lock = Lock()
        self.limit = limit
        self._open()

    def _open(self):
        self.writer = self.path.open("ab")
        self.reader = self.path.open("rb")
        # Do not reprocess rows from earlier runs, including a truncated last row.
        end = self.reader.seek(0, 2)
        if end:
            self.reader.seek(end - 1)
            if self.reader.read(1) != b"\n":
                self.writer.write(b"\n")
                self.writer.flush()
                self.reader.seek(0, 2)

    def append(self, row):
        with self.lock:
            self.writer.write(encode(row))
            self.writer.flush()

    def drain(self):
        with self.lock:
            records = self.reader.readlines()
            if self.reader.tell() >= self.limit:
                self.close()
                for slot in (3, 2, 1):
                    old = self.path if slot == 1 else self.path.with_suffix(f".{slot - 1}.jsonl")
                    if old.exists():
                        old.replace(self.path.with_suffix(f".{slot}.jsonl"))
                self._open()
            return records

    def close(self):
        self.writer.close()
        self.reader.close()
