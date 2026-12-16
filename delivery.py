"""Local LINE queue. SQLite transactions never span a network request."""
from contextlib import closing
from hashlib import sha256
from http.client import HTTPSConnection, HTTPException
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from threading import Event
import time
from uuid import uuid4


RETRIES = (3, 10, 25)
MAX_AGE = 900


class LineError(ValueError):
    """Expose only the HTTP status, never transport details or headers."""

    def __init__(self, status=None, *, invalid=False):
        self.retryable = not invalid and (
            status is None or status in (408, 429) or 500 <= status < 600
        )
        reason = "LINE 連線失敗" if status is None else f"LINE HTTP {status}"
        super().__init__("LINE 請求格式錯誤" if invalid else reason)


def push(user_id, token, message, retry_key):
    """Send once. A 409 is successful only if LINE confirms prior acceptance."""
    payload = {"to": user_id, "messages": [{"type": "text", "text": message}]}
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
        "X-Line-Retry-Key": str(retry_key),
    }
    try:
        with closing(HTTPSConnection("api.line.me", timeout=10)) as conn:
            conn.request("POST", "/v2/bot/message/push",
                         json.dumps(payload, ensure_ascii=False).encode(), headers)
            response = conn.getresponse()
            if response.status == 200:
                return
            if response.status == 409 and response.getheader("x-line-accepted-request-id"):
                return
            raise LineError(response.status)
    except (OSError, HTTPException):
        raise LineError() from None
    except LineError:
        raise
    except ValueError:
        # Invalid HTTP header values can otherwise expose a token in a traceback.
        raise LineError(invalid=True) from None


def _digest(value):
    return sha256(value.encode()).hexdigest()


class Outbox:
    def __init__(self, path: Path, user_id: str, token: str, cooldown: float = 30):
        if not math.isfinite(cooldown) or cooldown < 0:
            raise ValueError("冷卻秒數須為非負有限值")
        self.path = Path(path)
        self.user_id = user_id
        self.token = token
        self.recipient = _digest(user_id)
        self.cooldown = cooldown
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except FileExistsError:
            pass
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS outbox (
                    recipient TEXT NOT NULL, scope TEXT NOT NULL, event TEXT NOT NULL,
                    created REAL NOT NULL, retry_key TEXT PRIMARY KEY, message TEXT,
                    state TEXT NOT NULL, attempts INTEGER DEFAULT 0, due REAL NOT NULL,
                    UNIQUE(recipient, scope, event)
                );
                CREATE INDEX IF NOT EXISTS outbox_due ON outbox(recipient, state, due);
                CREATE INDEX IF NOT EXISTS outbox_last ON outbox(recipient, scope, created)
                    WHERE state != 'suppressed';
            """)

    def enqueue(self, scope: str, key: str, message: str) -> bool:
        """Deduplicate per recipient and scope, even across concurrent starts."""
        group = _digest(scope)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            recent = db.execute("""
                SELECT 1 FROM outbox WHERE recipient=? AND scope=? AND
                    state != 'suppressed' AND created > ? LIMIT 1
            """, (self.recipient, group, now - self.cooldown)).fetchone()
            # Remember suppressed identities without extending the cooldown.
            state = "suppressed" if recent else "pending"
            row = db.execute("""
                INSERT INTO outbox(recipient,scope,event,created,retry_key,message,state,due)
                VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(recipient,scope,event) DO NOTHING
            """, (self.recipient, group, _digest(key), now, str(uuid4()),
                  None if recent else message, state, now))
            return row.rowcount == 1 and not recent

    def _deliver_one(self, db):
        """Lease a due item, persisting its attempt number before sending."""
        now = time.time()
        with db:
            db.execute("BEGIN IMMEDIATE")
            item = db.execute("""
                SELECT retry_key, message, attempts, created FROM outbox
                WHERE recipient=? AND state='pending' AND due<=?
                ORDER BY due LIMIT 1
            """, (self.recipient, now)).fetchone()
            if not item:
                return False
            key, message, attempts, created = item
            if now - created >= MAX_AGE or attempts > len(RETRIES):
                db.execute("UPDATE outbox SET state='dead',message=NULL WHERE retry_key=?", (key,))
                print("LINE 舊告警已逾期或重試用盡，停止傳送。", file=sys.stderr)
                return True
            db.execute("UPDATE outbox SET attempts=attempts+1,due=? WHERE retry_key=?",
                       (now + 45, key))

        try:
            push(self.user_id, self.token, message, key)
        except LineError as exc:
            if exc.retryable and attempts < len(RETRIES):
                delay = RETRIES[attempts]
                with db:
                    db.execute("""UPDATE outbox SET due=?
                                  WHERE retry_key=? AND state='pending' AND attempts=?""",
                               (time.time() + delay, key, attempts + 1))
                print(f"{exc}，{delay} 秒後重試。", file=sys.stderr)
                return True
            state = "dead"
            print(f"{exc}，停止傳送此告警。", file=sys.stderr)
        else:
            state = "sent"
            print("LINE 已接受告警。", file=sys.stderr)
        with db:
            db.execute("""UPDATE outbox SET state=?,message=NULL
                          WHERE retry_key=? AND state='pending' AND attempts=?""",
                       (state, key, attempts + 1))
        return True

    def run(self, stop: Event):
        """Run in a worker thread. Pending items survive stop and restart."""
        with closing(sqlite3.connect(self.path)) as db:
            while not stop.is_set():
                if not self._deliver_one(db):
                    stop.wait(0.5)
