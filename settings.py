"""Interactive Raspberry Pi setup. Keep secrets outside the checkout."""
import getpass
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model/prune_025_int8.onnx"
SHA256 = "5d3337c9390395da5e40bb6e299244008eeac0ae885dde3ce21a94fe48e81429"
CONFIG = Path.home() / ".config/helmet-pi-alert/config.json"
STATE = Path.home() / ".local/state/helmet-pi-alert"


def identifier(text):
    return isinstance(text, str) and text.isprintable() and 0 < len(text.strip()) <= 64


def valid_url(text):
    try:
        parts = urlsplit(text)
        return (parts.scheme in ("http", "https") and parts.hostname and
                parts.port != 0 and parts.username is None and parts.path in ("", "/")
                and not parts.query and not parts.fragment and not re.search(r"\s", text))
    except ValueError:
        return False


def save(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def configure(mode, setup=False, dry=False, test_line=False, path=CONFIG):
    data = {}
    if path.exists():
        if path.stat().st_mode & 0o077:
            raise ValueError(f"設定檔權限過寬，請執行 chmod 600 {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("設定檔格式錯誤")
    changed = False

    def field(key, prompt, valid, default="", secret=False):
        nonlocal changed
        old = data.get(key, "")
        if not isinstance(old, str):
            raise ValueError(f"請修正設定欄位 {key}")
        if not setup and valid(old):
            return
        if not sys.stdin.isatty():
            raise ValueError(f"請先在互動終端執行 ./run.sh {mode} --setup（缺少 {key}）")
        while True:
            hint = old or default
            if secret:
                hint = "Enter 沿用" if old else "隱藏輸入"
            label = prompt + (f" [{hint}]" if hint else "") + "："
            value = (getpass.getpass if secret else input)(label).strip() or old or default
            if valid(value):
                data[key] = value
                changed = True
                break
            print("格式錯誤，請重新輸入。", file=sys.stderr)

    if not test_line:
        field("zone_id", "工區 ID", identifier, "ZONE-A")
        if mode != "sensor":
            field("device", "USB 相機裝置", lambda s: s.isdecimal() or
                  bool(re.fullmatch(r"/dev/video\d+|/dev/v4l/by-id/[\w.:-]+", s)), "/dev/video0")
        if mode != "camera":
            field("worker_id", "感測器綁定的工人 ID", identifier)
            field("sensor_url", "phyphox 遠端存取網址（含 http:// 和埠號）", valid_url)
    if not dry:
        field("user_id", "LINE Your user ID（U 加 32 位十六進位）",
              lambda s: bool(re.fullmatch("U[0-9a-f]{32}", s)), secret=True)
        field("token", "LINE Messaging API Channel access token",
              lambda s: bool(s) and s.isascii() and s.isprintable() and " " not in s, secret=True)
    if changed:
        save(path, data)
        print(f"已儲存設定 {path}（0600）", file=sys.stderr)
    return data
