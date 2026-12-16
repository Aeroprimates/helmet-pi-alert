#!/usr/bin/env bash
# Always preserve the caller's working directory for relative replay paths.
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export PYTHONUNBUFFERED=1

if ! command -v python3 >/dev/null; then
    echo '請先執行 sudo apt install python3 python3-venv' >&2
    exit 1
fi
python3 -c 'import sys
if sys.version_info < (3, 10):
    sys.exit("需要 Python 3.10 以上。")'

camera=yes
[[ ${1:-both} != sensor ]] || camera=no
for arg in "$@"; do
    case "$arg" in
        -h|--help|--demo|--test-line|--replay-*) camera=no; break ;;
        --check-camera) camera=yes ;;
    esac
done
if [[ $camera == no ]]; then
    exec python3 "$root/app.py" "$@"
fi

python3 - <<'PY'
import platform, sys, sysconfig
if (not sys.platform.startswith("linux") or platform.machine() not in ("aarch64", "x86_64")
        or sys.maxsize < 2**32 or sys.implementation.name != "cpython"
        or not (3, 11) <= sys.version_info[:2] <= (3, 13) or sysconfig.get_config_var("Py_GIL_DISABLED")):
    sys.exit("相機需要 64 位元 Raspberry Pi OS 或 x86_64 Linux，標準 CPython 3.11、3.12 或 3.13。")
PY

venv="$root/.venv"
python="$venv/bin/python"
requirements="$root/requirements-camera.txt"
mkdir -p "$venv"
# Serialize only bootstrap, so another start cannot race pip.
(
    flock -x 9
    if [[ ! -x "$python" ]] || ! "$python" -I -m pip --version >/dev/null 2>&1; then
        if ! python3 -m venv "$venv"; then
            echo '建立虛擬環境失敗。請確認目錄可寫，並安裝 sudo apt install python3-venv' >&2
            exit 1
        fi
    fi
    signature=$("$python" -I -c 'import hashlib, pathlib, sys
print(sys.implementation.cache_tag, hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$requirements")
    stamp="$venv/.camera-installed"
    verify_camera() {
        "$python" -I -c 'import cv2, numpy, onnxruntime as ort
if "CPUExecutionProvider" not in ort.get_available_providers():
    raise SystemExit("未找到 ONNX Runtime CPU 執行提供者。")'
    }
    if [[ ! -f "$stamp" || $(<"$stamp") != "$signature" ]] || ! verify_camera; then
        echo '正在安裝相機推論套件，首次執行需要網路。' >&2
        "$python" -I -m pip --disable-pip-version-check --no-cache-dir install --only-binary=:all: -r "$requirements"
        "$python" -I -m pip --disable-pip-version-check --no-cache-dir check
        verify_camera
        printf '%s\n' "$signature" > "$stamp"
    fi
) 9>"$venv/.setup.lock"

exec "$python" "$root/app.py" "$@"
