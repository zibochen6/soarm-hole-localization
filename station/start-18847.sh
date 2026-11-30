#!/usr/bin/env bash
set -euo pipefail

station=$(cd -- "$(dirname -- "$0")" && pwd -P)
bundle="$HOME/.local/state/soarm-hole-v8/candidates/single-camera-18847-20261130"
board="$bundle/qa/board.py"
url='http://127.0.0.1:18847/?timing=1'

case "${1:-start}" in
  start)
    python3 "$station/candidates/single-camera-18847/install.py" >/dev/null
    python3 "$board" live
    python3 - <<'PY_READY'
import json
import time
from urllib.error import URLError
from urllib.request import urlopen

start = time.monotonic()
expected = '8869a299c68f74b45b2feb42174ab84a606622c2fe8bfceb4fa5508acbca54a9'
while time.monotonic() - start < 75:
    try:
        with urlopen('http://127.0.0.1:18847/status', timeout=2) as response:
            status = json.load(response)
        if status.get('camera_seq') and status.get('classification', {}).get('model') == expected:
            break
    except (URLError, TimeoutError, ConnectionError):
        pass
    time.sleep(.4)
else:
    raise SystemExit('18847 尚未收到已核对模型和相机帧，请在 Jetson 查看 docker logs soarm-single-camera-18847')
PY_READY
    printf '%s\n' "$url"
    ;;
  stop)
    if docker container inspect soarm-single-camera-18847 >/dev/null 2>&1; then
      python3 "$board" stop-live
    fi
    ;;
  status)
    curl --noproxy '*' --fail --silent --show-error --max-time 3 http://127.0.0.1:18847/status
    printf '\n'
    ;;
  check)
    python3 "$bundle/qa/field_smoke.py"
    ;;
  *)
    echo '用法: station/start-18847.sh [start|stop|status|check]' >&2
    exit 2
    ;;
esac
