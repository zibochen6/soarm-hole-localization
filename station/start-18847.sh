#!/usr/bin/env bash
set -euo pipefail

station=$(cd -- "$(dirname -- "$0")" && pwd -P)
port=${SOARM_FIELD_PORT:-18847}
case "$port" in
  18847) release=single-camera-18847-20261130 ;;
  18848) release=fixed-view-18848 ;;
  *) echo "未知的工位端口 $port" >&2; exit 2 ;;
esac
bundle="$HOME/.local/state/soarm-hole-v8/candidates/$release"
board="$bundle/qa/board.py"
lan_unit=soarm-$port-lan
lan_address=192.168.3.166:$port
url="http://$lan_address/?timing=1"

start_lan() {
  if ! systemctl --user is-active --quiet "$lan_unit.socket"; then
    systemd-run --user --collect --unit="$lan_unit" \
      --socket-property="ListenStream=$lan_address" \
      /lib/systemd/systemd-socket-proxyd 127.0.0.1:$port
  fi
  if [[ $(systemctl --user show --property=Listen --value "$lan_unit.socket") != "$lan_address (Stream)" ]]; then
    echo "工位的局域网监听地址应为 $lan_address" >&2
    return 1
  fi
  curl --noproxy '*' --fail --silent --show-error --max-time 5 --output /dev/null "$url"
}

case "${1:-start}" in
  start)
    python3 "$station/candidates/single-camera-18847/install.py" >/dev/null
    python3 "$board" live
    python3 - "$port" <<'PY_READY'
import json
import time
import sys
from urllib.error import URLError
from urllib.request import urlopen

start = time.monotonic()
expected = '8869a299c68f74b45b2feb42174ab84a606622c2fe8bfceb4fa5508acbca54a9'
while time.monotonic() - start < 75:
    try:
        with urlopen(f'http://127.0.0.1:{sys.argv[1]}/status', timeout=2) as response:
            status = json.load(response)
        if status.get('camera_seq') and status.get('classification', {}).get('model') == expected:
            break
    except (URLError, TimeoutError, ConnectionError):
        pass
    time.sleep(.4)
else:
    raise SystemExit(f'工位尚未收到已核对模型和相机帧，请查看 docker logs soarm-single-camera-{sys.argv[1]}')
PY_READY
    start_lan
    printf '%s\n' "$url"
    ;;
  stop)
    if systemctl --user is-active --quiet "$lan_unit.socket" ||
      systemctl --user is-active --quiet "$lan_unit.service"; then
      systemctl --user stop "$lan_unit.socket" "$lan_unit.service"
    fi
    if docker container inspect "soarm-single-camera-$port" >/dev/null 2>&1; then
      python3 "$board" stop-live
    fi
    ;;
  status)
    curl --noproxy '*' --fail --silent --show-error --max-time 3 http://127.0.0.1:$port/status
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
