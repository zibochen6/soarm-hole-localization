#!/usr/bin/env bash
set -euo pipefail

station=$(cd -- "$(dirname -- "$0")" && pwd -P)
bundle="$HOME/.local/state/soarm-hole-v8/candidates/single-camera-18847-20261130"
board="$bundle/qa/board.py"
lan_unit=soarm-18847-lan
lan_address=192.168.3.166:18847
url="http://$lan_address/?timing=1"

start_lan() {
  if ! systemctl --user is-active --quiet "$lan_unit.socket"; then
    systemd-run --user --collect --unit="$lan_unit" \
      --socket-property="ListenStream=$lan_address" \
      /lib/systemd/systemd-socket-proxyd 127.0.0.1:18847
  fi
  if [[ $(systemctl --user show --property=Listen --value "$lan_unit.socket") != "$lan_address (Stream)" ]]; then
    echo "18847 的局域网监听地址应为 $lan_address" >&2
    return 1
  fi
  curl --noproxy '*' --fail --silent --show-error --max-time 5 --output /dev/null "$url"
}

case "${1:-start}" in
  start)
    selected_port=18847
    if [[ -f "/home/seeed/workspace/soarm-52-aug-20261201/rollout/$selected_port/active" ]]; then
      python3 "/home/seeed/workspace/soarm-52-aug-20261201/rollout/deploy.py" start "$selected_port"
      export SOARM_EXPECTED_POLICY="ef4e15a91e29d54b4d298a8a3c399418a9c6ae5d2073c1118b19402074c86314"
    else
      python3 "$station/candidates/single-camera-18847/install.py" >/dev/null
      python3 "$board" live
      export SOARM_EXPECTED_POLICY="8869a299c68f74b45b2feb42174ab84a606622c2fe8bfceb4fa5508acbca54a9"
    fi
    python3 - <<'PY_READY'
import json
import time
from urllib.error import URLError
from urllib.request import urlopen

start = time.monotonic()
import os
expected = os.environ['SOARM_EXPECTED_POLICY']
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
    start_lan
    printf '%s\n' "$url"
    ;;
  stop)
    if systemctl --user is-active --quiet "$lan_unit.socket" ||
      systemctl --user is-active --quiet "$lan_unit.service"; then
      systemctl --user stop "$lan_unit.socket" "$lan_unit.service"
    fi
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
