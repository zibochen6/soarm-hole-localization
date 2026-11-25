#!/usr/bin/env bash
set -euo pipefail

jetson=seeed@192.168.3.166
port=18781
url="http://127.0.0.1:$port/"
ssh_options=(-o BatchMode=yes -o IPQoS=none -o ConnectTimeout=5)

model=$(ssh "${ssh_options[@]}" "$jetson" '
  set -e
  station="$HOME/workspace/soarm-hole-v7-20261124"
  "$station/lowlatency/start.sh" >/dev/null
  case "$(readlink "$station/releases/current" || true)" in
    v8-hard-angle-fp32) echo v8-hard-angle-fp32 ;;
    *) echo v7-rt-fp32 ;;
  esac')
if ! lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null; then
  ssh "${ssh_options[@]}" -fNT -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L "127.0.0.1:$port:127.0.0.1:$port" "$jetson"
fi

for attempt in {1..30}; do
  if curl -fsS --max-time 2 -D - -o /dev/null "$url" 2>/dev/null |
      tr -d '\r' | grep -Fxi "X-SOARM-Hole-Model: $model" >/dev/null; then
    if [[ ${1:-} != --check ]]; then open "$url"; fi
    printf 'SOARM %s 实时定位已就绪 %s\n' "$model" "$url"
    exit 0
  fi
  sleep 1
done
printf '18781 未返回预期的 SOARM 服务。请检查 Jetson 启动日志和 Mac 端口占用。\n' >&2
exit 1
