#!/usr/bin/env bash
set -euo pipefail

jetson=seeed@192.168.3.166
port=18781
url="http://127.0.0.1:$port/"
ssh_options=(-o BatchMode=yes -o ConnectTimeout=5)

ssh "${ssh_options[@]}" "$jetson" '~/workspace/soarm-hole-v7-20261124/lowlatency/start.sh'
if ! lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null; then
  ssh "${ssh_options[@]}" -fNT -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L "127.0.0.1:$port:127.0.0.1:$port" "$jetson"
fi

for attempt in {1..30}; do
  if curl -fsS --max-time 2 -D - -o /dev/null "$url" 2>/dev/null |
      grep -qi '^X-SOARM-Hole-Model: v7-rt-fp32'; then
    if [[ ${1:-} != --check ]]; then open "$url"; fi
    printf 'SOARM 实时定位已就绪 %s\n' "$url"
    exit 0
  fi
  sleep 1
done
printf '18781 未返回预期的 SOARM 服务。请检查 Jetson 启动日志和 Mac 端口占用。\n' >&2
exit 1
