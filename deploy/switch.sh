#!/usr/bin/env bash
# Activate an installed release, or return to the original 18781 container.
set -euo pipefail
data=${SOARM_DATA_ROOT:-"$HOME/workspace/soarm-hole-v7-20261124"}
releases="$data/releases"
target=${1:?Pass an installed full commit hash or baseline}
[[ "$target" == baseline || "$target" =~ ^[0-9a-f]{40}$ ]] || exit 2
mkdir -p "$releases"
exec 9>"$releases/.switch.lock"
flock -x 9
previous=baseline
if [[ -L "$releases/current" ]]; then previous=$(basename -- "$(readlink "$releases/current")"); fi
name_for() {
  if [[ "$1" == baseline ]]; then echo soarm-hole-v7-realtime-fp32; else echo "soarm-hole-v7-opt-${1:0:12}-18781"; fi
}
start_version() {
  if [[ "$1" == baseline ]]; then docker start "$(name_for baseline)" >/dev/null
  else SOARM_DATA_ROOT="$data" SOARM_PORT=18781 SOARM_CONTAINER="$(name_for "$1")" "$releases/$1/lowlatency/start.sh" >/dev/null; fi
}
ready() {
  python3 - "$1" <<'PY'
import json,sys,time
from urllib.request import urlopen
target=sys.argv[1]
end=time.monotonic()+60
previous=None
while time.monotonic()<end:
    try:
        with urlopen('http://127.0.0.1:18781/status',timeout=2) as r:
            status=json.load(r)
        if (status.get('revision') or 'baseline') != target or status['backend']!='pose-fp32.engine':
            raise ValueError('unexpected revision or backend')
        with urlopen('http://127.0.0.1:18781/video',timeout=3) as r:
            seq=int(r.headers['X-Camera-Seq'])
            if r.headers['X-SOARM-Hole-Model']=='v7-rt-fp32' and r.read(2)==b'\xff\xd8' and previous is not None and seq>previous:
                sys.exit(0)
            previous=seq
    except (OSError,ValueError,KeyError,TypeError):
        pass
    time.sleep(.25)
sys.exit('18781 did not deliver two fresh frames for '+target)
PY
}
if [[ "$target" != baseline ]]; then
  [[ -x "$releases/$target/lowlatency/start.sh" && $(cat "$releases/$target/.soarm-revision") == "$target" ]]
fi
if [[ "$previous" == "$target" ]]; then start_version "$target"; ready "$target"; exit; fi
rollback() {
  trap - ERR INT TERM HUP
  docker stop --time 4 "$(name_for "$target")" >/dev/null 2>&1 || true
  start_version "$previous" && ready "$previous"
}
trap 'rc=$?; rollback; exit "$rc"' ERR
trap 'rollback; exit 130' INT TERM HUP
docker stop --time 5 "$(name_for "$previous")" >/dev/null
if ! start_version "$target" || ! ready "$target"; then rollback; exit 1; fi
if [[ "$target" == baseline ]]; then
  rm -f -- "$releases/current"
else
  ln -s -- "$target" "$releases/.current.$$"
  mv -Tf -- "$releases/.current.$$" "$releases/current"
fi
trap - ERR INT TERM HUP
echo "18781: $target"
