#!/usr/bin/env bash
# Activate an installed release, or return to the original 18781 container.
set -euo pipefail
data=${SOARM_DATA_ROOT:-"$HOME/workspace/soarm-hole-v7-20261124"}
releases=${SOARM_RELEASES:-"$data/releases"}
port=${SOARM_PORT:-18781}
[[ "$port" =~ ^[0-9]+$ && "$port" -gt 0 && "$port" -lt 65536 ]] || exit 2
if [[ "$port" == 18781 ]]; then baseline=soarm-hole-v7-realtime-fp32
else baseline=${SOARM_BASELINE_CONTAINER:?Specify the baseline container for this isolated port}; fi
docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$baseline" | grep -Fx "SOARM_PORT=$port" >/dev/null
hard_angle=v8-hard-angle-fp32
target=${1:?Pass an installed commit hash, v8-hard-angle-fp32 or baseline}
installed_release_id() { [[ "$1" == "$hard_angle" || "$1" =~ ^[0-9a-f]{40}$ ]]; }
[[ "$target" == baseline ]] || installed_release_id "$target" || exit 2
mkdir -p "$releases"
exec 9>"$releases/.switch.lock"
flock -x 9
previous=baseline
if [[ -L "$releases/current" ]]; then
  previous=$(basename -- "$(readlink "$releases/current")")
  installed_release_id "$previous" || exit 2
fi
name_for() {
  case "$1" in
    baseline) echo "$baseline" ;;
    "$hard_angle") echo "soarm-hole-v8-realtime-fp32-$port" ;;
    *) echo "soarm-hole-v7-opt-${1:0:12}-$port" ;;
  esac
}
start_version() {
  if [[ "$1" == baseline ]]; then docker start "$(name_for baseline)" >/dev/null
  else SOARM_DATA_ROOT="$data" SOARM_PORT="$port" SOARM_CONTAINER="$(name_for "$1")" "$releases/$1/lowlatency/start.sh" >/dev/null; fi
}
ready() {
  python3 - "$1" "$port" <<'PY'
import json,sys,time
from urllib.request import urlopen
target=sys.argv[1]
model='v8-hard-angle-fp32' if target=='v8-hard-angle-fp32' else 'v7-rt-fp32'
base='http://127.0.0.1:'+sys.argv[2]
end=time.monotonic()+60
previous=None
while time.monotonic()<end:
    try:
        with urlopen(base+'/status',timeout=2) as r:
            status=json.load(r)
        if (status.get('revision') or 'baseline') != target or status['backend']!='pose-fp32.engine':
            raise ValueError('unexpected revision or backend')
        if target not in ('baseline','v8-hard-angle-fp32') and status.get('preview_backend') != 'pose.engine':
            raise ValueError('unexpected preview backend')
        with urlopen(base+'/video',timeout=3) as r:
            seq=int(r.headers['X-Camera-Seq'])
            jpeg=r.read()
            valid=jpeg.startswith(b'\xff\xd8') and jpeg.endswith(b'\xff\xd9')
            if r.headers['X-SOARM-Hole-Model']==model and valid and previous is not None and seq>previous and status['counts']['native']>0:
                sys.exit(0)
            previous=seq
    except (OSError,ValueError,KeyError,TypeError):
        pass
    time.sleep(.25)
sys.exit(base+' did not deliver two fresh frames for '+target)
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
echo "$port: $target"
