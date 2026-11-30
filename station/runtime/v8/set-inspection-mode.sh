#!/usr/bin/env bash
# Switch the existing 18781 station. The marker and the two ledgers survive container restarts.
set -euo pipefail
case "${1:-}" in
  binary-pilot) wanted=binary-pilot ;;
  formal) wanted=formal ;;
  *) echo "Usage: $0 binary-pilot|formal" >&2; exit 2 ;;
esac
root=$(dirname -- "$(readlink -f -- "$0")")
name=soarm-hole-v8-realtime-fp32-18781
SOARM_PORT=18781 SOARM_CONTAINER="$name" SOARM_QUALIFICATION_TRIAL=0 "$root/start-live.sh" >/dev/null
exec 8<"$root"
flock -x 8
identity=$(docker inspect -f '{{index .Config.Labels "soarm.revision"}} {{index .Config.Labels "soarm.port"}} {{index .Config.Labels "soarm.inspection"}}' "$name")
[[ "$identity" == 'v8-hard-angle-fp32 18781 1' ]]
state=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/inspection-state"}}{{.Source}}{{end}}{{end}}' "$name")
[[ -n "$state" && -d "$state" ]]
marker="$state/station-mode"
previous=formal
if [[ -f "$marker" ]]; then previous=$(cat -- "$marker"); fi
[[ "$previous" == formal || "$previous" == binary-pilot ]]

write_mode() {
  local temporary
  temporary=$(mktemp "$state/.station-mode.XXXXXX")
  printf '%s\n' "$1" > "$temporary"
  mv -f -- "$temporary" "$marker"
}
ready() {
  curl -fsS --max-time 2 'http://127.0.0.1:18781/api/inspection' 2>/dev/null |
    python3 -c 'import json,sys
d=json.load(sys.stdin)
w=d["workflow"]
assert w.get("mode") == sys.argv[1].replace("-","_")
assert [len(d["catalog"][s]) for s in "LR"] == [26,27]
assert sys.argv[1] != "binary-pilot" or w["classifier_ready"] and not w["released"]' "$1" 2>/dev/null
}
if [[ "$wanted" == "$previous" ]] && ready "$wanted"; then echo "18781: $wanted"; exit 0; fi
rollback() {
  local rc=$?
  trap - EXIT INT TERM HUP
  if (( rc != 0 )); then
    write_mode "$previous"
    docker restart -t 4 "$name" >/dev/null
    echo "18781: restored $previous" >&2
  fi
  exit "$rc"
}
trap rollback EXIT
trap 'exit 130' INT TERM HUP
write_mode "$wanted"
docker restart -t 4 "$name" >/dev/null
for ((attempt=0; attempt<60; attempt++)); do
  if ready "$wanted"; then echo "18781: $wanted"; exit 0; fi
  sleep 1
done
docker logs --tail 12 "$name" >&2 || true
exit 1
