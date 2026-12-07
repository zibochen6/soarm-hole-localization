#!/usr/bin/env bash
set -euo pipefail

station=$(cd -- "$(dirname -- "$0")" && pwd -P)
project=$(dirname -- "$station")
exec 8<"$station"
flock -x 8

port=${SOARM_PORT:-18781}
name=${SOARM_CONTAINER:-soarm-hole-v8-realtime-fp32-$port}
state=${SOARM_STATE_DIR:-$HOME/.local/state/soarm-hole-v8/$port}
if [[ "$port" == 18781 && "$name" == soarm-hole-v8-realtime-fp32-18781 && "$state" == "$HOME/.local/state/soarm-hole-v8/18781" && -f "/home/seeed/workspace/soarm-52-aug-20261201/rollout/18781/active" ]]; then
  exec python3 "/home/seeed/workspace/soarm-52-aug-20261201/rollout/deploy.py" start 18781
fi
v8=$station/runtime/v8
v7=$station/runtime/v7
v6=$station/runtime/v6
pilot=$project/data-collection/pilots/hole-v1
release=$pilot/releases/v6-l25-r2/runtime
source_photos=$project/data-collection/photo-sessions/20261123-144541-f5bc8514
image=sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069

if docker container inspect "$name" >/dev/null 2>&1; then
  installed=$(docker inspect --format '{{index .Config.Labels "soarm.revision"}} {{index .Config.Labels "soarm.port"}}{{range .Mounts}}{{if eq .Destination "/trial"}} {{.Source}}{{end}}{{end}}' "$name")
  [[ "$installed" == "v8-hard-angle-fp32 $port $v8" ]] || {
    echo "Unexpected container configuration for $name" >&2
    exit 1
  }
  if [[ $(docker inspect --format '{{.State.Running}}' "$name") == true ]]; then exit 0; fi
  exec docker start "$name"
fi
umask 077
mkdir -p -- "$state"
mounts=()
add_mount() {
  local source=$1 destination=$2 mode=$3
  [[ -e "$source" ]] || { echo "Missing station dependency: $source" >&2; exit 1; }
  mounts+=(-v "$source:$destination:$mode")
}
add_mount "$v8" /trial ro
add_mount "$pilot" /pilot ro
for name_py in track live_predict left_plates locator; do
  add_mount "$release/$name_py.py" "/pilot/$name_py.py" ro
done
add_mount "$v6" /v6 ro
add_mount "$v6/support" /v5 ro
add_mount "$v7" /work ro
add_mount "$v7/lowlatency" /work/lowlatency ro
add_mount "$v7/lowlatency/scoped_predict.py" /work/runtime/v7_predict.py ro
add_mount "$v7/lowlatency/schema.json" /work/schema.json ro
add_mount "$source_photos" /work/source-photos ro
add_mount "$state" /inspection-state rw
exec docker run -d --name "$name" --restart unless-stopped --init --runtime=nvidia --network=host \
  --cpus=4 --shm-size=256m --user "$(id -u):$(id -g)" \
  --label soarm.revision=v8-hard-angle-fp32 --label "soarm.port=$port" --label soarm.inspection=1 \
  "${mounts[@]}" -e SOARM_INSPECTION_STATE=/inspection-state -e "SOARM_PORT=$port" \
  -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mpl -e YOLO_CONFIG_DIR=/tmp/soarm -e PYTHONDONTWRITEBYTECODE=1 \
  -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e SOARM_PILOT=/pilot -e SOARM_SUPPORT=/v5 -e SOARM_V6=/v6 \
  -w /trial --entrypoint /opt/venv/bin/python "$image" -u candidate_live.py
