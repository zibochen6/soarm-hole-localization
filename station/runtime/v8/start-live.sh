#!/usr/bin/env bash
set -euo pipefail
root=$(dirname -- "$(readlink -f -- "$0")")
exec 8<"$root"
flock -x 8
port=${SOARM_PORT:-18781}
name=${SOARM_CONTAINER:-soarm-hole-v8-realtime-fp32-$port}
state=${SOARM_STATE_DIR:-$HOME/.local/state/soarm-hole-v8/$port}
entry=candidate_live.py
mount=/inspection-state
if [[ ${SOARM_QUALIFICATION_TRIAL:-0} == 1 ]]; then
  port=18786
  name=soarm-hole-v8-qualification-18786
  state="$HOME/.local/state/soarm-hole-v8/qualification-18786"
  mount=/qualification-state
  entry=acceptance_trial.py
fi
backup=
if docker container inspect "$name" >/dev/null 2>&1; then
  installed=$(docker inspect --format '{{index .Config.Labels "soarm.revision"}} {{index .Config.Labels "soarm.port"}}' "$name")
  [[ "$installed" == "v8-hard-angle-fp32 $port" ]] || { echo "Unexpected service on $name" >&2; exit 1; }
  if [[ $(docker inspect --format '{{index .Config.Labels "soarm.inspection"}}' "$name") == 1 ]]; then
    exec docker start "$name"
  fi
  backup="$name-before-checklist-$(date +%s)"
fi
umask 077
mkdir -p -- "$state"
if [[ -n $backup ]]; then
  docker stop -t 4 "$name" >/dev/null
  docker rename "$name" "$backup" || { docker start "$name"; exit 1; }
fi
# The stopped v7 container retains the exact camera and reference mounts used in validation.
start_service(){
  docker run -d --name "$name" --restart unless-stopped --init --runtime=nvidia --network=host --cpus=4 --shm-size=256m \
  --label "soarm.revision=v8-hard-angle-fp32" --label "soarm.port=$port" \
  --label soarm.inspection=1 -v "$state:$mount:rw" -e "SOARM_INSPECTION_STATE=$mount" \
  --volumes-from soarm-hole-v7-realtime-fp32:ro -v "$root:/trial:ro" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mpl -e YOLO_CONFIG_DIR=/tmp/soarm \
  -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 \
  -e SOARM_PILOT=/pilot -e SOARM_SUPPORT=/v5 -e SOARM_V6=/v6 -e "SOARM_PORT=$port" \
  -w /trial --entrypoint /opt/venv/bin/python \
  sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069 -u "$entry"
}
if start_service; then
  for ((attempt=0; attempt<60; attempt++)); do
    if curl -fsS --max-time 1 "http://127.0.0.1:$port/api/inspection" 2>/dev/null |
       python3 -c 'import json,sys; x=json.load(sys.stdin); assert [len(x["catalog"][s]) for s in "LR"] == [26,27]' 2>/dev/null; then
      exit 0
    fi
    sleep 1
  done
fi
docker logs --tail 15 "$name" >&2 || true
if [[ -n $backup ]]; then
  if docker container inspect "$name" >/dev/null 2>&1; then
    docker stop -t 3 "$name" >/dev/null || true
    docker rename "$name" "$name-failed-$(date +%s)"
  fi
  docker rename "$backup" "$name"
  docker start "$name"
fi
exit 1
