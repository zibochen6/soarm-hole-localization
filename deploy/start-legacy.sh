#!/usr/bin/env bash
set -euo pipefail
trial=${SOARM_DATA_ROOT:-"$HOME/workspace/soarm-hole-v7-20261124"}/lowlatency
root=$(dirname -- "$trial")
if [[ ${SOARM_SCOPED_BASELINE:-0} != 1 && -s "$trial/engine/pose-fp32.engine" ]]; then
  SOARM_ENGINE=${SOARM_ENGINE-/work/lowlatency/engine/pose-fp32.engine}
fi
if [[ ${SOARM_ENGINE:-} == */pose-fp32.engine ]]; then
  name=${SOARM_CONTAINER:-soarm-hole-v7-realtime-fp32}
elif [[ -n ${SOARM_ENGINE:-} ]]; then
  name=${SOARM_CONTAINER:-soarm-hole-v7-realtime-fp16}
else
  name=${SOARM_CONTAINER:-soarm-hole-v7-lowlatency}
fi
port=${SOARM_PORT:-18781}
if docker container inspect "$name" >/dev/null 2>&1; then exec docker start "$name"; fi
pilot="$HOME/workspace/soarm-screw-inspection/data-collection/pilots/hole-v1"
v6="$HOME/workspace/soarm-hole-v6-20261124"
photos="$HOME/workspace/soarm-screw-inspection/data-collection/photo-sessions/20261123-144541-f5bc8514"
mounts=()
for f in live_predict.py left_plates.py locator.py track.py; do
  mounts+=(-v "$pilot/releases/v6-l25-r2/runtime/$f:/pilot/$f:ro")
done
entry=lowlatency/live.py
if [[ ${SOARM_SCOPED_BASELINE:-0} == 1 ]]; then
  entry=runtime/shadow_web.py
  mounts+=(-v "$trial/baseline.html:/pilot/live.html:ro")
fi
mounts+=(-v "$trial/schema.json:/work/schema.json:ro" -v "$trial/scoped_predict.py:/work/runtime/v7_predict.py:ro")
engine=()
if [[ -n ${SOARM_ENGINE:-} ]]; then engine+=(-e "SOARM_ENGINE=$SOARM_ENGINE"); fi
exec docker run -d --name "$name" --restart unless-stopped --init --runtime=nvidia --network=host --cpus=4 --shm-size=256m \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e YOLO_CONFIG_DIR=/tmp/ultralytics \
  -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e SOARM_PILOT=/pilot -e SOARM_SUPPORT=/v5 -e SOARM_V6=/v6 -e SOARM_PORT="$port" \
  -v "$root:/work:ro" -v "$trial:/work/lowlatency" -v "$photos:/work/source-photos:ro" -v "$v6:/v6:ro" -v "$v6/support:/v5:ro" \
  -v "$pilot:/pilot:ro" "${mounts[@]}" "${engine[@]}" -w /work --entrypoint /opt/venv/bin/python \
  sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069 -u "$entry"
