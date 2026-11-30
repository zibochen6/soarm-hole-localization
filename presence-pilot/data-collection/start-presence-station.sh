#!/usr/bin/env bash
set -euo pipefail
runtime="$(cd "$(dirname "$0")/.." && pwd)"
pilot="${SOARM_HOLE_PILOT:-/home/seeed/workspace/soarm-screw-inspection/data-collection/pilots/hole-v1}"
data="${SOARM_PRESENCE_DATA:-$runtime/presence-data}"
image="${SOARM_TRAIN_IMAGE:-sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069}"
mkdir -p "$data/manual"
flags=(--rm --init --runtime=nvidia --network host --shm-size=256m --user "$(id -u):$(id -g)"
  -e TORCH_HOME=/data/torch-cache -e YOLO_CONFIG_DIR=/tmp/soarm-presence-yolo -e OMP_NUM_THREADS=2
  -e SOARM_HOLE_PILOT=/pilot -v "$pilot:/pilot:ro" -v "$runtime:/app:ro" -v "$data:/data"
  -w /app/src --entrypoint python)
if [[ -n ${SOARM_POSE_WEIGHTS:-} || -n ${SOARM_POSE_SCHEMA:-} ]]; then
  : "${SOARM_POSE_WEIGHTS:?指定新版定位权重}" "${SOARM_POSE_SCHEMA:?同时指定与权重配套的孔槽清单}"
  test -f "$SOARM_POSE_WEIGHTS" && test -f "$SOARM_POSE_SCHEMA" || { echo '定位权重或孔槽清单不存在' >&2; exit 1; }
  flags+=(-v "$SOARM_POSE_WEIGHTS:/pose/best.pt:ro" -v "$SOARM_POSE_SCHEMA:/pose/schema.json:ro"
          -e SOARM_POSE_WEIGHTS=/pose/best.pt -e SOARM_POSE_SCHEMA=/pose/schema.json)
fi
if [[ ${1:-} == --model ]]; then
  shift
  exec docker run "${flags[@]}" "$image" -u presence_model.py --data /data "$@"
fi
if [[ ${1:-} == --background ]]; then flags+=(-d); shift; fi
exec docker run "${flags[@]}" --name "${SOARM_PRESENCE_NAME:-soarm-presence-pilot}" "$image" \
  -u presence_station.py --data /data "$@"
