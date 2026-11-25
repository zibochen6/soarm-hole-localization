#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "$0")/.." && pwd)
data=${SOARM_DATA_ROOT:-"$HOME/workspace/soarm-hole-v7-20261124"}
if [[ ${SOARM_SCOPED_BASELINE:-0} == 1 || (${SOARM_ENGINE+x} && ${SOARM_ENGINE:-} != */pose-fp32.engine) ]]; then
  exec bash "$code/deploy/start-legacy.sh" "$@"
fi
if [[ -f "$code/.soarm-revision" ]]; then revision=$(cat "$code/.soarm-revision")
else revision=$(git -C "$code" rev-parse HEAD); fi
[[ "$revision" =~ ^[0-9a-f]{40}$ ]]
# Serialize inspect/create across concurrent launchers without writing to the data tree.
exec 8<"$data"
flock -x 8
port=${SOARM_PORT:-18781}
name=${SOARM_CONTAINER:-soarm-hole-v7-opt-${revision:0:12}-$port}
if docker container inspect "$name" >/dev/null 2>&1; then
  installed=$(docker inspect "$name" --format '{{index .Config.Labels "soarm.revision"}} {{index .Config.Labels "soarm.port"}}')
  [[ "$installed" == "$revision $port" ]] || { echo "Container belongs to another release or port: $name" >&2; exit 1; }
  exec docker start "$name"
fi
pilot=${SOARM_PILOT_ROOT:-"$HOME/workspace/soarm-screw-inspection/data-collection/pilots/hole-v1"}
mounts=()
bind() { mounts+=(--mount "type=bind,src=$1,dst=$2,readonly"); }
bind "$data" /work
bind "$data/lowlatency" /artifacts
review="$data/releases/evidence/$revision/results.json"
if [[ ! -f "$review" ]]; then review="$data/lowlatency/results.json"; fi
bind "$review" /release-results.json
bind "$code/lowlatency" /work/lowlatency
bind "$code/runtime" /work/runtime
bind "$code/lowlatency/scoped_predict.py" /work/runtime/v7_predict.py
bind "$code/lowlatency/schema.json" /work/schema.json
for f in selection.json guard-selection.json capture.py; do bind "$code/$f" "/work/$f"; done
bind "$pilot" /pilot
for f in live_web.py live_predict.py left_plates.py locator.py track.py; do bind "$code/dependencies/pilot/$f" "/pilot/$f"; done
engine=$data/lowlatency/engine/pose-fp32.engine
preview="$data/lowlatency/engine/pose.engine"
[[ $(sha256sum "$preview" | cut -d' ' -f1) == 2ca81fef02b2cdb5500b3eefe847f506796ee12ad7515098b3b9e7b0975215da ]]
expected=fcdaa6713c4932feab1686108b4438d1657f3eecd150810f6f70f8bfeb9d01ff
[[ -r "$engine" && $(sha256sum "$engine" | cut -d' ' -f1) == "$expected" ]] || { echo "Unexpected FP32 engine: $engine" >&2; exit 1; }
exec docker run -d --name "$name" --restart "${SOARM_RESTART:-unless-stopped}" --init --runtime=nvidia --network=host --cpus=4 --shm-size=256m \
  --label "soarm.revision=$revision" --label "soarm.port=$port" --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e YOLO_CONFIG_DIR=/tmp/ultralytics -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 \
  -e SOARM_PILOT=/pilot -e SOARM_PREVIEW_ENGINE=/artifacts/engine/pose.engine -e SOARM_ENGINE=/artifacts/engine/pose-fp32.engine -e SOARM_REVIEW_RESULTS=/release-results.json \
  -e "SOARM_REVISION=$revision" -e "SOARM_PORT=$port" "${mounts[@]}" -w /work --entrypoint /opt/venv/bin/python \
  sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069 -u lowlatency/live.py
