#!/usr/bin/env bash
# Historical commands keep their original /work layout. Release tests write into a separate run.
set -euo pipefail
code=$(cd -- "$(dirname -- "$0")" && pwd)
data=${SOARM_DATA_ROOT:-"$HOME/workspace/soarm-hole-v7-20261124"}
pilot=${SOARM_PILOT_ROOT:-"$HOME/workspace/soarm-screw-inspection/data-collection/pilots/hole-v1"}
photos=${SOARM_PHOTOS:-"$HOME/workspace/soarm-screw-inspection/data-collection/photo-sessions/20261123-144541-f5bc8514"}
v6=${SOARM_V6_ROOT:-"$HOME/workspace/soarm-hole-v6-20261124"}
mounts=()
bind() { mounts+=(--mount "type=bind,src=$1,dst=$2,readonly"); }
release=false
case "${1:-}" in lowlatency/evaluate_release.py|lowlatency/occlusion.py|lowlatency/validate_backends.py) release=true;; esac
if "$release"; then
  : "${SOARM_EVAL_OUTPUT:?Set a separate output directory for release evaluation}"
  mkdir -p "$SOARM_EVAL_OUTPUT"; output=$(cd "$SOARM_EVAL_OUTPUT" && pwd -P)
  case "$output/" in "$data/"*|"$code/"*) echo 'Choose an output directory outside evidence and source trees' >&2; exit 2;; esac
  bind "$data" /work
  mounts+=(--mount "type=bind,src=$output,dst=/work/lowlatency")
  # Python resolves __file__ inside /work; artifacts written beside the test runner go to output.
  for f in "$code"/lowlatency/*.py; do cp "$f" "$output/"; done
  cp "$code/lowlatency/schema.json" "$output/schema.json"
  for f in baseline-photos.json baseline-video.json; do
    [[ -f "$output/$f" ]] || cp "$data/lowlatency/$f" "$output/$f"
  done
  bind "$code/runtime" /work/runtime
  bind "$code/lowlatency/scoped_predict.py" /work/runtime/v7_predict.py
  bind "$code/lowlatency/schema.json" /work/schema.json
  bind "$data/lowlatency/engine" /engines
  for f in "$code"/dependencies/pilot/*.py; do bind "$f" "/pilot/$(basename -- "$f")"; done
  for f in evaluate.py train.py; do bind "$code/dependencies/v5/$f" "/v5/$f"; done
  mounts+=(-e SOARM_ENGINE=/engines/pose-fp32.engine -e SOARM_EVAL_ENGINE_DIR=/engines)
  if [[ "$1" != lowlatency/validate_backends.py ]]; then
    mounts+=(-e SOARM_PREVIEW_ENGINE=/engines/pose.engine)
  fi
else
  mounts+=(--mount "type=bind,src=$data,dst=/work")
  for f in live_predict.py left_plates.py locator.py track.py; do bind "$pilot/releases/v6-l25-r2/runtime/$f" "/pilot/$f"; done
fi
for f in "$code"/tools/review/*.py; do
  file=$(basename -- "$f"); if [[ -f "$data/$file" ]]; then bind "$f" "/work/$file"; fi
done
bind "$photos" /work/source-photos
bind "$v6" /v6
bind "$v6/support" /v5
bind "$pilot" /pilot
exec docker run --rm --init --runtime=nvidia --network=none --cpus=4 --shm-size=256m \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e YOLO_CONFIG_DIR=/tmp/ultralytics \
  -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e SOARM_DATA_ROOT=/work -e SOARM_PILOT=/pilot -e SOARM_SUPPORT=/v5 -e SOARM_V6=/v6 \
  "${mounts[@]}" -w /work --entrypoint /opt/venv/bin/python \
  sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069 -u "$@"
