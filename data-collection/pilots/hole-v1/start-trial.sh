#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mode=()
if [[ "${1:-}" == "--background" ]]; then mode=(-d); fi
release="${SOARM_HOLE_RELEASE:-}"
if [[ ! ${SOARM_HOLE_RELEASE+x} && -L releases/current ]]; then
  release="$PWD/releases/current"
fi
release_mounts=()
model_version=v1
if [[ -n "$release" ]]; then
  release=$(cd -- "$release" && pwd -P)
  for file in best.pt schema.json; do
    if [[ ! -s "$release/$file" ]]; then
      echo "Missing model release file: $release/$file" >&2
      exit 1
    fi
  done
  model_version=${release##*/}
  release_mounts=(
    -v "$release/best.pt:/pilot/runs/groups/weights/best.pt:ro"
    -v "$release/schema.json:/pilot/schema.json:ro"
  )
  if [[ -d "$release/runtime" ]]; then
    for file in live_predict.py left_plates.py locator.py track.py live_web.py live.html; do
      if [[ ! -s "$release/runtime/$file" ]]; then
        echo "Incomplete runtime: $release/runtime/$file" >&2
        exit 1
      fi
      release_mounts+=(-v "$release/runtime/$file:/pilot/$file:ro")
    done
  fi
fi
exec docker run "${mode[@]}" --rm --init --name "${SOARM_HOLE_CONTAINER:-soarm-hole-v1-live}" \
  --runtime=nvidia --network host --shm-size=256m --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e YOLO_CONFIG_DIR=/tmp/soarm-yolo -e OMP_NUM_THREADS=2 \
  -e "SOARM_HOLE_PORT=${SOARM_HOLE_PORT:-18773}" -e "SOARM_HOLE_MODEL_VERSION=$model_version" \
  -v "$PWD:/pilot:ro" "${release_mounts[@]}" -w /pilot --entrypoint python \
  "${SOARM_TRAIN_IMAGE:-sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069}" -u live_web.py
