#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mode=()
if [[ "${1:-}" == "--background" ]]; then mode=(-d); fi
exec docker run "${mode[@]}" --rm --init --name soarm-hole-v1-live \
  --runtime=nvidia --network host --shm-size=256m --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e YOLO_CONFIG_DIR=/tmp/soarm-yolo -e OMP_NUM_THREADS=2 \
  -v "$PWD:/pilot:ro" -w /pilot --entrypoint python \
  "${SOARM_TRAIN_IMAGE:-sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069}" -u live_web.py
