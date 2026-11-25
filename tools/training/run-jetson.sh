#!/usr/bin/env bash
set -eu
code=$(cd -- "$(dirname -- "$0")" && pwd)
root=${SOARM_DATA_ROOT:-"$HOME/workspace/soarm-hole-v7-20261124"}
project="$HOME/workspace/soarm-screw-inspection/data-collection"
photos="$project/photo-sessions/20261123-144541-f5bc8514"
weights="$project/pilots/hole-v1/releases/v6-l25-r2/best.pt"
mkdir -p "$root/.ultralytics/Ultralytics" "$root/source-photos"
exec docker run -d --init --runtime=nvidia --network=none --cpus=4 --shm-size=256m \
  --name soarm-hole-v7-train-20261124 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -e YOLO_CONFIG_DIR=/work/.ultralytics -e PYTHONUNBUFFERED=1 -w /work \
  -v "$code/train_jetson.py:/work/train_jetson.py:ro" -v "$root:/work" -v "$photos:/work/source-photos:ro" -v "$weights:/initial.pt:ro" \
  --entrypoint /opt/venv/bin/python sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069 -u train_jetson.py
