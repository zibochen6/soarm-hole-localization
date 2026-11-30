#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
exec docker run --rm -d --init --runtime=nvidia --network=host --cpus=4 --shm-size=256m \
  --name soarm-hard-frozen-preview --volumes-from soarm-hole-v7-realtime-fp32:ro -v "$root:/trial:ro" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mpl -e YOLO_CONFIG_DIR=/tmp/soarm \
  -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 \
  -e SOARM_PILOT=/pilot -e SOARM_SUPPORT=/v5 -e SOARM_V6=/v6 \
  -w /trial --entrypoint /opt/venv/bin/python sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069 -u candidate_live.py
