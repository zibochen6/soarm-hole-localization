#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "$0")" && pwd)
pilot="$HOME/workspace/soarm-screw-inspection/data-collection/pilots/hole-v1"
photos="$HOME/workspace/soarm-screw-inspection/data-collection/photo-sessions/20261123-144541-f5bc8514"
v6="$HOME/workspace/soarm-hole-v6-20261124"
mounts=()
for f in live_predict.py left_plates.py locator.py track.py; do
  mounts+=(-v "$pilot/releases/v6-l25-r2/runtime/$f:/pilot/$f:ro")
done
exec docker run --rm --init --runtime=nvidia --network=none --cpus=4 --shm-size=256m \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e YOLO_CONFIG_DIR=/work/.ultralytics \
  -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e SOARM_PILOT=/pilot -e SOARM_SUPPORT=/v5 -e SOARM_V6=/v6 \
  -v "$root:/work" -v "$photos:/work/source-photos:ro" -v "$v6:/v6:ro" -v "$v6/support:/v5:ro" \
  -v "$pilot:/pilot:ro" "${mounts[@]}" -w /work --entrypoint /opt/venv/bin/python \
  sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069 -u "$@"
