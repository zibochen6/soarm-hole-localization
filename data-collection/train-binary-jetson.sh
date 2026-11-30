#!/usr/bin/env bash
# Run from the extracted, checksummed training kit on the target Jetson.
set -euo pipefail
bundle=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ $(uname -s) != Linux || $(uname -m) != aarch64 ]]; then
    echo 'SOARM 模型训练仅允许在 NVIDIA Jetson 上执行。' >&2
    exit 2
fi
dt=/sys/firmware/devicetree/base
if [[ ! -r "$dt/compatible" ]]; then dt=/proc/device-tree; fi
if [[ ! -r "$dt/model" || ! -r "$dt/compatible" ]] || ! tr '\0' '\n' < "$dt/compatible" | grep -i 'nvidia,tegra' >/dev/null; then
    echo '未读到 NVIDIA Tegra 硬件标识。' >&2
    exit 2
fi
(cd "$bundle" && sha256sum --quiet -c SHA256SUMS)
result_root=${SOARM_BINARY_RESULTS:-"$bundle/results"}
mkdir -p "$result_root"
result=$(mktemp -d "$(cd "$result_root" && pwd)/run-XXXXXXXX")
printf '本轮板端输出 %s\n' "$result"
mounts=()
args=()
if [[ $# -gt 0 ]]; then
    if [[ $# != 2 || $1 != --development || ! -f $2 ]]; then
        echo 'train-on-jetson.sh [--development /path/to/development.zip]' >&2
        exit 2
    fi
    dev=$(realpath -- "$2")
    mounts+=(-v "$dev:/development.zip:ro")
    args+=(--extra-snapshot /development.zip)
fi
image=${SOARM_TRAIN_IMAGE:-sha256:19d0ad6e354d1d21c8a6e34c7ef37e5a0f1e21e6ddcac7449639ea4fdc211069}
docker run --rm --pull=never --init --runtime=nvidia --network=none --cpus=4 --shm-size=256m \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/work/torch-cache \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=2 \
    -e PYTHONPATH=/work/workspace/soarm-screw-inspection/src:/work/tmp/datasets/soarm-hole-v8 \
    -v "$dt:/run/soarm-device-tree:ro" -v "$bundle:/work:ro" -v "$result:/result" "${mounts[@]}" \
    --entrypoint /bin/bash -w /work "$image" -ec '
        set -o pipefail
        py=/opt/venv/bin/python
        "$py" -c "import json; from binary_training_host import training_environment; print(json.dumps(training_environment()))" | tee /result/device.json
        "$py" -m unittest discover -s tmp/datasets/soarm-hole-v8 -p "test_*.py" -v 2>&1 | tee /result/tests.log
        "$py" workspace/soarm-screw-inspection/src/train_binary_collection.py \
            tmp/datasets/soarm-presence-binary/20261126-first --out /result/candidate --epochs 18 --delta-l2 .001 "$@" \
            2>&1 | tee /result/training.log
    ' bash "${args[@]}"
