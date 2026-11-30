#!/bin/sh
set -eu
project=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH='' cd -- "$project/../.." && pwd)
action=${1:-help}
if [ "$#" -gt 0 ]; then shift; fi
paths="$project/src:$root/tmp/datasets/soarm-hole-v8"
if [ "$(uname -s)" = Darwin ]; then
    if [ "$action" = train ]; then
        echo 'SOARM 模型训练仅允许在 NVIDIA Jetson 上执行。请使用板端训练包。' >&2
        exit 2
    fi
    py=${SOARM_TRAIN_PYTHON:-"$root/tmp/datasets/soarm-hole-v5-model/.venv/bin/python"}
    if [ ! -x "$py" ]; then py="$project/.venv/bin/python"; fi
    overlay=$(mktemp -d)
    trap 'rm -rf "$overlay"' EXIT
    ln -s "${SOARM_OPENCV_MODULE:-$project/.venv/lib/python3.10/site-packages/cv2}" "$overlay/cv2"
    paths="$overlay:$paths"
else
    py=${SOARM_TRAIN_PYTHON:-python3}
fi
export PYTHONPATH="$paths${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
case "$action" in
    train) "$py" "$project/src/train_binary_collection.py" "$@" ;;
    collect) "$py" "$project/src/binary_collection_rounds.py" "$@" ;;
    assess) "$py" "$project/src/assess_binary_collection.py" "$@" ;;
    report) "$py" "$project/src/report_binary_collection.py" "$@" ;;
    test) "$py" -m unittest discover -s "$root/tmp/datasets/soarm-hole-v8" -p 'test_*.py' "$@" ;;
    *) echo 'run-binary.sh train|collect|assess|report|test [arguments]' ;;
esac
