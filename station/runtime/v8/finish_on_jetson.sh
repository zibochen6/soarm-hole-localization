#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
while docker ps --format '{{.Names}}' | grep -qx soarm-hard-continuation; do sleep 10; done
test -s training/hardcases-40/weights/last.pt
bash launch.sh final-select select_model.py >final-select.log 2>&1
python3 freeze.py
if ! python3 -c 'import json,sys;sys.exit(0 if json.load(open("frozen.json"))["use_19th_epoch"] else 1)'; then
  bash launch.sh final-engine engine_build.py >final-engine.log 2>&1
  for variant in weights both; do
    bash launch.sh "final-hard-$variant" probe.py "$variant" --weights /trial/pose-fp32.engine >"final-hard-$variant.log" 2>&1
    bash launch.sh "final-cold-$variant" evaluate_trial.py "$variant" photos val >"final-cold-$variant.log" 2>&1
  done
fi
for variant in baseline rules weights both; do
  bash launch.sh "accept-$variant" evaluate_trial.py "$variant" archive hard independent-playback blind >"accept-$variant.log" 2>&1
done
python3 publish.py
