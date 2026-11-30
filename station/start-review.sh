#!/usr/bin/env bash
set -euo pipefail
station=$(cd -- "$(dirname -- "$0")" && pwd -P)
export SOARM_V7=$station/runtime/v7
exec /usr/bin/python3 -B -u "$station/runtime/v8/review_server.py"
