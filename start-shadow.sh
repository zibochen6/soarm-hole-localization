#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
export SOARM_SCOPED_BASELINE=1 SOARM_CONTAINER=soarm-hole-v7-scoped SOARM_PORT=18780
exec "$root/lowlatency/start.sh"
