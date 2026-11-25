#!/usr/bin/env bash
set -euo pipefail
trial=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$trial")
exec 9>"$root/releases/.switch.lock"
flock -s 9
# The station launcher also serves the scoped comparison on 18780.
if [[ ${SOARM_SCOPED_BASELINE:-0} == 1 || ! -x "$root/releases/current/lowlatency/start.sh" ]]; then
  exec "$trial/start-baseline.sh" "$@"
fi
SOARM_DATA_ROOT="$root" exec "$root/releases/current/lowlatency/start.sh" "$@"
