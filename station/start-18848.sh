#!/usr/bin/env bash
set -euo pipefail
export SOARM_FIELD_PORT=18848
exec "$(dirname -- "$0")/start-18847.sh" "$@"
