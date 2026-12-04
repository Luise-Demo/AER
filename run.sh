#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
project_python="${WORK_PROJECT_PYTHON:-python3}"
exec "$project_python" "$@"
