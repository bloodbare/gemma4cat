#!/usr/bin/env bash
# Compatibilitat amb comandes anteriors: redirigeix a launch_4xh100.sh (4x H100 per defecte).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NUM_GPUS="${NUM_GPUS:-4}"
exec bash "${SCRIPT_DIR}/launch_4xh100.sh" "$@"
