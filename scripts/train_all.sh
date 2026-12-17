#!/usr/bin/env bash
# Train SunyaWM on all six paper environments.
# Usage:
#   bash scripts/train_all.sh
#   TASKS="pusht tworoom" bash scripts/train_all.sh
#   DRY_RUN=1 bash scripts/train_all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS="${TASKS:-pusht tworoom reacher cube puzzle drawer}"

for task in ${TASKS}; do
    echo "============================================================"
    echo "Training SunyaWM: ${task}"
    echo "============================================================"
    bash "${SCRIPT_DIR}/train/${task}.sh" "$@"
done
