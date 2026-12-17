#!/usr/bin/env bash
# Evaluate SunyaWM across all seven paper benchmark settings.
# Usage:
#   bash scripts/eval_all.sh
#   TASKS="pusht tworoom_25 tworoom_100" bash scripts/eval_all.sh
#   DRY_RUN=1 bash scripts/eval_all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS="${TASKS:-pusht tworoom_25 tworoom_100 reacher cube puzzle drawer}"

for task in ${TASKS}; do
    echo "============================================================"
    echo "Evaluating SunyaWM: ${task}"
    echo "============================================================"
    bash "${SCRIPT_DIR}/eval/${task}.sh" "$@"
done
