#!/usr/bin/env bash
# Train SunyaWM on OGBench Puzzle 3x3 (40k steps, global batch 256, T=6).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-GNU}"
NPROC="${NPROC:-2}"
DRY_RUN="${DRY_RUN:-0}"

if [[ -d "${REPO_ROOT}/.venv" ]]; then
    UV_RUN=(uv run --no-sync)
else
    UV_RUN=(uv run)
fi

if [[ "${NPROC}" -gt 1 ]]; then
    LAUNCHER=("${UV_RUN[@]}" torchrun --nproc_per_node="${NPROC}" --standalone)
else
    LAUNCHER=("${UV_RUN[@]}" python)
fi

CMD=(
    train.py
    --run_name "${RUN_NAME:-sunyawm_puzzle_bs256_s40000}"
    --task puzzle
    --max_steps 40000
    --batch_size 128
    --lr 1.4e-4
    --sigreg_weight 0.045
    --num_workers 8
    --val_every 4000
    --save_every 20000
    "$@"
)

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY_RUN] ${LAUNCHER[*]} ${CMD[*]}"
else
    "${LAUNCHER[@]}" "${CMD[@]}"
fi
