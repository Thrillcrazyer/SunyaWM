#!/usr/bin/env bash
# Train SunyaWM on DexMimicGen DrawerCleanup (25k steps, global batch 128, T=11).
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
    --run_name "${RUN_NAME:-sunyawm_drawer_T11_bs128_s25000}"
    --task drawer
    --num_steps 11
    --max_steps 25000
    --batch_size 64
    --lr 1e-4
    --sigreg_weight 0.09
    --num_workers 8
    --val_every 5000
    --save_every 25000
    "$@"
)

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY_RUN] ${LAUNCHER[*]} ${CMD[*]}"
else
    "${LAUNCHER[@]}" "${CMD[@]}"
fi
