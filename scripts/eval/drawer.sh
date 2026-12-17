#!/usr/bin/env bash
# Evaluate SunyaWM on DexMimicGen DrawerCleanup (offset 50 / budget 100, 3 seeds x 50 episodes).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-GNU}"
CKPT="${CKPT:-runs/sunyawm_drawer_T11_bs128_s25000/best.pt}"
SEEDS="${SEEDS:-42,0,1}"
TAGS="${TAGS:-verify_n32_min_top4,verify_n32_dynslot_top4}"
DRY_RUN="${DRY_RUN:-0}"

if [[ -d "${REPO_ROOT}/.venv" ]]; then
    UV_RUN=(uv run --no-sync)
else
    UV_RUN=(uv run)
fi

CMD=(
    "${UV_RUN[@]}" python eval/eval_benchmark.py
    --task drawer
    --ckpt "${CKPT}"
    --seeds "${SEEDS}"
    --tags "${TAGS}"
    "$@"
)

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY_RUN] ${CMD[*]}"
else
    "${CMD[@]}"
fi
