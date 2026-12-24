<div align="center">

<h1>SunyaWM: <br> Dissolving Platonic Forms into Co-Arising State–Action Flow</h1>

[Taekhyun Park](https://thrillcrazyer.github.io)<sup>1</sup>, [Minseop Kim](https://scholar.google.com/citations?user=ycx-lMoAAAAJ&hl=ko)<sup>2</sup>, [Sunghyun Sim](https://wdslab.github.io/)<sup>3</sup>, [Hyerim Bae](https://pnubaelab.github.io/)<sup>2†</sup>

<sup>1</sup>Department of Data Science, Pusan National University &nbsp; <sup>2</sup>Department of Industrial Engineering, Pusan National University &nbsp; <sup>3</sup>Department of AI Convergence Engineering, Changwon National University &nbsp; <sup>†</sup>Corresponding author

[![Paper](https://img.shields.io/badge/Paper-arXiv:2612.38982-b31b1b)](https://arxiv.org/abs/2612.38982)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb)](https://thrillcrazyer.github.io/SunyaWM)
[![Huggingface](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/Thrillcrazyer/SunyaWM)

</div>

Official implementation of **SunyaWM**. Rollout videos, interactive figures, and full results are on the [project page](https://thrillcrazyer.github.io/SunyaWM).

---

## Overview

Visual world models often assume a *Platonic* premise: recovering an action-independent state suffices for control, so static metrics such as effective rank and linear decodability should track planning success. We instead find a **Rank–Control Paradox**: on Reacher, LeWM decodes kinematics almost perfectly and has 8× higher effective rank, yet trails SunyaWM in zero-hint control.

<p align="center">
  <img src="assets/platonic_vs_sunya.png" alt="Platonic WM: state first, action later. SunyaWM: states and actions co-arise." width="92%">
</p>

**SunyaWM** is an end-to-end relational world-action model trained from raw pixels. It plans by completing a trajectory, not by searching over one.

<p align="center">
  <img src="assets/three_ways_to_plan.png" alt="Same two images, three ways to plan: LeWM searches with CEM, Fu's LeWAM backpropagates with a horizon hint, SunyaWM solves one joint completion." width="92%">
</p>

The design follows two ideas from Madhyamaka philosophy, each mapped to one component:

<p align="center">
  <img src="https://thrillcrazyer.github.io/images/SunyaWM/concepts.png" alt="Emptiness and dependent origination, the conceptual basis of SunyaWM" width="62%">
</p>

- **Emptiness (*śūnyatā*) → SIGReg.** A Siamese ViT-Tiny encodes each frame into one 192-d token, regularized toward an isotropic Gaussian. Actions are standardized to the same scale.
- **Dependent origination (*pratītyasamutpāda*) → 4-mode masked Rectified Flow.** One 6-layer bidirectional DiT denoises arbitrary masked mixtures of world tokens and action blocks: goal-conditioned inpainting (30%), forward dynamics (25%), inverse dynamics (15%), and random holes (30%).
- **Mutual Phase-Coupled Attention.** Queries and keys are rotated by a phase that accumulates the actions between two states, so attention depends on what was done, not only on elapsed time.
- **Backprop-free planning.** Pin the current frame and the goal, sample 32 joint plans in one ODE solve, replay each plan forward with the same network to verify it, and execute. No CEM search, no test-time BPTT, and no hint of how many steps remain.

<p align="center">
  <img src="https://thrillcrazyer.github.io/images/SunyaWM/framework.png" alt="SunyaWM during training and planning" width="92%">
</p>

```text
Row W (World):  [ W_0    MASK   W_2    MASK   W_4    W_5 ]   ~ N(0, I) via Siamese ViT-Tiny + SIGReg
Row A (Action): [ A_0    A_1    MASK   A_3    MASK   A_5 ]   ~ N(0, I) via StandardScaler
```

### Results

Zero-hint success rate (%), mean over 3 evaluation seeds (150 episodes per setting). In the zero-hint setting a planner sees only the current and goal images. Every baseline is retrained on the same datasets, leakage-free splits, and frame budgets.

| Benchmark (offset / budget) | LeWM (CEM) | Fu's LeWAM Policy | Fu's LeWAM Plan | Hegde's LeWAM | DINOv2 UWM | DINOv2 Diffuser | **SunyaWM** |
|---|---:|---:|---:|---:|---:|---:|---:|
| PushT (25 / 50) | 79.3 | 77.3 | 78.7 | 59.3 | 81.3 | 88.7 | **95.3** |
| TwoRoom (25 / 50) | 84.0 | 94.7 | **100.0** | 94.0 | 98.0 | **100.0** | **100.0** |
| TwoRoom (100 / 150) | 8.0 | 96.7 | **98.7** | 93.3 | 85.3 | 93.3 | 98.0 |
| Cube (25 / 50) | 40.7 | 52.7 | 54.7 | 62.7 | 98.0 | 99.3 | **100.0** |
| Puzzle 3×3 (25 / 50) | 16.0 | 39.3 | 46.0 | 64.7 | 70.7 | 80.7 | **96.0** |
| Reacher (25 / 50) | 76.7 | 24.7 | 24.0 | 97.3 | 64.0 | 83.3 | **99.3** |
| DrawerCleanup (50 / 100) | 6.7 | **58.7** | 35.3 | 14.7 | 41.3 | 50.7 | 47.3 |
| **Mean over 7 settings** | 44.5 | 63.4 | 62.5 | 69.4 | 76.9 | 85.1 | **90.8** |

With an oracle horizon hint, SunyaWM reaches 92.5% against 81.4% for Fu's LeWAM Plan.

<p align="center">
  <img src="https://thrillcrazyer.github.io/images/SunyaWM/latent_plan.png" alt="Imagined versus executed latent plans for SunyaWM and LeWM on PushT" width="92%">
</p>

**Imagination vs. reality.** In open-loop PushT plans, LeWM's CEM ends farther from the goal than it imagined in 93% of plans (9.3× at the median), while SunyaWM reaches 0.92× of its imagined distance.

---

## Installation


```bash
git clone https://github.com/Thrillcrazyer/SunyaWM.git
cd SunyaWM

sudo apt-get update && sudo apt-get install -y libegl1 libgl1 zstd   # headless MuJoCo rendering, dataset decompression

# Install uv if needed: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

`uv sync` installs Python 3.11, PyTorch, `stable-worldmodel`, MuJoCo (`3.8.1`), OGBench, `robosuite`, and the LeWAM environment wrappers for PushT, TwoRoom, Reacher, Cube, and Puzzle 3×3.

If you also want to evaluate **DrawerCleanup**, install `robomimic` and `dexmimicgen` without overriding the locked dependencies:

```bash
uv pip install --no-deps "robomimic @ git+https://github.com/ARISE-Initiative/robomimic@9ce0651"
git clone --depth 1 https://github.com/NVlabs/dexmimicgen third_party/dexmimicgen
uv pip install --no-deps -e third_party/dexmimicgen
```

```bash
export STABLEWM_HOME=/path/to/swm_home   # dataset root (default: ~/.stable-wm)
export MUJOCO_GL=egl                     # headless GPU rendering
export MKL_THREADING_LAYER=GNU           # avoids MKL/OpenMP conflicts with PyTorch
```

### Datasets

All datasets are HDF5 files hosted in the [LeWAM simulation data collection](https://huggingface.co/collections/LeWAM/lewam-simulation-data). Download and decompress them into `$STABLEWM_HOME/datasets/`:

```bash
mkdir -p "$STABLEWM_HOME/datasets" && cd "$STABLEWM_HOME/datasets"

fetch() {  # fetch <hf-dataset-name> <output.h5>
  hf download "LeWAM/$1" --repo-type dataset --local-dir "./tmp_$1"
  if ls ./tmp_$1/*.h5.zst >/dev/null 2>&1; then
    zstd -d --long=27 ./tmp_$1/*.h5.zst -o "$2"   # most datasets ship as .h5.zst
  else
    mv ./tmp_$1/*.h5 "$2"                         # TwoRoom ships as a plain .h5
  fi
}

fetch lewam-pusht   pusht_expert_train.h5
fetch lewam-tworoom tworoom.h5
fetch lewam-reacher reacher.h5 && ln -sf reacher.h5 reacher_policy.h5
fetch lewam-cube    cube.h5
fetch lewam-puzzle  puzzle_expert.h5
fetch lewam-drawer  drawer.h5
```

Training excludes evaluation episodes. Datasets with a predefined validation split use it for evaluation. Otherwise, the split follows the benchmark seeds and goal offsets for each task.

---

## Training

One model is trained per environment with `train.py`.

```bash
# 2-GPU DDP, global batch size 256 (paper recipe)
uv run --no-sync torchrun --nproc_per_node=2 train.py \
    --run_name sunyawm_pusht_bs256_s40000 \
    --task pusht \
    --max_steps 40000 \
    --batch_size 128 \
    --lr 1.4e-4 \
    --sigreg_weight 0.045 \
    --num_workers 8 --val_every 4000 --save_every 20000
```

`--batch_size` is per GPU. Change `--task`, `--max_steps`, and `--run_name` for the other environments:

| `--task` | Environment | Steps | Global batch | Grid length `T` |
|---|---|---:|---:|---:|
| `pusht` | PushT | 40,000 | 256 | 6 |
| `tworoom` | TwoRoom (both goal offsets) | 20,000 | 256 | 6 |
| `reacher` | Reacher | 40,000 | 256 | 6 |
| `cube` | OGBench Cube | 40,000 | 256 | 6 |
| `puzzle` | OGBench Puzzle 3×3 | 40,000 | 256 | 6 |
| `drawer` | DexMimicGen DrawerCleanup | 25,000 | 128 | 11 |

DrawerCleanup uses a longer grid and a smaller batch:

```bash
uv run --no-sync torchrun --nproc_per_node=2 train.py \
    --run_name sunyawm_drawer_T11_bs128_s25000 \
    --task drawer \
    --num_steps 11 \
    --max_steps 25000 \
    --batch_size 64 \
    --lr 1e-4 \
    --sigreg_weight 0.09 \
    --num_workers 8 --val_every 5000 --save_every 25000
```

On a single GPU, run `uv run --no-sync python train.py` with the same arguments (or `NPROC=1 bash scripts/train/pusht.sh`). The SIGReg statistic scales linearly with the global batch size, so use `--lr 1e-4 --sigreg_weight 0.09` at global batch size 128 and `--lr 1.4e-4 --sigreg_weight 0.045` at 256.

Checkpoints (`best.pt`, `latest.pt`, `ckpt_<step>.pt`) are written to `runs/<run_name>/`. Weights & Biases logging turns on when you are logged in; pass `--no_wandb` to disable it.

Ready-to-run scripts for every environment live in `scripts/train/` (or run all six in sequence):

```bash
# Single environment
bash scripts/train/pusht.sh

# All six environments
bash scripts/train_all.sh
```

---

## Evaluation

Evaluate a trained checkpoint with `eval/eval_benchmark.py`, run from the repository root. It loads the EMA weights and reports zero-hint (`verify_min`) and oracle-hint (`verify`) success over three seeds, 50 episodes each:

```bash
uv run --no-sync python eval/eval_benchmark.py \
    --task pusht \
    --ckpt runs/sunyawm_pusht_bs256_s40000/best.pt \
    --seeds 42,0,1 \
    --tags verify_n32_min_top4,verify_n32_dynslot_top4
```

`--task` takes `pusht`, `tworoom_lewm` (offset 25), `tworoom` (offset 100), `reacher`, `cube`, `puzzle`, or `drawer`. Both TwoRoom settings use the checkpoint trained with `--task tworoom`.

Per-benchmark evaluation scripts live in `scripts/eval/` (or evaluate all seven settings in sequence):

```bash
# Single benchmark
bash scripts/eval/pusht.sh

# All seven benchmark settings
bash scripts/eval_all.sh
```

---

## Acknowledgments

This code builds on the following projects. We thank their authors for releasing code, data, and checkpoints.

- [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) and [LeWorldModel (LeWM)](https://github.com/lucas-maes/le-wm): environments, the evaluation protocol, and the LeWM baseline.
- [LeWAM](https://github.com/MinghaoFu/lewam) (Fu et al.): environment wrappers, datasets, and the LeWAM baseline.
- [LeJEPA](https://github.com/galilai-group/lejepa): the SIGReg regularizer.
- [Mamba-3](https://arxiv.org/abs/2603.15569): the data-dependent rotary phase that inspired Mutual Phase-Coupled Attention.
- [OGBench](https://github.com/seohongpark/ogbench) and [DexMimicGen](https://github.com/NVlabs/dexmimicgen): the Cube, Puzzle, and DrawerCleanup tasks.
- [DINOv2](https://github.com/facebookresearch/dinov2), [DINO-WM](https://github.com/gaoyuezhou/dino_wm), [Unified World Models](https://github.com/WEIRDLabUW/unified-world-model), and [Diffuser](https://github.com/jannerm/diffuser): the frozen-feature baselines.

## Citation

```bibtex
@misc{park2026sunyawm,
  title         = {SunyaWM: Dissolving Platonic Forms into Co-Arising State-Action Flow},
  author        = {Park, Taekhyun and Kim, Minseop and Sim, Sunghyun and Bae, Hyerim},
  year          = {2026},
  eprint        = {2612.38982},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.38982}
}
```
