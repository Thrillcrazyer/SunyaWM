"""Model, dataset, and training settings for SunyaWM."""

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

MODEL_NAME = "SunyaWM"

REPO_ROOT = Path(__file__).resolve().parent
_DEFAULT_SWM_HOME = Path("/workspace/swm_home") if Path("/workspace/swm_home").exists() else (Path.home() / ".stable-wm")
SWM_HOME = Path(os.environ.get("STABLEWM_HOME", str(_DEFAULT_SWM_HOME)))
_DEFAULT_PUSHT_DIR = Path("/workspace/data_ext/pusht") if Path("/workspace/data_ext/pusht").exists() else (SWM_HOME / "datasets")
PUSHT_DATA_DIR = Path(os.environ.get("PUSHT_DATA_DIR", str(_DEFAULT_PUSHT_DIR)))


def _resolve_pusht_h5() -> str:
    for candidate in (
        PUSHT_DATA_DIR / "pusht_expert_train.h5",
        SWM_HOME / "datasets" / "pusht_expert_train.h5",
        SWM_HOME / "datasets" / "pusht.h5",
    ):
        if candidate.exists():
            return str(candidate)
    return str(SWM_HOME / "datasets" / "pusht_expert_train.h5")


@dataclass
class ModelConfig:
    # Shared vision encoder trained from scratch
    vit_size: str = "tiny"
    patch_size: int = 14
    img_size: int = 224
    vit_embed_dim: int = 192
    world_dim: int = 192
    proj_hidden_dim: int = 2048

    # Temporal grid: T world tokens [W_0..W_{T-1}] + T action blocks [A_0..A_{T-1}]
    # The first T-1 action blocks span (T-1) * frameskip environment steps.
    num_steps: int = 6
    frameskip: int = 5
    raw_action_dim: int = 2

    # Joint Bidirectional Diffusion Transformer (AdaLN-Zero Rectified Flow)
    d_model: int = 384
    depth: int = 6
    heads: int = 6
    mlp_dim: int = 1536
    dropout: float = 0.05
    # Mamba-3-style temporal + action-driven cumulative RoPE base frequency
    rope_base: float = 100.0

    # SIGReg projection and quadrature settings
    sigreg_knots: int = 17
    sigreg_num_proj: int = 1024

    @property
    def frame_latent_dim(self) -> int:
        return self.world_dim  # one CLS token per frame

    @property
    def action_block_dim(self) -> int:
        return self.frameskip * self.raw_action_dim


TASK_SPECS = {
    "pusht": {
        "h5_path": _resolve_pusht_h5(),
        "raw_action_dim": 2,
        "goal_offsets_exclude": [25],
        "use_mmap": True,
    },
    "tworoom": {
        "h5_path": str(SWM_HOME / "datasets" / "tworoom.h5"),
        "raw_action_dim": 2,
        "goal_offsets_exclude": [25, 100],
        "use_mmap": False,
    },
    "reacher": {
        "h5_path": str(SWM_HOME / "datasets" / "reacher.h5"),
        "raw_action_dim": 2,
        "goal_offsets_exclude": [25],
        "use_mmap": False,
    },
    "cube": {
        "h5_path": str(SWM_HOME / "datasets" / "cube.h5"),
        "raw_action_dim": 5,
        "goal_offsets_exclude": [25],
        "use_mmap": False,
    },
    "puzzle": {
        "h5_path": str(SWM_HOME / "datasets" / "puzzle_expert.h5"),
        "raw_action_dim": 5,
        "goal_offsets_exclude": [25],
        "use_mmap": False,
    },
    "drawer": {
        "h5_path": str(SWM_HOME / "datasets" / "drawer.h5"),
        "raw_action_dim": 22,
        "goal_offsets_exclude": [50],
        "use_mmap": False,
    },
}


@dataclass
class DataConfig:
    task: str = "pusht"
    data_dir: str = str(PUSHT_DATA_DIR)
    h5_name: str = "pusht_expert_train.h5"
    pixels_npy: str = "pixels_u8.npy"
    meta_npz: str = "meta.npz"
    num_steps: int = 6
    frameskip: int = 5

    # Validation includes the evaluation episodes held out from training.
    seed: int = 3072
    lewm_eval_seed: int = 42
    lewm_eval_num: int = 50
    lewm_goal_offset: int = 25
    extra_val_episodes: int = 450

    # Masking mode probabilities
    prob_goal_inpaint: float = 0.30   # Only the initial and goal states are visible.
    prob_forward: float = 0.25        # Show a state prefix and all actions.
    prob_inverse: float = 0.15        # Show all states and mask all actions.
    prob_random_holes: float = 0.30   # Mask random state and action slots.

    # Fraction of goal examples that repeat the goal state through the final slot.
    prob_clamped_goal: float = 0.50


@dataclass
class TrainConfig:
    run_name: str = "sunyawm_pusht_20k"
    output_dir: str = str(REPO_ROOT / "runs")
    seed: int = 3072

    batch_size: int = 64  # Batch size per GPU
    num_workers: int = 6
    max_steps: int = 20000
    warmup_steps: int = 1000
    lr: float = 1e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    precision: str = "bf16"
    ema_decay: float = 0.995

    # Loss weights
    world_loss_weight: float = 1.0
    action_loss_weight: float = 1.0
    sigreg_weight: float = 0.09
    prob_t_zero: float = 0.15    # Probability of sampling pure noise at t=0.

    # Logging & checkpointing
    log_every: int = 100
    val_every: int = 2000
    val_batches: int = 30
    save_every: int = 5000
    samples_per_epoch: int = 200000

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self) -> dict:
        return asdict(self)
