"""Episode splits, action normalization, and masked trajectories for SunyaWM."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import hdf5plugin  # noqa: F401  registers Blosc compression for H5 datasets
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from config import DataConfig, TASK_SPECS


def get_lewm_eval_episodes(
    h5_path: Path,
    seed: int = 42,
    num_eval: int = 50,
    goal_offset_steps: int = 25,
) -> np.ndarray:
    """Return unique episode IDs from the sampled LeWM evaluation windows."""
    with h5py.File(h5_path, "r") as f:
        ep_idx = f["episode_idx"][:]
        step_idx = f["step_idx"][:]
        ep_len = f["ep_len"][:]

    max_start = ep_len - goal_offset_steps - 1
    valid_mask = step_idx <= max_start[ep_idx]
    valid_indices = np.nonzero(valid_mask)[0]

    g = np.random.default_rng(seed)
    chosen = np.sort(valid_indices[g.choice(len(valid_indices) - 1, size=num_eval, replace=False)])
    return np.unique(ep_idx[chosen])


def build_episode_splits(cfg: DataConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return training, validation, and evaluation IDs. Validation includes evaluation."""
    data_dir = Path(cfg.data_dir)
    meta = np.load(data_dir / cfg.meta_npz)
    num_episodes = len(meta["ep_len"])

    # Reserve evaluation episodes across the benchmark and legacy seeds.
    eval_set = set()
    for eval_seed in (cfg.lewm_eval_seed, 0, 1, 43, 44):
        eps_s = get_lewm_eval_episodes(
            data_dir / cfg.h5_name,
            seed=eval_seed,
            num_eval=cfg.lewm_eval_num,
            goal_offset_steps=cfg.lewm_goal_offset,
        )
        eval_set.update(eps_s.tolist())
    lewm_eval_eps = np.sort(np.array(sorted(eval_set), dtype=np.int64))

    remaining = np.array([e for e in range(num_episodes) if e not in eval_set], dtype=np.int64)
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(remaining)

    target_val_total = max(len(lewm_eval_eps), cfg.extra_val_episodes + cfg.lewm_eval_num)
    extra_needed = max(0, target_val_total - len(lewm_eval_eps))
    val_extra = remaining[:extra_needed]
    val_eps = np.sort(np.concatenate([lewm_eval_eps, val_extra]))
    train_eps = np.sort(remaining[extra_needed:])
    return train_eps, val_eps, lewm_eval_eps


def compute_action_stats(cfg: DataConfig, train_eps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-dim mean and std strictly on training episodes (matching LeWM StandardScaler)."""
    meta = np.load(Path(cfg.data_dir) / cfg.meta_npz)
    actions = meta["action"]
    ep_len = meta["ep_len"]
    ep_off = meta["ep_offset"]

    chunks = [actions[ep_off[e] : ep_off[e] + ep_len[e]] for e in train_eps]
    train_a = np.concatenate(chunks, axis=0)
    valid = train_a[~np.isnan(train_a).any(axis=-1)]
    mean = valid.mean(axis=0).astype(np.float32)  # (2,)
    std = valid.std(axis=0).astype(np.float32)    # (2,)
    return mean, std


class PushTJointMaskedDataset(Dataset):
    """Memory-mapped PushT windows with goal, forward, inverse, or random masking."""

    def __init__(
        self,
        cfg: DataConfig,
        episodes: np.ndarray,
        action_mean: np.ndarray,
        action_std: np.ndarray,
        length: int,
        fixed_mode: int | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.cfg = cfg
        self.episodes = np.asarray(episodes, dtype=np.int64)
        self.action_mean = np.asarray(action_mean, dtype=np.float32)
        self.action_std = np.asarray(action_std, dtype=np.float32)
        self.length = int(length)
        self.fixed_mode = fixed_mode
        self.base_seed = seed

        data_dir = Path(cfg.data_dir)
        meta = np.load(data_dir / cfg.meta_npz)
        self.actions = np.asarray(meta["action"], dtype=np.float32)
        self.ep_len = np.asarray(meta["ep_len"], dtype=np.int64)
        self.ep_off = np.asarray(meta["ep_offset"], dtype=np.int64)
        self.pixels_path = str(data_dir / cfg.pixels_npy)
        self._pixels = None

        self.T = cfg.num_steps
        self.fs = cfg.frameskip
        self.min_span = self.T * self.fs  # Include the final action block after the last state.

        valid_ep = self.ep_len[self.episodes] > self.min_span + 1
        self.episodes = self.episodes[valid_ep]
        ep_weights = (self.ep_len[self.episodes] - self.min_span).astype(np.float64)
        self.ep_cdf = np.cumsum(ep_weights / ep_weights.sum())
        self.ep_cdf[-1] = 1.0

    def _get_pixels(self) -> np.ndarray:
        if self._pixels is None:
            self._pixels = np.load(self.pixels_path, mmap_mode="r")
        return self._pixels

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + idx) if self.fixed_mode is not None else np.random.default_rng()

        u = rng.random()
        ep_i = int(np.searchsorted(self.ep_cdf, u))
        ep_id = int(self.episodes[min(ep_i, len(self.episodes) - 1)])
        ep_l = int(self.ep_len[ep_id])
        ep_s = int(self.ep_off[ep_id])

        T = self.T
        fs = self.fs

        # Choose masking mode
        if self.fixed_mode is not None:
            mode = self.fixed_mode
        else:
            r = rng.random()
            p0 = self.cfg.prob_goal_inpaint
            p1 = p0 + self.cfg.prob_forward
            p2 = p1 + self.cfg.prob_inverse
            if r < p0:
                mode = 0
            elif r < p1:
                mode = 1
            elif r < p2:
                mode = 2
            else:
                mode = 3

        # Optionally repeat an earlier goal through the last frame.
        use_clamped = (mode == 0) and (self.fixed_mode is None) and (rng.random() < self.cfg.prob_clamped_goal)

        max_t0 = ep_l - self.min_span - 1
        t0 = int(rng.integers(0, max_t0 + 1))

        pixels = self._get_pixels()

        if use_clamped:
            # Hold the state at step G and pad subsequent actions with zeros.
            horizon = (T - 1) * fs
            G = int(rng.integers(1, horizon + 1))
            frame_steps = [min(k * fs, G) for k in range(T)]
            obs_imgs = np.stack(
                [np.ascontiguousarray(pixels[ep_s + t0 + s].transpose(2, 0, 1)) for s in frame_steps],
                axis=0,
            )  # (T, 3, H, W)

            raw_acts = np.zeros((T * fs, 2), dtype=np.float32)
            raw_acts[:G] = self.actions[ep_s + t0 : ep_s + t0 + G]
            norm_acts = ((raw_acts - self.action_mean) / self.action_std).reshape(T, fs * 2)

            # Only the initial and final states are visible.
            w_mask = np.ones(T, dtype=bool)
            w_mask[0] = False
            w_mask[T - 1] = False
            a_mask = np.ones(T, dtype=bool)
        else:
            # Sample a full window without goal padding.
            obs_imgs = np.stack(
                [np.ascontiguousarray(pixels[ep_s + t0 + k * fs].transpose(2, 0, 1)) for k in range(T)],
                axis=0,
            )  # (T, 3, H, W)
            raw_acts = self.actions[ep_s + t0 : ep_s + t0 + T * fs]  # (T*fs, 2)
            norm_acts = ((raw_acts - self.action_mean) / self.action_std).reshape(T, fs * 2)

            w_mask = np.zeros(T, dtype=bool)
            a_mask = np.zeros(T, dtype=bool)

            if mode == 0:
                # Goal-conditioned inpainting: W_0 and W_k (k in 1..T-1) visible; all other W & all A masked
                k_goal = T - 1 if self.fixed_mode is not None else int(rng.integers(1, T))
                w_mask[:] = True
                w_mask[0] = False
                w_mask[k_goal] = False
                a_mask[:] = True
            elif mode == 1:
                # Forward World Dynamics: W_0..W_c visible + all A visible; future W_{c+1..T-1} masked
                c = 1 if self.fixed_mode is not None else int(rng.integers(0, T - 1))  # 0..T-2
                w_mask[c + 1 :] = True
                a_mask[:] = False
            elif mode == 2:
                # Inverse Dynamics: all W visible; all A masked
                w_mask[:] = False
                a_mask[:] = True
            else:
                # Mask state and action slots independently.
                p_w = float(rng.uniform(0.25, 0.75))
                p_a = float(rng.uniform(0.25, 0.85))
                w_mask = rng.random(T) < p_w
                a_mask = rng.random(T) < p_a
                # Guarantee at least 1 W is visible (anchor) and at least 1 W & 1 A are masked
                if w_mask.all():
                    w_mask[int(rng.integers(0, T))] = False
                if not w_mask.any():
                    w_mask[int(rng.integers(0, T))] = True
                if not a_mask.any():
                    a_mask[int(rng.integers(0, T))] = True

        return {
            "pixels": torch.from_numpy(obs_imgs),            # uint8 (T, 3, H, W)
            "actions": torch.from_numpy(norm_acts),          # float32 (T, fs * 2)
            "w_mask": torch.from_numpy(w_mask),              # bool (T,), True for masked states
            "a_mask": torch.from_numpy(a_mask),              # bool (T,), True for masked actions
            "mode_id": torch.tensor(mode, dtype=torch.long),
        }


def _has_pusht_mmap(cfg: DataConfig) -> bool:
    data_dir = Path(cfg.data_dir)
    return (data_dir / cfg.meta_npz).is_file() and (data_dir / cfg.pixels_npy).is_file()


def build_task_episode_splits(cfg: DataConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hold validation and evaluation episodes out of the training split."""
    if cfg.task == "pusht" and _has_pusht_mmap(cfg):
        return build_episode_splits(cfg)

    spec = TASK_SPECS[cfg.task]
    h5_path = Path(spec["h5_path"])
    with h5py.File(h5_path, "r") as f:
        ep_col = "episode_idx" if "episode_idx" in f else "ep_idx"
        ep_idx = f[ep_col][:]
        step_idx = f["step_idx"][:]
        ep_len = f["ep_len"][:]
        is_val = f["is_val"][:] if "is_val" in f else None

    if is_val is not None:
        # Use the provided validation split for evaluation.
        val_eps = np.flatnonzero(is_val).astype(np.int64)
        return np.flatnonzero(~is_val).astype(np.int64), val_eps, val_eps

    num_episodes = len(ep_len)
    eval_set = set()
    # Collect evaluation episodes for every goal offset used by this task.
    for offset in spec["goal_offsets_exclude"]:
        max_start = ep_len - offset - 1
        valid_mask = (step_idx <= max_start[ep_idx]) & (max_start[ep_idx] >= 0)
        valid_indices = np.nonzero(valid_mask)[0]
        if len(valid_indices) - 1 < cfg.lewm_eval_num:
            continue
        eval_seeds = (42, 0, 1) if num_episodes < 500 else (42, 0, 1, 43, 44)
        for eval_seed in eval_seeds:
            g = np.random.default_rng(eval_seed)
            chosen = np.sort(valid_indices[g.choice(len(valid_indices) - 1, size=cfg.lewm_eval_num, replace=False)])
            eval_set.update(ep_idx[chosen].tolist())

    eval_eps = np.sort(np.array(sorted(eval_set), dtype=np.int64))
    remaining = np.array([e for e in range(num_episodes) if e not in eval_set], dtype=np.int64)
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(remaining)

    max_val_cap = max(len(eval_eps), min(500, int(0.15 * num_episodes)))
    target_val_total = max(len(eval_eps), max_val_cap)
    extra_needed = max(0, target_val_total - len(eval_eps))
    val_extra = remaining[:extra_needed]
    val_eps = np.sort(np.concatenate([eval_eps, val_extra]))
    train_eps = np.sort(remaining[extra_needed:])
    return train_eps, val_eps, eval_eps


def compute_task_action_stats(cfg: DataConfig, train_eps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-dim action mean/std strictly on training episodes for any task."""
    if cfg.task == "pusht" and _has_pusht_mmap(cfg):
        return compute_action_stats(cfg, train_eps)

    spec = TASK_SPECS[cfg.task]
    h5_path = Path(spec["h5_path"])
    with h5py.File(h5_path, "r") as f:
        actions = np.asarray(f["action"][:], dtype=np.float32)
        ep_len = np.asarray(f["ep_len"][:], dtype=np.int64)
        ep_off = np.asarray(f["ep_offset"][:], dtype=np.int64)

    chunks = [actions[ep_off[e] : ep_off[e] + ep_len[e]] for e in train_eps]
    train_a = np.concatenate(chunks, axis=0)
    valid = train_a[~np.isnan(train_a).any(axis=-1)]
    mean = valid.mean(axis=0).astype(np.float32)
    # Optional floor keeps near-constant dims of bounded action spaces from exploding after standardization
    std = np.maximum(valid.std(axis=0).astype(np.float32), spec.get("action_std_floor", 1e-6))
    return mean, std


class H5EpisodePoolDataset(Dataset):
    """Sample windows from a per-worker pool of HDF5 episodes to reuse decompressed frames."""

    def __init__(
        self,
        cfg: DataConfig,
        episodes: np.ndarray,
        action_mean: np.ndarray,
        action_std: np.ndarray,
        length: int,
        fixed_mode: int | None = None,
        seed: int = 0,
        pool_size: int = 48,
        reuse_per_ep: int = 24,
    ):
        super().__init__()
        self.cfg = cfg
        self.h5_path = str(TASK_SPECS[cfg.task]["h5_path"])
        self.episodes = np.asarray(episodes, dtype=np.int64)
        self.action_mean = np.asarray(action_mean, dtype=np.float32)
        self.action_std = np.asarray(action_std, dtype=np.float32)
        self.action_dim = int(self.action_mean.shape[0])
        self.length = int(length)
        self.fixed_mode = fixed_mode
        self.base_seed = int(seed)
        self.pool_size = int(pool_size)
        self.reuse_per_ep = int(reuse_per_ep)

        with h5py.File(self.h5_path, "r") as f:
            self.actions = np.asarray(f["action"][:], dtype=np.float32)
            self.ep_len = np.asarray(f["ep_len"][:], dtype=np.int64)
            self.ep_off = np.asarray(f["ep_offset"][:], dtype=np.int64)
            # Sparse observations: frame k of episode e = pixels[obs_off[e] + k] = obs at step k * obs_interval
            self.iv = int(f.attrs.get("obs_interval", 1))
            sparse = "obs_offset" in f
            self.obs_off = np.asarray(f["obs_offset"][:], dtype=np.int64) if sparse else self.ep_off
            self.obs_len = np.asarray(f["obs_len"][:], dtype=np.int64) if sparse else self.ep_len

        self.T = cfg.num_steps
        self.fs = cfg.frameskip
        self.min_span = self.T * self.fs
        if self.fs % self.iv != 0:
            raise ValueError(f"frameskip={self.fs} must be a multiple of obs_interval={self.iv}")

        # Last valid start: T*fs actions after t0 (+1 slack) and the frame at t0 + (T-1)*fs must be stored
        self.max_t0 = np.minimum(
            self.ep_len - self.min_span - 1, (self.obs_len - 1) * self.iv - (self.T - 1) * self.fs
        )
        valid_ep = (self.ep_len[self.episodes] > self.min_span + 1) & (self.max_t0[self.episodes] >= 0)
        self.episodes = self.episodes[valid_ep]
        ep_weights = (self.max_t0[self.episodes] // self.iv + 1).astype(np.float64)  # Valid starts on the observation grid
        self.ep_cdf = np.cumsum(ep_weights / ep_weights.sum())
        self.ep_cdf[-1] = 1.0

        # Open the file and populate the episode pool lazily in each worker.
        self._h5 = None
        self._pool_px = None
        self._pool_ep = None
        self._pool_uses = None
        self._val_cache = None

    def _get_h5(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r", rdcc_nbytes=128 * 1024 * 1024, rdcc_nslots=4099)
        return self._h5

    def _load_episode_pixels(self, ep_id: int) -> np.ndarray:
        f = self._get_h5()
        s = int(self.obs_off[ep_id])
        l = int(self.obs_len[ep_id])
        # Read the full episode in one contiguous slice.
        return np.asarray(f["pixels"][s : s + l], dtype=np.uint8)

    def _sample_ep_id(self, rng: np.random.Generator) -> int:
        u = rng.random()
        ep_i = int(np.searchsorted(self.ep_cdf, u))
        return int(self.episodes[min(ep_i, len(self.episodes) - 1)])

    def _ensure_train_pool(self, rng: np.random.Generator) -> None:
        if self._pool_px is None:
            self._pool_px = []
            self._pool_ep = []
            self._pool_uses = []
            for _ in range(self.pool_size):
                ep_id = self._sample_ep_id(rng)
                self._pool_px.append(self._load_episode_pixels(ep_id))
                self._pool_ep.append(ep_id)
                # Stagger initial draw counts so refreshes spread evenly over time
                self._pool_uses.append(int(rng.integers(0, self.reuse_per_ep)))

    def _ensure_val_cache(self) -> None:
        if self._val_cache is None:
            rng = np.random.default_rng(self.base_seed)
            n_val_eps = min(64, len(self.episodes))
            chosen = rng.choice(self.episodes, size=n_val_eps, replace=False)
            self._val_cache = [(int(e), self._load_episode_pixels(int(e))) for e in chosen]

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.fixed_mode is not None:
            self._ensure_val_cache()
            rng = np.random.default_rng(self.base_seed + idx)
            ep_id, ep_px = self._val_cache[idx % len(self._val_cache)]
        else:
            rng = np.random.default_rng()
            self._ensure_train_pool(rng)
            slot = int(rng.integers(0, self.pool_size))
            if self._pool_uses[slot] >= self.reuse_per_ep:
                new_ep = self._sample_ep_id(rng)
                self._pool_px[slot] = self._load_episode_pixels(new_ep)
                self._pool_ep[slot] = new_ep
                self._pool_uses[slot] = 0
            ep_id = self._pool_ep[slot]
            ep_px = self._pool_px[slot]
            self._pool_uses[slot] += 1

        ep_s = int(self.ep_off[ep_id])
        T = self.T
        fs = self.fs
        iv = self.iv
        A = self.action_dim

        if self.fixed_mode is not None:
            mode = self.fixed_mode
        else:
            r = rng.random()
            p0 = self.cfg.prob_goal_inpaint
            p1 = p0 + self.cfg.prob_forward
            p2 = p1 + self.cfg.prob_inverse
            if r < p0:
                mode = 0
            elif r < p1:
                mode = 1
            elif r < p2:
                mode = 2
            else:
                mode = 3

        use_clamped = (mode == 0) and (self.fixed_mode is None) and (rng.random() < self.cfg.prob_clamped_goal)
        # t0 and every frame step lie on the observation grid (multiples of iv); ep_px[k] = obs at step k * iv
        t0 = iv * int(rng.integers(0, int(self.max_t0[ep_id]) // iv + 1))

        if use_clamped:
            horizon = (T - 1) * fs
            G = iv * int(rng.integers(1, horizon // iv + 1))
            frame_steps = [min(k * fs, G) for k in range(T)]
            obs_imgs = np.stack(
                [np.ascontiguousarray(ep_px[(t0 + s) // iv].transpose(2, 0, 1)) for s in frame_steps],
                axis=0,
            )
            raw_acts = np.zeros((T * fs, A), dtype=np.float32)
            raw_acts[:G] = self.actions[ep_s + t0 : ep_s + t0 + G]
            norm_acts = ((raw_acts - self.action_mean) / self.action_std).reshape(T, fs * A)

            w_mask = np.ones(T, dtype=bool)
            w_mask[0] = False
            w_mask[T - 1] = False
            a_mask = np.ones(T, dtype=bool)
        else:
            obs_imgs = np.stack(
                [np.ascontiguousarray(ep_px[(t0 + k * fs) // iv].transpose(2, 0, 1)) for k in range(T)],
                axis=0,
            )
            raw_acts = self.actions[ep_s + t0 : ep_s + t0 + T * fs]
            norm_acts = ((raw_acts - self.action_mean) / self.action_std).reshape(T, fs * A)

            w_mask = np.zeros(T, dtype=bool)
            a_mask = np.zeros(T, dtype=bool)

            if mode == 0:
                k_goal = T - 1 if self.fixed_mode is not None else int(rng.integers(1, T))
                w_mask[:] = True
                w_mask[0] = False
                w_mask[k_goal] = False
                a_mask[:] = True
            elif mode == 1:
                c = 1 if self.fixed_mode is not None else int(rng.integers(0, T - 1))
                w_mask[c + 1 :] = True
                a_mask[:] = False
            elif mode == 2:
                w_mask[:] = False
                a_mask[:] = True
            else:
                p_w = float(rng.uniform(0.25, 0.75))
                p_a = float(rng.uniform(0.25, 0.85))
                w_mask = rng.random(T) < p_w
                a_mask = rng.random(T) < p_a
                if w_mask.all():
                    w_mask[int(rng.integers(0, T))] = False
                if not w_mask.any():
                    w_mask[int(rng.integers(0, T))] = True
                if not a_mask.any():
                    a_mask[int(rng.integers(0, T))] = True

        return {
            "pixels": torch.from_numpy(obs_imgs),            # uint8 (T, 3, H, W)
            "actions": torch.from_numpy(norm_acts),          # float32 (T, fs*A)
            "w_mask": torch.from_numpy(w_mask),              # bool (T,)
            "a_mask": torch.from_numpy(a_mask),              # bool (T,)
            "mode_id": torch.tensor(mode, dtype=torch.long),
        }


def build_joint_dataset(
    cfg: DataConfig,
    episodes: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    length: int,
    fixed_mode: int | None = None,
    seed: int = 0,
) -> Dataset:
    """Factory returning fast mmap dataset for PushT (when unpacked) and episode-pool H5 dataset otherwise."""
    if cfg.task == "pusht" and _has_pusht_mmap(cfg):
        return PushTJointMaskedDataset(
            cfg, episodes, action_mean, action_std, length=length, fixed_mode=fixed_mode, seed=seed
        )
    return H5EpisodePoolDataset(
        cfg, episodes, action_mean, action_std, length=length, fixed_mode=fixed_mode, seed=seed
    )
