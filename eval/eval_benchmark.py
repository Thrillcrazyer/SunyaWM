"""Evaluate SunyaWM checkpoints on the six benchmark environments."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MUJOCO_GL", "egl")
if Path("/workspace/swm_home").exists():
    os.environ.setdefault("STABLEWM_HOME", "/workspace/swm_home")

# Ensure lewam custom env modules (OGBCube-v0, ReacherVisibleTargetDMControl-v0, OGBPuzzle-v0) are importable
LEWAM_ROOT = os.environ.get("LEWAM_ROOT", str(REPO_ROOT / "reference" / "lewam"))
if Path(LEWAM_ROOT).is_dir() and LEWAM_ROOT not in sys.path:
    sys.path.insert(0, LEWAM_ROOT)

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import stable_worldmodel.data.formats.hdf5  # noqa: F401
import torch
from torchvision.transforms import v2 as transforms

from model import load_sunyawm_checkpoint
from policy import SunyaWMPolicy
import wandb_utils as wb


BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "pusht": {
        "env_name": "swm/PushT-v1",
        "env_kwargs": {},
        "env_module": None,
        "dataset_name": "pusht_expert_train",
        "keys_to_cache": ["action", "proprio", "state"],
        "goal_offset": 25,
        "eval_budget": 50,
        "callables": [
            {"method": "_set_state", "args": {"state": {"value": "state"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
        ],
    },
    "tworoom_lewm": {
        "env_name": "swm/TwoRoom-v1",
        "env_kwargs": {},
        "env_module": None,
        "dataset_name": "tworoom",
        "keys_to_cache": ["action", "proprio"],
        "goal_offset": 25,
        "eval_budget": 50,
        "callables": [
            {"method": "_set_state", "args": {"state": {"value": "proprio"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}},
        ],
    },
    "tworoom": {
        "env_name": "swm/TwoRoom-v1",
        "env_kwargs": {},
        "env_module": None,
        "dataset_name": "tworoom",
        "keys_to_cache": ["action", "proprio"],
        "goal_offset": 100,
        "eval_budget": 150,
        "callables": [
            {"method": "_set_state", "args": {"state": {"value": "proprio"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}},
        ],
    },
    "reacher": {
        "env_name": "swm/ReacherVisibleTargetDMControl-v0",
        "env_kwargs": {"task": "qpos_match"},
        "env_module": "lewam.envs.reacher_visible_target_env",
        "dataset_name": "reacher_policy",
        "keys_to_cache": ["action"],
        "goal_offset": 25,
        "eval_budget": 50,
        # Official LeWM / LeWAM Reacher protocol (lewam-reacher README):
        # scene target stays hidden (wrapper reset() hides it) + wrapped joint-angle matching (thr=0.05).
        "callables": [
            {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
            {"method": "_install_wrapped_qpos_match", "args": {}},
            {"method": "set_target_qpos", "args": {"target_qpos": {"value": "goal_qpos"}}},
        ],
    },
    "cube": {
        "env_name": "swm/OGBCube-v0",
        "env_kwargs": {
            "env_type": "single",
            "ob_type": "states",
            "multiview": False,
            "width": 224,
            "height": 224,
            "visualize_info": False,
            "terminate_at_goal": True,
            "eef_threshold": 0.04,
        },
        "env_module": "lewam.envs.cube_env",
        "dataset_name": "cube",
        "keys_to_cache": ["action"],
        "goal_offset": 25,
        "eval_budget": 50,
        "callables": [
            {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
            {
                "method": "set_target_pos",
                "args": {
                    "cube_id": {"value": 0, "in_dataset": False},
                    "target_pos": {"value": "goal_privileged_block_0_pos"},
                    "target_quat": {"value": "goal_privileged_block_0_quat"},
                },
            },
            {"method": "set_goal_effector", "args": {"goal_effector": {"value": "goal_proprio_effector_pos"}}},
        ],
    },
    "puzzle": {
        "env_name": "swm/OGBPuzzle-v0",
        "env_kwargs": {
            "env_type": "3x3",
            "ob_type": "pixels",
            "pixel_transparent_arm": False,
            "width": 224,
            "height": 224,
            "visualize_info": False,
            "terminate_at_goal": True,
            "eef_threshold": 0.04,
        },
        "env_module": "lewam.envs.puzzle_env",
        "dataset_name": "puzzle_expert",
        "keys_to_cache": ["action"],
        "goal_offset": 25,
        "eval_budget": 50,
        "callables": [
            {
                "method": "set_state",
                "args": {
                    "qpos": {"value": "qpos"},
                    "qvel": {"value": "qvel"},
                    "button_states": {"value": "button_states"},
                },
            },
            {
                "method": "set_target_button_states",
                "args": {"target_button_states": {"value": "goal_button_states"}},
            },
            {"method": "set_goal_effector", "args": {"goal_effector": {"value": "goal_proprio_effector_pos"}}},
        ],
    },
    "drawer": {
        "env_name": "swm/DexMimicGen-v0",
        "env_kwargs": {
            "task": "TwoArmDrawerCleanup",
            "resolution": 224,
            "goal_threshold": 0.04,
            "eef_threshold": 0.04,
            "drop_dims": [11, 23],
            "env_meta": os.environ.get("DRAWER_ENV_META", str(REPO_ROOT / "assets" / "dexmg_drawer_env_meta.json")),
            "model_xml_h5": str(Path(os.environ.get("STABLEWM_HOME", "/workspace/swm_home")) / "datasets" / "drawer.h5"),
        },
        "env_module": "lewam.envs.dexmimicgen_env",
        "dataset_name": "drawer",
        "keys_to_cache": ["action", "proprio", "state"],
        "goal_offset": 50,
        "eval_budget": 100,
        "callables": [
            {"method": "set_state", "args": {"state": {"value": "state"}, "ep_idx": {"value": "ep_idx"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
            {"method": "_set_goal_proprio", "args": {"goal_proprio": {"value": "goal_proprio"}}},
        ],
    },
}


def make_img_transform(img_size: int = 224):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def load_swm_dataset(dataset_name: str, keys_to_cache: list[str]):
    cache_dir = Path(swm.data.utils.get_cache_dir())
    h5_path = cache_dir / "datasets" / f"{dataset_name}.h5"
    with h5py.File(h5_path, "r") as h5:
        num_rows = len(h5["step_idx"])
        keys_to_load = [
            k for k in h5.keys()
            if k not in ("ep_len", "ep_offset") and h5[k].shape[:1] == (num_rows,)
        ]
    return swm.data.HDF5Dataset(
        dataset_name,
        keys_to_load=keys_to_load,
        keys_to_cache=keys_to_cache,
        cache_dir=cache_dir,
    )


def sample_eval_pairs(dataset, goal_offset: int, num_eval: int, seed: int):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    row_eps = np.asarray(dataset.get_col_data(col_name), dtype=np.int64).reshape(-1)
    row_steps = np.asarray(dataset.get_col_data("step_idx"), dtype=np.int64).reshape(-1)
    # Compute each episode length from its largest step index.
    max_ep = int(row_eps.max())
    ep_max_step = np.full(max_ep + 1, -1, dtype=np.int64)
    np.maximum.at(ep_max_step, row_eps, row_steps)
    lengths_by_ep = ep_max_step + 1
    row_max_start = lengths_by_ep[row_eps] - goal_offset - 1
    valid_indices = np.nonzero((row_steps <= row_max_start) & (row_max_start >= 0))[0]
    g = np.random.default_rng(seed)
    chosen = np.sort(valid_indices[g.choice(len(valid_indices) - 1, size=num_eval, replace=False)])
    rows = dataset.get_row_data(chosen)
    return np.asarray(rows[col_name]).tolist(), np.asarray(rows["step_idx"]).tolist()


def get_mode_configs(suite: str, goal_offset: int) -> list[dict[str, Any]]:
    # Include fixed-slot and autoregressive planners for longer horizons.
    if suite == "fast":
        return [
            dict(tag="inpaint_rh5_dynslot_m8", mode="inpaint", receding_steps=5, ode_steps=10, num_samples=8, dynamic_goal_slot=True),
            dict(tag="verify_n32_dynslot_top4", mode="verify", receding_steps=5, ode_steps=10, fwd_steps=6, num_samples=32, cost_mode="slot", dynamic_goal_slot=True, elite_k=4),
            dict(tag="fixed_ar_refine_r2", mode="ar_refine", receding_steps=5, ode_steps=10, fwd_steps=6, num_samples=32, cost_mode="min", dynamic_goal_slot=False, elite_k=4, warm_start_t=0.0, refine_rounds=2, refine_t=0.5, refine_steps=5),
            dict(tag="dyn_ar_pyramid", mode="ar_pyramid", receding_steps=5, ode_steps=12, fwd_steps=6, num_samples=32, cost_mode="slot", dynamic_goal_slot=True, elite_k=4),
        ]
    return [
        dict(tag="inpaint_rh5_dynslot_m8", mode="inpaint", receding_steps=5, ode_steps=10, num_samples=8, dynamic_goal_slot=True),
        dict(tag="verify_n32_dynslot_top4", mode="verify", receding_steps=5, ode_steps=10, fwd_steps=6, num_samples=32, cost_mode="slot", dynamic_goal_slot=True, elite_k=4),
        dict(tag="verify_n32_min_top4", mode="verify", receding_steps=5, ode_steps=10, fwd_steps=6, num_samples=32, cost_mode="min", dynamic_goal_slot=False, elite_k=4),
        dict(tag="fixed_warmstart_t0.45", mode="ar_warmstart", receding_steps=5, ode_steps=10, fwd_steps=6, num_samples=32, cost_mode="min", dynamic_goal_slot=False, elite_k=4, warm_start_t=0.45, refine_steps=5),
        dict(tag="fixed_ar_refine_r2", mode="ar_refine", receding_steps=5, ode_steps=10, fwd_steps=6, num_samples=32, cost_mode="min", dynamic_goal_slot=False, elite_k=4, warm_start_t=0.0, refine_rounds=2, refine_t=0.5, refine_steps=5),
        dict(tag="dyn_ar_pyramid", mode="ar_pyramid", receding_steps=5, ode_steps=12, fwd_steps=6, num_samples=32, cost_mode="slot", dynamic_goal_slot=True, elite_k=4),
        dict(tag="fixed_ar_pyramid", mode="ar_pyramid", receding_steps=5, ode_steps=12, fwd_steps=6, num_samples=32, cost_mode="min", dynamic_goal_slot=False, elite_k=4),
    ]


def parse_args():
    p = argparse.ArgumentParser(description="Unified Benchmark Evaluator for SunyaWM")
    p.add_argument("--task", type=str, required=True, choices=list(BENCHMARK_SPECS.keys()))
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--suite", type=str, default="full", choices=["fast", "full"])
    p.add_argument("--tags", type=str, default="", help="Optional comma-separated subset of mode tags to evaluate")
    p.add_argument("--num_eval", type=int, default=50)
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--out", type=str, default="")
    p.add_argument("--device", type=str, default="cuda")
    wb.add_wandb_args(p)
    return p.parse_args()


def main():
    args = parse_args()
    spec = BENCHMARK_SPECS[args.task]
    if spec["env_module"]:
        importlib.import_module(spec["env_module"])

    model, action_mean, action_std, ck = load_sunyawm_checkpoint(
        args.ckpt, use_ema=not args.no_ema, device=args.device
    )
    print(
        f"[Eval:{args.task}] Loaded {args.ckpt} (step={ck.get('step', '?')}, "
        f"model={model.model_name}, rope={getattr(model.cfg, 'dit_rope_mode', 'mamba3_rope')}, act_dim={model.cfg.raw_action_dim})",
        flush=True,
    )

    ckpt_run = Path(args.ckpt).parent.name
    wb.init(
        args,
        config={"ckpt": str(args.ckpt), "ckpt_step": ck.get("step"), "train_run": ckpt_run, "task": args.task,
                "suite": args.suite, "seeds": args.seeds, "num_eval": args.num_eval,
                "goal_offset": spec["goal_offset"], "eval_budget": spec["eval_budget"],
                "train_config": ck.get("config", {})},
        job_type="eval",
        default_name=f"eval_{args.task}_{args.suite}_{ckpt_run}_step{ck.get('step', 0)}",
        default_group=ckpt_run,
        extra_tags=["eval", args.task, args.suite],
    )
    seed_rows = []

    dataset = load_swm_dataset(spec["dataset_name"], spec["keys_to_cache"])
    world = swm.World(
        env_name=spec["env_name"],
        num_envs=args.num_eval,
        max_episode_steps=2 * spec["eval_budget"],
        image_shape=tuple(spec.get("image_shape", (224, 224))),
        **spec["env_kwargs"],
    )
    transform = {"pixels": make_img_transform(224), "goal": make_img_transform(224)}

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    mode_cfgs = get_mode_configs(args.suite, spec["goal_offset"])
    if args.tags:
        wanted = {t.strip() for t in args.tags.split(",") if t.strip()}
        mode_cfgs = [m for m in mode_cfgs if m["tag"] in wanted]
        if not mode_cfgs:
            raise ValueError(f"No mode configs matched --tags={args.tags!r}")

    out_path = Path(args.out) if args.out else Path(args.ckpt).parent / f"eval_{args.task}_{args.suite}_step{ck.get('step', 0)}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary = {}
    details = {}

    def _write_out():
        out_path.write_text(
            json.dumps(
                {
                    "task": args.task,
                    "ckpt": str(args.ckpt),
                    "step": ck.get("step"),
                    "model_name": model.model_name,
                    "dit_rope_mode": getattr(model.cfg, "dit_rope_mode", "mamba3_rope"),
                    "goal_offset": spec["goal_offset"],
                    "eval_budget": spec["eval_budget"],
                    "seeds": seeds,
                    "summary": summary,
                    "details": details,
                },
                indent=2,
            )
        )

    for mcfg in mode_cfgs:
        tag = mcfg["tag"]
        policy_kwargs = {k: v for k, v in mcfg.items() if k != "tag"}
        details[tag] = {}
        srs, times = [], []

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            eval_eps, eval_starts = sample_eval_pairs(dataset, spec["goal_offset"], args.num_eval, seed)
            policy = SunyaWMPolicy(
                model=model,
                action_mean=action_mean,
                action_std=action_std,
                transform=transform,
                goal_offset_steps=spec["goal_offset"],
                device=args.device,
                **policy_kwargs,
            )
            world.set_policy(policy)
            t0 = time.time()
            metrics = world.evaluate(
                dataset=dataset,
                start_steps=eval_starts,
                goal_offset=spec["goal_offset"],
                eval_budget=spec["eval_budget"],
                episodes_idx=eval_eps,
                callables=spec["callables"],
                video=None,
            )
            dt = time.time() - t0
            sr = float(metrics["success_rate"])
            succ = [bool(x) for x in metrics["episode_successes"]]
            srs.append(sr)
            times.append(dt)
            details[tag][str(seed)] = {
                "success_rate": sr,
                "num_success": int(sum(succ)),
                "num_eval": len(succ),
                "eval_time_sec": dt,
                "plan_calls": policy.plan_calls,
            }
            seed_rows.append({"task": args.task, "tag": tag, "seed": seed, **details[tag][str(seed)]})
            wb.log({f"eval/{tag}/s{seed}/success_rate": sr, f"eval/{tag}/s{seed}/eval_time_sec": dt})
            print(
                f"  [{args.task:12s} | {tag:24s} | s{seed}] SR = {sr:5.1f}% ({sum(succ):2d}/{len(succ):2d}) | {dt:5.2f}s",
                flush=True,
            )

        summary[tag] = {
            "mean_sr": float(np.mean(srs)),
            "std_sr": float(np.std(srs)),
            "mean_time_sec": float(np.mean(times)),
            "per_seed": {str(s): v for s, v in zip(seeds, srs)},
        }
        wb.log({f"eval/{tag}/mean_sr": summary[tag]["mean_sr"], f"eval/{tag}/std_sr": summary[tag]["std_sr"],
                f"eval/{tag}/mean_time_sec": summary[tag]["mean_time_sec"]})
        print(
            f"  >> [{args.task:12s} | {tag:24s}] {len(seeds)}-Seed Mean = {np.mean(srs):5.2f}% "
            f"({[round(x, 1) for x in srs]}) | {np.mean(times):5.2f}s",
            flush=True,
        )
        _write_out()

    _write_out()
    print(f"[Eval:{args.task}] Saved summary to {out_path}", flush=True)

    wb.log_table("eval/per_seed", seed_rows)
    wb.log_table("eval/summary", [{"task": args.task, "tag": t, "mean_sr": v["mean_sr"], "std_sr": v["std_sr"],
                                    "mean_time_sec": v["mean_time_sec"]} for t, v in summary.items()])
    wb.summary({f"{t}/mean_sr": v["mean_sr"] for t, v in summary.items()})
    if summary:
        bt = max(summary, key=lambda t: summary[t]["mean_sr"])
        wb.summary({"best_mean_sr": summary[bt]["mean_sr"], "best_tag": bt})
    wb.log_json_artifact(out_path, f"{out_path.stem}_{ckpt_run}")
    wb.finish()


if __name__ == "__main__":
    main()
