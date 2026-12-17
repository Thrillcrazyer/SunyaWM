"""Train SunyaWM on one GPU or with distributed data parallelism."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_fn
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from einops import rearrange, repeat
from torch.utils.data import DataLoader

from config import MODEL_NAME, TASK_SPECS, TrainConfig
from dataset import build_joint_dataset, build_task_episode_splits, compute_task_action_stats
from model import SunyaWM, SIGReg, count_parameters
import wandb_utils as wb


def setup_distributed() -> tuple[bool, int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return True, rank, local_rank, world_size
    return False, 0, 0, 1


def cleanup_distributed(is_ddp: bool) -> None:
    if is_ddp:
        dist.destroy_process_group()


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


@torch.no_grad()
def calibrate_bn(model: SunyaWM, loader: DataLoader, device: torch.device, num_batches: int = 15, precision: str = "bf16") -> None:
    """Refresh BatchNorm1d running_mean/running_var on the EMA model weights before eval/saving."""
    # Recompute running statistics from training batches.
    bns = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm))]
    if not bns:
        return
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # Cumulative average over batches
    model.train()
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    it = iter(loader)
    for _ in range(num_batches):
        try:
            batch = next(it)
        except StopIteration:
            break
        px = batch["pixels"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=precision != "fp32"):
            model.encode_frames(px)
    for m in bns:
        m.momentum = 0.1
    model.eval()


def compute_loss_and_metrics(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    sigreg: SIGReg,
    cfg: TrainConfig,
    action_std: torch.Tensor,
    is_ddp: bool,
) -> tuple[torch.Tensor, Dict[str, float]]:
    w_clean = out["w_clean"]      # (B, T, D_w)
    v_w_pred = out["v_w_pred"]    # (B, T, D_w)
    v_a_pred = out["v_a_pred"]    # (B, T, D_a)
    v_w_tgt = out["v_w_tgt"]      # (B, T, D_w)
    v_a_tgt = out["v_a_tgt"]      # (B, T, D_a)

    w_mask = batch["w_mask"]      # (B, T) bool
    a_mask = batch["a_mask"]      # (B, T) bool

    # Masked World velocity MSE
    w_err = (v_w_pred - v_w_tgt).pow(2).mean(dim=-1)  # (B, T)
    if w_mask.any():
        world_loss = w_err[w_mask].mean()
    else:
        world_loss = v_w_pred.sum() * 0.0

    # Masked Action velocity MSE
    a_err = (v_a_pred - v_a_tgt).pow(2).mean(dim=-1)  # (B, T)
    if a_mask.any():
        action_loss = a_err[a_mask].mean()
    else:
        action_loss = v_a_pred.sum() * 0.0

    # Test each time slot against N(0, I) across the batch.
    if cfg.sigreg_weight > 0.0:
        w_gathered = torch.cat(dist_fn.all_gather(w_clean.float()), dim=0) if is_ddp else w_clean.float()
        sigreg_loss = sigreg(rearrange(w_gathered, "b t d -> t b d"))
    else:
        sigreg_loss = torch.tensor(0.0, device=w_clean.device)

    total_loss = (
        cfg.world_loss_weight * world_loss
        + cfg.action_loss_weight * action_loss
        + cfg.sigreg_weight * sigreg_loss
    )

    with torch.no_grad():
        # Latent health diagnostics (target for N(0,I): std ~ 1.0, rand_cos ~ 0.0)
        w_f = w_clean.float()
        w_std = float(w_f.std(dim=0).mean().item())
        w_n = F.normalize(w_f[:, 0], dim=-1)
        rand_cos = float((w_n * torch.roll(w_n, 1, dims=0)).sum(dim=-1).mean().item())

        # Report masked action error in the original environment units.
        a_est = out["a_x1_est"].float()
        a_gt = out["a_clean"].float()
        std_rep = repeat(action_std, "c -> 1 1 (f c)", f=cfg.model.frameskip)
        if a_mask.any():
            act_mae = float(((a_est - a_gt).abs() * std_rep)[a_mask].mean().item())
        else:
            act_mae = float("nan")

        if w_mask.any():
            w_mse = float((out["w_x1_est"].float() - w_f).pow(2).mean(dim=-1)[w_mask].mean().item())
        else:
            w_mse = float("nan")

    metrics = {
        "loss": float(total_loss.detach().item()),
        "w_loss": float(world_loss.detach().item()),
        "a_loss": float(action_loss.detach().item()),
        "sigreg": float(sigreg_loss.detach().item()),
        "w_std": w_std,
        "rand_cos": rand_cos,
        "w_mse": w_mse,
        "act_mae": act_mae,
    }
    return total_loss, metrics


@torch.no_grad()
def evaluate_validation(
    model: SunyaWM,
    val_loaders: Dict[str, DataLoader],
    action_std: torch.Tensor,
    cfg: TrainConfig,
    device: torch.device,
) -> Dict[str, float]:
    """Run real 10-step ODE inpainting on all 4 validation modes (Goal, Forward, Inverse, Holes)."""
    model.eval()
    amp_dtype = torch.bfloat16 if cfg.precision == "bf16" else torch.float16
    std_rep = repeat(action_std, "c -> 1 1 (f c)", f=cfg.model.frameskip)
    results = {}

    for tag, loader in val_loaders.items():
        w_mses, a_maes, retrs, w_stds, r_coss = [], [], [], [], []
        for i, batch in enumerate(loader):
            if i >= cfg.val_batches:
                break
            pixels = batch["pixels"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)
            w_mask = batch["w_mask"].to(device, non_blocking=True)
            a_mask = batch["a_mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=cfg.precision != "fp32"):
                w_clean = model.encode_frames(pixels)
                # On-manifold Gaussian start N(0, I) with deterministic seed for repeatable ODE val
                gen = torch.Generator(device=device).manual_seed(1234 + i)
                eps_w = torch.randn(w_clean.shape, generator=gen, device=device, dtype=w_clean.dtype)
                eps_a = torch.randn(actions.shape, generator=gen, device=device, dtype=w_clean.dtype)
                w_gen, a_gen = model.sample_inpaint(
                    w_clean,
                    actions.to(w_clean.dtype),
                    w_mask,
                    a_mask,
                    num_steps=10,
                    eps_w=eps_w,
                    eps_a=eps_a,
                )

            w_clean_f = w_clean.float()
            w_gen_f = w_gen.float()
            a_gen_f = a_gen.float()
            a_gt_f = actions.float()

            w_stds.append(float(w_clean_f.std(dim=0).mean().item()))
            wn = F.normalize(w_clean_f[:, 0], dim=-1)
            r_coss.append(float((wn * torch.roll(wn, 1, dims=0)).sum(-1).mean().item()))

            if w_mask.any():
                w_mses.append(float((w_gen_f - w_clean_f).pow(2).mean(dim=-1)[w_mask].mean().item()))
                # Check final-step retrieval accuracy in forward mode
                if tag == "val_fwd":
                    p_last = F.normalize(w_gen_f[:, -1], dim=-1)
                    t_last = F.normalize(w_clean_f[:, -1], dim=-1)
                    sim = p_last @ t_last.T
                    labels = torch.arange(sim.size(0), device=device)
                    retrs.append(float((sim.argmax(dim=-1) == labels).float().mean().item()))
            if a_mask.any():
                a_maes.append(float(((a_gen_f - a_gt_f).abs() * std_rep)[a_mask].mean().item()))

        if w_mses:
            results[f"{tag}/w_mse"] = float(np.mean(w_mses))
        if a_maes:
            results[f"{tag}/act_mae"] = float(np.mean(a_maes))
        if retrs:
            results[f"{tag}/fwd_retr"] = float(np.mean(retrs))
        if tag == "val_fwd":
            results["val/w_std"] = float(np.mean(w_stds))
            results["val/rand_cos"] = float(np.mean(r_coss))

    model.train()
    return results


def get_lr(step: int, cfg: TrainConfig, resume_step: int = 0, resume_warmup: int = 500) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
    progress = min(max(float(step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps)), 0.0), 1.0)
    base_lr = cfg.min_lr + (cfg.lr - cfg.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    if resume_step > 0 and resume_warmup > 0 and (step - resume_step) < resume_warmup:
        frac = float(max(0, step - resume_step) + 1) / float(resume_warmup)
        return cfg.min_lr + (base_lr - cfg.min_lr) * frac
    return base_lr


def save_checkpoint(
    path: Path,
    raw_model: SunyaWM,
    ema_model: SunyaWM,
    optimizer: torch.optim.Optimizer,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    cfg: TrainConfig,
    step: int,
    best_score: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_name": MODEL_NAME,
            "step": step,
            "best_score": best_score,
            "model_state_dict": raw_model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "action_mean": action_mean.tolist(),
            "action_std": action_std.tolist(),
            "config": cfg.to_dict(),
        },
        tmp,
    )
    tmp.replace(path)


def parse_args():
    p = argparse.ArgumentParser(description="Train SunyaWM with masked rectified flow")
    p.add_argument("--run_name", type=str, default=TrainConfig.run_name)
    p.add_argument("--task", type=str, default="pusht", choices=list(TASK_SPECS.keys()))
    p.add_argument("--max_steps", type=int, default=20000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--sigreg_weight", type=float, default=0.09)
    p.add_argument("--action_loss_weight", type=float, default=1.0)
    p.add_argument("--world_dim", type=int, default=192, help="World latent dim per frame")
    p.add_argument("--proj_hidden_dim", type=int, default=2048)
    p.add_argument("--num_steps", type=int, default=6, help="Temporal grid length T (horizon = (T-1)*frameskip)")
    p.add_argument("--rope_base", type=float, default=100.0)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--val_batches", type=int, default=25)
    p.add_argument("--save_every", type=int, default=5000)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--resume_warmup", type=int, default=500)
    p.add_argument("--reset_step", action="store_true", help="Load model+EMA weights from --resume but reset step counter to 0")
    p.add_argument("--seed", type=int, default=3072)
    wb.add_wandb_args(p)
    return p.parse_args()


def main():
    args = parse_args()
    is_ddp, rank, local_rank, world_size = setup_distributed()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    cfg = TrainConfig(
        run_name=args.run_name,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        num_workers=args.num_workers,
        sigreg_weight=args.sigreg_weight,
        action_loss_weight=args.action_loss_weight,
        log_every=args.log_every,
        val_every=args.val_every,
        val_batches=args.val_batches,
        save_every=args.save_every,
        seed=args.seed,
    )
    cfg.data.task = args.task
    cfg.data.num_steps = args.num_steps
    cfg.model.num_steps = args.num_steps
    cfg.model.raw_action_dim = TASK_SPECS[args.task]["raw_action_dim"]
    # Store the action block length so evaluation can reconstruct the same grid.
    cfg.model.frameskip = cfg.data.frameskip = TASK_SPECS[args.task].get("frameskip", 5)
    cfg.model.world_dim = args.world_dim
    cfg.model.proj_hidden_dim = args.proj_hidden_dim
    cfg.model.rope_base = args.rope_base

    torch.manual_seed(cfg.seed + rank)
    np.random.seed(cfg.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run_dir = Path(cfg.output_dir) / cfg.run_name
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "config.json", "w") as f:
            json.dump(cfg.to_dict(), f, indent=2)

    train_eps, val_eps, lewm_eval_eps = build_task_episode_splits(cfg.data)

    stats_path = run_dir / "action_stats.json"
    if args.resume and Path(args.resume).exists():
        ck_meta = torch.load(args.resume, map_location="cpu", weights_only=False)
        action_mean = np.asarray(ck_meta["action_mean"], dtype=np.float32)
        action_std = np.asarray(ck_meta["action_std"], dtype=np.float32)
    elif stats_path.exists():
        st = json.loads(stats_path.read_text())
        action_mean = np.asarray(st["mean"], dtype=np.float32)
        action_std = np.asarray(st["std"], dtype=np.float32)
    else:
        if is_main:
            action_mean, action_std = compute_task_action_stats(cfg.data, train_eps)
            stats_path.write_text(json.dumps({"mean": action_mean.tolist(), "std": action_std.tolist()}))
        if is_ddp:
            dist.barrier()
        if not is_main:
            st = json.loads(stats_path.read_text())
            action_mean = np.asarray(st["mean"], dtype=np.float32)
            action_std = np.asarray(st["std"], dtype=np.float32)

    action_std_t = torch.tensor(action_std, dtype=torch.float32, device=device)

    wb.init(
        args,
        config={**cfg.to_dict(), "world_size": world_size, "global_batch_size": cfg.batch_size * world_size,
                "num_train_eps": len(train_eps), "num_val_eps": len(val_eps)},
        job_type="train",
        default_name=cfg.run_name,
        default_group=f"train_{cfg.data.task}",
        extra_tags=[MODEL_NAME, cfg.data.task],
        enabled=is_main,
        resume_id_file=run_dir / "wandb_run_id.txt",
        allow_resume=bool(args.resume) and not args.reset_step,
    )
    for prefix in ("val_goal", "val_fwd", "val_inv", "val_holes", "val"):
        wb.define_metric(f"{prefix}/*", summary="min")
    wb.define_metric("val_fwd/fwd_retr", summary="max")

    if is_main:
        print(
            f"[SunyaWM:{cfg.data.task}] Split: train_eps={len(train_eps)}, val_eps={len(val_eps)} "
            f"(excludes {len(lewm_eval_eps)} eval episodes -> ZERO LEAKAGE!)"
        )
        print(
            f"[SunyaWM:{cfg.data.task}] world_size={world_size}, per_gpu_bs={cfg.batch_size}, "
            f"global_bs={cfg.batch_size * world_size}, max_steps={cfg.max_steps}, lr={cfg.lr}, "
            f"act_dim={cfg.model.raw_action_dim}, frameskip={cfg.model.frameskip}"
        )

    train_ds = build_joint_dataset(
        cfg.data, train_eps, action_mean, action_std,
        length=cfg.samples_per_epoch, fixed_mode=None, seed=cfg.seed + rank * 1000,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=cfg.num_workers > 0,
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )

    val_loaders = {}
    if is_main:
        val_workers = max(1, min(2, cfg.num_workers // 2))
        for tag, mode_id in [("val_goal", 0), ("val_fwd", 1), ("val_inv", 2), ("val_holes", 3)]:
            vds = build_joint_dataset(
                cfg.data, val_eps, action_mean, action_std,
                length=cfg.val_batches * cfg.batch_size,
                fixed_mode=mode_id,
                seed=10000 + mode_id * 1000,
            )
            val_loaders[tag] = DataLoader(
                vds, batch_size=cfg.batch_size, shuffle=False,
                num_workers=val_workers, pin_memory=True, persistent_workers=True,
            )

    raw_model = SunyaWM(cfg.model).to(device)
    if is_ddp:
        raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)

    # EMA model keeps plain BatchNorm1d so rank-0 calibration & single-GPU eval work without DDP process group
    ema_model = SunyaWM(cfg.model).to(device).eval()
    ema_model.load_state_dict(raw_model.state_dict(), strict=True)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    sigreg = SIGReg(knots=cfg.model.sigreg_knots, num_proj=cfg.model.sigreg_num_proj).to(device)

    if is_main:
        pc = count_parameters(raw_model)
        print(
            f"[SunyaWM] Params: total={pc['total']/1e6:.2f}M "
            f"(encoder+proj={pc['encoder_and_proj']/1e6:.2f}M, joint_dit={pc['joint_dit']/1e6:.2f}M)"
        )
        wb.summary({f"params/{k}": v for k, v in pc.items()})

    decay_p, no_decay_p = [], []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name or "emb" in name:
            no_decay_p.append(p)
        else:
            decay_p.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": cfg.weight_decay},
            {"params": no_decay_p, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
    )

    start_step = 0
    best_score = float("inf")
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model_state_dict"], strict=True)
        ema_model.load_state_dict(ck["ema_state_dict"], strict=True)
        if not args.reset_step:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            start_step = int(ck["step"])
            best_score = float(ck.get("best_score", float("inf")))
        if is_main:
            print(f"[SunyaWM] Resumed from {args.resume} (start_step={start_step}, reset_step={args.reset_step})")

    model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False)
        if is_ddp
        else raw_model
    )

    amp_dtype = torch.bfloat16 if cfg.precision == "bf16" else torch.float16
    log_f = (run_dir / "train_log.jsonl").open("a") if is_main else None

    model.train()
    train_iter = iter(train_loader)
    t_start = time.time()
    t_log = time.time()

    for step in range(start_step + 1, cfg.max_steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        lr = get_lr(step - 1, cfg, resume_step=start_step, resume_warmup=args.resume_warmup)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=cfg.precision != "fp32"):
            out = model(
                batch["pixels"],
                batch["actions"],
                batch["w_mask"],
                batch["a_mask"],
                prob_t_zero=cfg.prob_t_zero,
            )
            loss, metrics = compute_loss_and_metrics(out, batch, sigreg, cfg, action_std_t, is_ddp)

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
        optimizer.step()

        # Increase EMA decay until it reaches the configured cap.
        cur_ema = min(cfg.ema_decay, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, raw_model, cur_ema)

        if is_main and (step % cfg.log_every == 0 or step == 1):
            dt = time.time() - t_log
            sps = (cfg.log_every if step > 1 else 1) / max(dt, 1e-6)
            elapsed = time.time() - t_start
            t_log = time.time()
            rec = {"step": step, "lr": lr, "grad_norm": grad_norm, "sps": sps, **metrics}
            print(
                f"step {step:6d}/{cfg.max_steps} | loss={metrics['loss']:.4f} "
                f"w_flow={metrics['w_loss']:.4f} a_flow={metrics['a_loss']:.4f} "
                f"sigreg={metrics['sigreg']:.3f} | w_std={metrics['w_std']:.3f} "
                f"rand_cos={metrics['rand_cos']:.3f} act_mae={metrics['act_mae']:.4f} "
                f"lr={lr:.2e} {sps:.1f}it/s ({elapsed/60:.1f}m)",
                flush=True,
            )
            if log_f is not None:
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            wb_rec = {f"train/{k}": v for k, v in metrics.items()}
            wb_rec.update({
                "train/lr": lr, "train/grad_norm": grad_norm, "perf/steps_per_sec": sps,
                "perf/samples_per_sec": sps * cfg.batch_size * world_size,
                "perf/elapsed_min": elapsed / 60.0, "train/ema_decay": cur_ema,
            })
            if torch.cuda.is_available():
                wb_rec["perf/max_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1024**3
            wb.log(wb_rec, step=step)

        if step % cfg.val_every == 0 or step == cfg.max_steps:
            if is_ddp:
                dist.barrier()
            if is_main:
                calibrate_bn(ema_model, train_loader, device, num_batches=15, precision=cfg.precision)
                vm = evaluate_validation(ema_model, val_loaders, action_std_t, cfg, device)
                print(
                    f"  [VAL EMA @ {step}] "
                    f"GOAL(w_mse={vm.get('val_goal/w_mse',0):.3f}, act_mae={vm.get('val_goal/act_mae',0):.4f}) | "
                    f"FWD(w_mse={vm.get('val_fwd/w_mse',0):.3f}, retr={vm.get('val_fwd/fwd_retr',0)*100:.1f}%) | "
                    f"INV(act_mae={vm.get('val_inv/act_mae',0):.4f}) | "
                    f"HOLES(w={vm.get('val_holes/w_mse',0):.3f}, a={vm.get('val_holes/act_mae',0):.4f}) | "
                    f"std={vm.get('val/w_std',0):.3f} rcos={vm.get('val/rand_cos',0):.3f}",
                    flush=True,
                )
                if log_f is not None:
                    log_f.write(json.dumps({"step": step, **vm}) + "\n")
                    log_f.flush()

                score = vm.get("val_goal/act_mae", 1.0) + 0.5 * vm.get("val_fwd/w_mse", 1.0)
                is_best = score < best_score
                if is_best:
                    best_score = score
                wb.log({**vm, "val/score": score, "val/best_score": best_score}, step=step)
                if is_best:
                    wb.summary({"best/step": step, "best/score": best_score, **{f"best/{k}": v for k, v in vm.items()}})
                    save_checkpoint(
                        run_dir / "best.pt", raw_model, ema_model, optimizer,
                        action_mean, action_std, cfg, step, best_score,
                    )
            if is_ddp:
                dist.barrier()

        if is_main and (step % cfg.save_every == 0 or step == cfg.max_steps):
            calibrate_bn(ema_model, train_loader, device, num_batches=15, precision=cfg.precision)
            save_checkpoint(
                run_dir / f"ckpt_{step}.pt", raw_model, ema_model, optimizer,
                action_mean, action_std, cfg, step, best_score,
            )
            save_checkpoint(
                run_dir / "latest.pt", raw_model, ema_model, optimizer,
                action_mean, action_std, cfg, step, best_score,
            )

    if log_f is not None:
        log_f.close()
    wb.finish()
    cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
