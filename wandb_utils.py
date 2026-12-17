"""Optional Weights & Biases logging for SunyaWM.

Auto mode logs offline when no API key is available. In distributed runs,
pass enabled=is_main to initialize logging on rank zero only.
"""

from __future__ import annotations

import argparse
import math
import os
import netrc
import uuid
from pathlib import Path
from typing import Any, Iterable

try:
    import wandb  # type: ignore
except Exception:  # pragma: no cover - wandb optional
    wandb = None

DEFAULT_PROJECT = "sunya-wm"
DEFAULT_WANDB_DIR = str(Path(__file__).resolve().parent / "wandb_logs")

_run = None


def add_wandb_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    g = parser.add_argument_group("wandb")
    g.add_argument("--wandb_project", type=str, default=os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT))
    g.add_argument("--wandb_entity", type=str, default=os.environ.get("WANDB_ENTITY"))
    g.add_argument(
        "--wandb_mode", type=str, default=os.environ.get("WANDB_MODE", "auto"),
        choices=["auto", "online", "offline", "disabled"],
        help="auto = online if logged in (WANDB_API_KEY / ~/.netrc), else offline",
    )
    g.add_argument("--wandb_name", type=str, default=None, help="Run name (default: script-specific)")
    g.add_argument("--wandb_group", type=str, default=None, help="Run group (default: script-specific)")
    g.add_argument("--wandb_tags", type=str, default="", help="Comma-separated tags")
    g.add_argument("--wandb_notes", type=str, default=None)
    g.add_argument("--no_wandb", action="store_true", help="Shortcut for --wandb_mode disabled")
    return parser


def _has_api_key() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        host = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai").split("//")[-1].split("/")[0]
        auth = netrc.netrc().authenticators(host)
        return bool(auth and auth[2])
    except Exception:
        return False


def _resolve_mode(mode: str) -> str:
    if mode == "auto":
        return "online" if _has_api_key() else "offline"
    return mode


def init(
    args: argparse.Namespace | None,
    *,
    config: dict | None = None,
    job_type: str = "train",
    default_name: str | None = None,
    default_group: str | None = None,
    extra_tags: Iterable[str] = (),
    enabled: bool = True,
    resume_id_file: Path | str | None = None,
    allow_resume: bool = False,
):
    """Initialise a W&B run. Returns the run object or None (when disabled / unavailable)."""
    global _run
    if not enabled:
        return None
    if wandb is None:
        print("[wandb] package not installed -> logging disabled (pip install wandb)", flush=True)
        return None

    a = vars(args) if args is not None else {}
    mode = "disabled" if a.get("no_wandb") else _resolve_mode(a.get("wandb_mode") or "auto")
    if mode == "disabled":
        return None

    tags = [t.strip() for t in (a.get("wandb_tags") or "").split(",") if t.strip()]
    tags += [t for t in extra_tags if t]
    cfg = dict(config or {})
    if args is not None:
        cfg.setdefault("cli_args", {k: v for k, v in a.items() if not k.startswith("wandb_")})

    # Re-attach to the same run when a training job is resumed from the same run directory
    run_id, resume = None, None
    id_path = Path(resume_id_file) if resume_id_file else None
    if id_path is not None:
        if allow_resume and id_path.exists():
            run_id, resume = id_path.read_text().strip() or None, "allow"
        if run_id is None:
            run_id = uuid.uuid4().hex[:8]

    wandb_dir = os.environ.get("WANDB_DIR", DEFAULT_WANDB_DIR)
    Path(wandb_dir).mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        project=a.get("wandb_project") or DEFAULT_PROJECT,
        entity=a.get("wandb_entity"),
        name=a.get("wandb_name") or default_name,
        group=a.get("wandb_group") or default_group,
        job_type=job_type,
        tags=tags or None,
        notes=a.get("wandb_notes"),
        config=cfg,
        dir=wandb_dir,
        id=run_id,
        resume=resume,
    )
    try:
        _run = wandb.init(mode=mode, **kwargs)
    except Exception as e:  # network / auth failure -> retry offline
        print(f"[wandb] init failed in mode={mode} ({e}); retrying offline", flush=True)
        try:
            _run = wandb.init(mode="offline", **kwargs)
        except Exception as e2:
            print(f"[wandb] offline init failed too ({e2}) -> logging disabled", flush=True)
            _run = None
            return None

    if id_path is not None and _run is not None:
        try:
            id_path.parent.mkdir(parents=True, exist_ok=True)
            id_path.write_text(_run.id)
        except Exception:
            pass
    if _run is not None and mode == "offline":
        print(f"[wandb] offline run saved under {_run.dir} -> upload later with `wandb sync {Path(_run.dir).parent}`", flush=True)
    return _run


def active() -> bool:
    return _run is not None


def _clean(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, (int, float)):
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                continue
            out[k] = v
        elif hasattr(v, "item") and getattr(v, "ndim", 1) == 0:
            out[k] = v.item()
        else:
            out[k] = v
    return out


def log(metrics: dict, step: int | None = None, commit: bool | None = None) -> None:
    if _run is None:
        return
    try:
        _run.log(_clean(metrics), step=step, commit=commit)
    except Exception as e:
        print(f"[wandb] log failed: {e}", flush=True)


def define_metric(name: str, **kwargs) -> None:
    if _run is None:
        return
    try:
        _run.define_metric(name, **kwargs)
    except Exception:
        pass


def summary(values: dict) -> None:
    if _run is None:
        return
    try:
        for k, v in _clean(flatten(values)).items():
            if isinstance(v, (int, float, str)):
                _run.summary[k] = v
    except Exception as e:
        print(f"[wandb] summary update failed: {e}", flush=True)


def flatten(d: dict, prefix: str = "", sep: str = "/") -> dict:
    """Flatten nested dicts into 'a/b/c' keys (lists are skipped)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key, sep))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[key] = v
    return out


def log_table(key: str, rows: list[dict], step: int | None = None) -> None:
    """Log a list of flat dicts as a wandb.Table (non-scalar cells are stringified)."""
    if _run is None or not rows:
        return
    try:
        cols: list[str] = []
        for r in rows:
            for c in r:
                if c not in cols:
                    cols.append(c)
        data = []
        for r in rows:
            row = []
            for c in cols:
                v = r.get(c)
                row.append(v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
            data.append(row)
        _run.log({key: wandb.Table(columns=cols, data=data)}, step=step)
    except Exception as e:
        print(f"[wandb] table log failed: {e}", flush=True)


def log_videos(key: str, video_dir: Path | str | None, max_videos: int = 8, step: int | None = None) -> None:
    """Upload up to `max_videos` mp4/gif files found under `video_dir`."""
    if _run is None or video_dir is None:
        return
    try:
        vdir = Path(video_dir)
        files = sorted([p for p in vdir.rglob("*") if p.suffix.lower() in {".mp4", ".gif"}])[:max_videos]
        if files:
            _run.log({key: [wandb.Video(str(p), caption=p.name) for p in files]}, step=step)
    except Exception as e:
        print(f"[wandb] video log failed: {e}", flush=True)


def log_json_artifact(path: Path | str, name: str, type_: str = "eval_results") -> None:
    """Attach a (small) result file as a versioned W&B artifact."""
    if _run is None:
        return
    try:
        p = Path(path)
        if not p.exists():
            return
        safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in name)[:120]
        art = wandb.Artifact(safe, type=type_)
        art.add_file(str(p))
        _run.log_artifact(art)
    except Exception as e:
        print(f"[wandb] artifact log failed: {e}", flush=True)


def finish(exit_code: int | None = None) -> None:
    global _run
    if _run is None:
        return
    try:
        _run.finish(exit_code=exit_code)
    except Exception:
        pass
    _run = None
