from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


CHECKPOINT_FORMAT = "urbandiff.paper-training-checkpoint"
CHECKPOINT_VERSION = 1


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def checkpoint_path(checkpoint_dir: str | Path, epoch: int) -> Path:
    return Path(checkpoint_dir) / f"checkpoint_epoch_{int(epoch):04d}.pt"


def checkpoint_due(epoch: int, total_epochs: int, every: int) -> bool:
    every = int(every)
    if every < 0:
        raise ValueError(f"checkpoint_every must be >= 0, got {every}")
    return int(epoch) == int(total_epochs) or (every > 0 and int(epoch) % every == 0)


def build_training_checkpoint(
    *,
    trainer: str,
    epoch: int,
    global_step: int,
    models: dict[str, Any],
    optimizers: dict[str, Any],
    schedulers: dict[str, Any] | None,
    training_state: dict[str, Any],
    args: dict[str, Any],
    config: dict[str, Any] | None,
    source_run: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_VERSION,
        "trainer": str(trainer),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "models": models,
        "optimizers": optimizers,
        "schedulers": dict(schedulers or {}),
        "training_state": dict(training_state),
        "args": dict(args),
        "config": dict(config or {}),
        "source_run": dict(source_run or {}),
        "rng_state": capture_rng_state(),
    }


def is_training_checkpoint(payload: Any, trainer: str | None = None) -> bool:
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        return False
    return trainer is None or payload.get("trainer") == trainer


def require_training_checkpoint(payload: Any, trainer: str) -> dict[str, Any]:
    if not is_training_checkpoint(payload, trainer):
        raise ValueError(
            f"Checkpoint is not a full {trainer} training checkpoint. "
            "Legacy weights-only checkpoints can be used for inference but not training resume."
        )
    return payload


def load_checkpoint(path: str | Path, *, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(Path(path), map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch versions before weights_only was introduced.
        return torch.load(Path(path), map_location=map_location)


def resolve_checkpoint_reference(
    reference: str | Path,
    *,
    cache_dir: str | Path,
    wandb_module=None,
) -> Path:
    text = str(reference)
    if not text.startswith("wandb://"):
        path = Path(text).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path

    artifact_ref = text[len("wandb://") :]
    if artifact_ref.count("/") < 2 or ":" not in artifact_ref:
        raise ValueError("W&B checkpoint reference must be wandb://entity/project/artifact:alias")
    if wandb_module is None:
        try:
            import wandb as wandb_module
        except ImportError as exc:
            raise RuntimeError("wandb is required to resolve a wandb:// checkpoint") from exc
    destination = Path(cache_dir) / artifact_ref.replace("/", "_").replace(":", "_")
    artifact = wandb_module.Api().artifact(artifact_ref, type="model")
    downloaded = Path(artifact.download(root=str(destination)))
    candidates = sorted(downloaded.glob("*.pt")) + sorted(downloaded.glob("*.pth"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one checkpoint in {downloaded}, found {[p.name for p in candidates]}")
    return candidates[0]


def publish_checkpoint_artifact(
    wandb_module,
    path: str | Path,
    *,
    trainer: str,
    epoch: int,
    final: bool,
    metadata: dict[str, Any] | None = None,
) -> bool:
    run = getattr(wandb_module, "run", None) if wandb_module is not None else None
    if run is None:
        return False
    path = Path(path)
    aliases = [f"epoch-{int(epoch):04d}", "latest"]
    if final:
        aliases.append("final")
    try:
        artifact = wandb_module.Artifact(
            name=f"{run.id}-{trainer}-training-checkpoint",
            type="model",
            metadata={"trainer": trainer, "epoch": int(epoch), "complete_training_state": True, **dict(metadata or {})},
        )
        artifact.add_file(str(path), name=path.name)
        wandb_module.log_artifact(artifact, aliases=aliases)
        run.summary["latest_checkpoint_path"] = str(path)
        run.summary["latest_checkpoint_epoch"] = int(epoch)
        return True
    except Exception as exc:
        print(f"[Checkpoint][WARN] W&B artifact upload failed for {path}: {exc}", flush=True)
        try:
            wandb_module.log({"checkpoint/upload_failed": 1, "checkpoint/epoch": int(epoch)})
        except Exception:
            pass
        return False
