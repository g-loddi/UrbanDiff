import argparse
import os
import random
import time
import warnings
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist, pdist
from scipy.stats import wasserstein_distance_nd
from torch.optim import AdamW
from tqdm import tqdm

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    wandb = None
    HAS_WANDB = False

from config import CONFIG, DATASET_CONFIG, MODEL_CONFIGS, TRAINING_CONFIG, get_insee_csv_cities
from dataloader import (
    build_dataloader,
    build_leave_one_city_split_datasets,
    format_split_summary_table,
    summarize_datasets_by_city,
)
from model import Diffusion
from utils import ExponentialMovingAverage
from metrics import (
    compute_validation_distributional_summary,
    evaluate_sampled_batch_rmse,
    evaluate_test_from_parquets,
    log_metrics_and_plots_to_wandb,
)
from training_checkpoints import (
    atomic_torch_save,
    build_training_checkpoint,
    checkpoint_due,
    checkpoint_path,
    is_training_checkpoint,
    load_checkpoint,
    publish_checkpoint_artifact,
    require_training_checkpoint,
    resolve_checkpoint_reference,
    restore_rng_state,
)


URBANDIFF_MODELS = {"urbandiff_3d1d"}
SUPPORTED_MODELS = URBANDIFF_MODELS
BRANCH_STATS_MODELS = {"urbandiff_3d1d"}
VALIDATION_EMA_SPECS = (
    {"key": "ema_0_9984_step10", "decay": 0.9984, "update_steps": 10},
)
PRIMARY_EMA_KEY = "ema_0_9984_step10"
URBANDIFF_OUTPUT_PROJECTION_NORM_COLUMNS = (
    "w_res_from_3d_norm",
    "w_res_from_1d_norm",
    "w_skip_from_3d_norm",
    "w_skip_from_1d_norm",
)
URBANDIFF_OUTPUT_PROJECTION_NORM_LABELS = (
    "res<-3d",
    "res<-1d",
    "skip<-3d",
    "skip<-1d",
)
RAW_VALIDATION_KEY = "raw"


def ema_key(decay: float) -> str:
    return f"ema_{str(float(decay)).replace('.', '_')}"


def format_elapsed(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rem:.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m {rem:.1f}s"


def log_timer(label: str, seconds: float) -> None:
    print(f"[TIMER] {label}: {format_elapsed(seconds)}", flush=True)


def safe_path_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in str(value)).strip("_") or "run"


def checkpoint_run_id(run_name: str) -> str:
    if HAS_WANDB and wandb.run is not None and getattr(wandb.run, "id", None):
        return safe_path_name(wandb.run.id)
    return safe_path_name(run_name)


def infer_run_dir_from_checkpoint(path: str | Path) -> Path | None:
    checkpoint_path = Path(path)
    if checkpoint_path.parent.name != "checkpoints":
        return None
    return checkpoint_path.parent.parent


def apply_resume_generation_args(args):
    if not args.resume_generation_from:
        return args

    checkpoint_path = Path(args.resume_generation_from)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"--resume_generation_from checkpoint not found: {checkpoint_path}")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    ckpt_args = checkpoint.get("args") if isinstance(checkpoint, dict) else None
    if not isinstance(ckpt_args, dict):
        print("[ResumeGeneration] Checkpoint has no args dict; using CLI/model_config arguments.")
        return args

    return apply_checkpoint_args(args, ckpt_args, label="ResumeGeneration")


def apply_checkpoint_args(args, ckpt_args: dict, *, label: str = "Checkpoint"):
    resume_keys = (
        "model",
        "seed",
        "batch_size",
        "n_workers",
        "pin_memory",
        "n_date_shifts",
        "timesteps",
        "condition_dropout",
        "cond_projection_variant",
        "conditioning_source",
                "prediction_type",
        "min_snr_gamma",
        "disable_side_conditioning",
        "residual_channels",
        "residual_layers",
        "dilation_cycle_length",
        "data_root",
        "test_data_root",
        "scaling",
        "log_transform",
        "split_cities",
        "val_cities",
        "split_id",
        "train_val_ratio",
        "train_val_cap_per_city",
        "val_cap_per_city",
        "wandb_project",
        "wandb_entity",
        "wandb_run_name",
        "metrics_real_root",
    )
    applied = []
    for key in resume_keys:
        if key not in ckpt_args or ckpt_args[key] is None:
            continue
        old_value = getattr(args, key, None)
        new_value = ckpt_args[key]
        setattr(args, key, new_value)
        if old_value != new_value:
            applied.append(f"{key}={new_value}")
    if applied:
        print(f"[{label}] Applied checkpoint args: " + ", ".join(applied))
    else:
        print(f"[{label}] Checkpoint args matched current CLI/model_config arguments.")
    return args


def log_checkpoint_artifact(
    path: Path,
    *,
    run_name: str,
    model_name: str,
    epoch: int,
    validation_metric: float | None,
    validation_metric_name: str = "validation_metric",
) -> None:
    if not HAS_WANDB or wandb.run is None:
        return
    metadata = {
        "run_name": str(run_name),
        "model": str(model_name),
        "epoch": int(epoch),
        "checkpoint_path": str(path),
        "validation_metric_name": str(validation_metric_name),
    }
    if validation_metric is not None:
        metadata["validation_metric"] = float(validation_metric)
    artifact = wandb.Artifact(
        name=f"{safe_path_name(run_name)}-{safe_path_name(model_name)}-checkpoint",
        type="model",
        metadata=metadata,
    )
    artifact.add_file(str(path), name=path.name)
    wandb.log_artifact(artifact, aliases=["best", f"epoch-{int(epoch)}"])
    wandb.run.summary["best_checkpoint_path"] = str(path)


def parse_city_list(value):
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    raise argparse.ArgumentTypeError(f"Invalid city list: {value}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the UrbanDiff diffusion model used in the paper")
    run_config = CONFIG.get("run_config", {})
    validation_config = CONFIG.get("validation_config", CONFIG.get("runtime_config", {}))
    metrics_config = dict(CONFIG.get("metrics_config", {}))
    parser.add_argument("--model", type=str, default="urbandiff_3d1d", choices=sorted(SUPPORTED_MODELS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=CONFIG.get("runtime_config", {}).get("epochs", 80))
    parser.add_argument("--checkpoint_every", "--checkpoint-every", type=int, default=5)
    parser.add_argument("--resume_training_from", "--resume-training-from", default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--n_workers", type=int, default=CONFIG.get("runtime_config", {}).get("n_workers", 0))
    parser.add_argument("--pin_memory", action="store_true", default=bool(CONFIG.get("runtime_config", {}).get("pin_memory", False)))
    parser.add_argument("--n_batches", type=int, default=int(validation_config.get("n_batches", validation_config.get("n_patches", 8))))
    parser.add_argument(
        "--val_every",
        "--metrics_every",
        dest="val_every",
        type=int,
        default=int(validation_config.get("val_every", validation_config.get("metrics_every", 1))),
        help="Compute sampled validation RMSE for each validation EMA every N epochs. Use 0 to disable generation-based validation metrics.",
    )
    parser.add_argument(
        "--val_rmse_every",
        type=int,
        default=validation_config.get("val_rmse_every", None),
        help="Compute generated validation RMSE every N epochs. Defaults to legacy --val_every.",
    )
    parser.add_argument(
        "--val_rmse_n_batches",
        type=int,
        default=validation_config.get("val_rmse_n_batches", None),
        help="Validation batches used for generated RMSE and denoising validation. Defaults to legacy --n_batches.",
    )
    parser.add_argument(
        "--val_distr_every",
        type=int,
        default=int(validation_config.get("val_distr_every", 10)),
        help="Compute distributional validation every N epochs. Use 0 to disable.",
    )
    parser.add_argument(
        "--val_distr_n_batches",
        type=int,
        default=int(validation_config.get("val_distr_n_batches", 8)),
        help="Validation batches used for distributional validation.",
    )
    parser.add_argument(
        "--val_distr_samples",
        type=int,
        default=int(validation_config.get("val_distr_samples", 28)),
        help="Generated samples per distributional validation batch.",
    )
    parser.add_argument(
        "--val_distr_n_cells",
        type=int,
        default=int(validation_config.get("val_distr_n_cells", 10000)),
        help="Physical cells sampled for distributional validation.",
    )
    parser.add_argument(
        "--disable_validation",
        action="store_true",
        help="Skip validation metrics and early stopping during training; keep the final epoch checkpoint.",
    )
    parser.add_argument("--lr", type=float, default=TRAINING_CONFIG.get("learning_rate", 2e-4))
    parser.add_argument("--weight_decay", type=float, default=TRAINING_CONFIG.get("weight_decay", 1e-4))
    parser.add_argument("--early_stopping_patience", type=int, default=None, help="Number of epochs without monitored validation improvement before stopping (defaults to config)")
    parser.add_argument("--early_stopping_min_delta", type=float, default=None, help="Minimum monitored validation improvement to reset patience (defaults to config)")
    parser.add_argument(
        "--early_stopping_min_epoch",
        type=int,
        default=None,
        help="Minimum epoch before early stopping can trigger (defaults to config).",
    )
    parser.add_argument(
        "--early_stopping_monitor",
        choices=("val_rmse", "val_denoising_loss"),
        default=str(TRAINING_CONFIG.get("early_stopping_monitor", "val_rmse")),
        help="Validation metric used for checkpointing and early stopping.",
    )
    parser.add_argument("--timesteps", type=int, default=CONFIG.get("common_config", {}).get("timesteps", 50))
    parser.add_argument("--condition_dropout", type=float, default=CONFIG.get("common_config", {}).get("condition_dropout", 0.0))
    parser.add_argument(
        "--cond_projection_variant",
        choices=("no_bottleneck", "bottleneck", "legacy"),
        default=None,
        help="UrbanDiff3D1D condition projection shape. Defaults to model_config.json.",
    )
    parser.add_argument(
        "--conditioning_source",
        choices=("insee",),
        default="insee",
        help="Static raster conditioning store used by UrbanDiff.",
    )
    parser.add_argument(
        "--prediction_type",
        choices=("epsilon", "v_prediction"),
        default=str(CONFIG.get("common_config", {}).get("prediction_type", "epsilon")),
        help="Denoising target parameterization.",
    )
    parser.add_argument(
        "--min_snr_gamma",
        type=float,
        default=float(CONFIG.get("common_config", {}).get("min_snr_gamma", 0.0)),
        help="Min-SNR loss weighting gamma. Use 0 to disable.",
    )
    parser.add_argument(
        "--disable_side_conditioning",
        action="store_true",
        default=bool(CONFIG.get("common_config", {}).get("disable_side_conditioning", False)),
        help="Disable weekday/weekend side conditioning for training, validation, and generation.",
    )
    parser.add_argument("--log_freq", type=int, default=TRAINING_CONFIG.get("log_freq", 1))
    parser.add_argument("--debug_branch_stats", action="store_true", help="Log GLU branch and output-projection weight stats to W&B for supported models.")
    parser.add_argument("--branch_stats_every", type=int, default=100, help="Global-step interval for --debug_branch_stats logging.")
    parser.add_argument("--run_root", type=str, default="run", help="Root directory for local run artifacts: checkpoints, generated_data, tables, plots.")
    parser.add_argument("--compute_metrics", action="store_true", help="Compute test metrics after generated parquet files are aggregated. Disabled by default.")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Deprecated: checkpoints are now saved under --run_root/<run-id-or-name>/checkpoints.")
    parser.add_argument("--residual_channels", type=int, default=None, help="Override residual channels from model_config.json")
    parser.add_argument("--residual_layers", type=int, default=None, help="Override residual layers from model_config.json")
    parser.add_argument("--dilation_cycle_length", type=int, default=None, help="Override dilation cycle length from model_config.json")
    parser.add_argument("--generated_root", type=str, default="results", help="Deprecated: generated parquet files are now saved under --run_root/<run-id-or-name>/generated_data.")
    parser.add_argument(
        "--n_date_shifts",
        type=int,
        default=8,
        help="Number of generated date-shift copies for test parquet generation; offsets are i*364 days.",
    )
    parser.add_argument(
        "-resume_generation_from",
        "--resume_generation_from",
        "--resume-generation-from",
        dest="resume_generation_from",
        type=str,
        default=None,
        help="Skip training and resume the post-training test/generation/metrics stage from this checkpoint.",
    )
    parser.add_argument("--checkpoint", default=None, help="Local path or wandb:// artifact used for generation.")
    parser.add_argument("--weights", choices=("ema", "raw"), default="ema")
    parser.add_argument(
        "--validation_fast_sampling",
        "--fast_sampling",
        dest="validation_fast_sampling",
        action="store_true",
        help="Use the reduced-step diffusion sampler for generated validation RMSE and distributional validation.",
    )
    parser.add_argument("--debug", action="store_true", help="Reserved debug flag kept for checkpoint compatibility")
    parser.add_argument("--debug_log_path", type=str, default="./logs/urbandiff_debug.log", help="Debug log output path")
    parser.add_argument("--debug_max_steps", type=int, default=10, help="Number of forward steps to log")
    parser.add_argument("--debug_log_values", action="store_true", help="Log min/max/mean and sample values")
    parser.add_argument("--wandb_project", type=str, default=None, help="W&B project name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="W&B entity (team) name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="W&B run name")
    parser.add_argument("--wandb_disabled", action="store_true", help="Disable W&B logging")
    parser.add_argument(
        "--metrics_real_root",
        type=str,
        default=str(metrics_config.get("real_root", "data/real_data_by_service")),
        help="Root directory containing real parquet files used for metrics.",
    )
    parser.add_argument(
        "--metrics_results_root",
        type=str,
        default=str(metrics_config.get("results_root", "results")),
        help="Deprecated: metrics tables and plots are now saved under --run_root/<run-id-or-name>.",
    )
    parser.add_argument("--data_root", type=str, default=DATASET_CONFIG.get("data_root", ""), help="Root directory containing tensor dataset")
    parser.add_argument("--test_data_root", type=str, default=DATASET_CONFIG.get("test_data_root", DATASET_CONFIG.get("data_root", "")), help="Root directory for test tensor dataset")
    parser.add_argument("--scaling", type=str, default=DATASET_CONFIG.get("scaling", "minmax"))
    parser.add_argument("--log_transform", action="store_true", default=bool(DATASET_CONFIG.get("log_transform", False)))

    parser.add_argument(
        "--split_cities",
        type=parse_city_list,
        default=run_config.get("split_cities", None),
        help="Cities used for leave-one-city-out test split mode",
    )
    parser.add_argument(
        "--val_cities",
        type=parse_city_list,
        default=run_config.get("val_cities", None),
        help="Optional dedicated validation cities. When set, validation is sampled only from these cities.",
    )
    parser.add_argument(
        "--test_cities",
        type=parse_city_list,
        default=None,
        help="Optional test city override.",
    )
    parser.add_argument("--split_id", type=int, default=None, help="Test-city split id into --split_cities")
    parser.add_argument(
        "--train_val_ratio",
        type=float,
        default=run_config.get("train_val_ratio", 0.8),
        help="Train ratio for per-city sample split on the 9 non-test cities",
    )
    parser.add_argument(
        "--train_val_cap_per_city",
        type=int,
        default=run_config.get("train_val_cap_per_city", 2100),
        help="Max train+val samples per non-test city",
    )
    parser.add_argument(
        "--val_cap_per_city",
        type=int,
        default=run_config.get("val_cap_per_city", None),
        help="Max validation samples per dedicated validation city",
    )
    args = parser.parse_args()
    early_checkpoint_ref = args.resume_training_from or args.checkpoint
    if early_checkpoint_ref:
        early_checkpoint_path = resolve_checkpoint_reference(
            early_checkpoint_ref,
            cache_dir=Path(args.run_root) / "checkpoint_cache",
            wandb_module=wandb,
        )
        early_payload = load_checkpoint(early_checkpoint_path, map_location="cpu")
        early_args = early_payload.get("args") if isinstance(early_payload, dict) else None
        if isinstance(early_args, dict):
            args = apply_checkpoint_args(
                args,
                early_args,
                label="ResumeTraining" if args.resume_training_from else "Checkpoint",
            )
    args = apply_resume_generation_args(args)

    if args.model not in MODEL_CONFIGS:
        raise ValueError(f"Model config for {args.model} is missing in model_config.json")
    validate_conditioning_source(args.model, args.conditioning_source)

    base_cfg = MODEL_CONFIGS[args.model]
    if args.batch_size is None:
        args.batch_size = int(base_cfg.get("batch_size", 32))
    args.image_size = int(base_cfg.get("image_size", 16))
    args.residual_channels = int(base_cfg.get("residual_channels", 64)) if args.residual_channels is None else int(args.residual_channels)
    args.residual_layers = int(base_cfg.get("residual_layers", 5)) if args.residual_layers is None else int(args.residual_layers)
    if args.cond_projection_variant is None:
        args.cond_projection_variant = str(base_cfg.get("cond_projection_variant", "no_bottleneck"))
    if args.cond_projection_variant not in {"no_bottleneck", "bottleneck", "legacy"}:
        raise ValueError(
            "cond_projection_variant must be 'no_bottleneck', 'bottleneck', or 'legacy', "
            f"got {args.cond_projection_variant!r}"
        )
    if args.residual_channels <= 0:
        raise ValueError(f"--residual_channels must be > 0, got {args.residual_channels}")
    if args.residual_layers <= 0:
        raise ValueError(f"--residual_layers must be > 0, got {args.residual_layers}")
    args.dilation_cycle_length = (
        int(base_cfg.get("dilation_cycle_length", 5))
        if args.dilation_cycle_length is None
        else int(args.dilation_cycle_length)
    )
    args.early_stopping_patience = TRAINING_CONFIG.get("early_stopping_patience", 10) if args.early_stopping_patience is None else args.early_stopping_patience
    args.early_stopping_min_delta = TRAINING_CONFIG.get("early_stopping_min_delta", 0.0) if args.early_stopping_min_delta is None else args.early_stopping_min_delta
    args.early_stopping_min_epoch = TRAINING_CONFIG.get("early_stopping_min_epoch", 50) if args.early_stopping_min_epoch is None else args.early_stopping_min_epoch
    if int(args.branch_stats_every) <= 0:
        raise ValueError(f"--branch_stats_every must be > 0, got {args.branch_stats_every}")
    if args.debug_branch_stats and args.model not in BRANCH_STATS_MODELS:
        warnings.warn(
            f"--debug_branch_stats is only supported for {sorted(BRANCH_STATS_MODELS)}, got {args.model}; logging will be disabled.",
            RuntimeWarning,
        )
    if int(args.n_batches) <= 0:
        raise ValueError("--n_batches must be > 0 because validation RMSE is used for early stopping")
    if args.val_rmse_every is None:
        args.val_rmse_every = int(args.val_every)
    if args.val_rmse_n_batches is None:
        args.val_rmse_n_batches = int(args.n_batches)
    args.val_rmse_every = int(args.val_rmse_every)
    args.val_rmse_n_batches = int(args.val_rmse_n_batches)
    args.val_distr_every = int(args.val_distr_every)
    args.val_distr_n_batches = int(args.val_distr_n_batches)
    args.val_distr_samples = int(args.val_distr_samples)
    args.val_distr_n_cells = int(args.val_distr_n_cells)
    if int(args.val_every) < 0:
        raise ValueError(f"--val_every must be >= 0, got {args.val_every}")
    if args.val_rmse_every < 0:
        raise ValueError(f"--val_rmse_every must be >= 0, got {args.val_rmse_every}")
    if args.val_rmse_n_batches <= 0:
        raise ValueError(f"--val_rmse_n_batches must be > 0, got {args.val_rmse_n_batches}")
    if args.val_distr_every < 0:
        raise ValueError(f"--val_distr_every must be >= 0, got {args.val_distr_every}")
    if args.val_distr_every > 0:
        if args.val_distr_n_batches <= 0:
            raise ValueError(f"--val_distr_n_batches must be > 0, got {args.val_distr_n_batches}")
        if args.val_distr_samples <= 0:
            raise ValueError(f"--val_distr_samples must be > 0, got {args.val_distr_samples}")
        if args.val_distr_n_cells <= 0:
            raise ValueError(f"--val_distr_n_cells must be > 0, got {args.val_distr_n_cells}")
    if args.early_stopping_monitor == "val_rmse" and args.val_rmse_every <= 0:
        raise ValueError("--early_stopping_monitor val_rmse requires --val_rmse_every > 0")
    if int(args.early_stopping_min_epoch) < 0:
        raise ValueError(f"--early_stopping_min_epoch must be >= 0, got {args.early_stopping_min_epoch}")
    if float(args.min_snr_gamma) < 0.0:
        raise ValueError(f"--min_snr_gamma must be >= 0, got {args.min_snr_gamma}")
    if bool(args.validation_fast_sampling):
        if int(args.timesteps) < 50:
            raise ValueError(f"--validation_fast_sampling requires --timesteps >= 50 for hardcoded fast indices, got {args.timesteps}")
    if not args.wandb_project:
        args.wandb_disabled = True
    args.in_channels = int(CONFIG.get("common_config", {}).get("in_channels", 4))
    args.sequence_length = int(CONFIG.get("common_config", {}).get("sequence_length", 96))

    args.use_city_split = True
    if args.split_cities is None:
        raise ValueError("--split_cities is required")
    if args.split_id is None:
        raise ValueError("--split_id is required")
    if len(args.split_cities) < 2:
        raise ValueError(f"--split_cities must contain at least 2 cities, got {len(args.split_cities)}")
    if len(set(args.split_cities)) != len(args.split_cities):
        raise ValueError("--split_cities contains duplicates")
    if args.val_cities is not None:
        if len(args.val_cities) == 0:
            raise ValueError("--val_cities cannot be empty when provided")
        if len(set(args.val_cities)) != len(args.val_cities):
            raise ValueError("--val_cities contains duplicates")
        overlap = sorted(set(args.split_cities) & set(args.val_cities))
        if overlap:
            raise ValueError(f"--split_cities and --val_cities must be disjoint, overlap: {overlap}")
    available_cities = get_insee_csv_cities()
    missing = [c for c in list(args.split_cities) + list(args.val_cities or []) if c not in available_cities]
    if missing:
        raise ValueError(
            f"Unknown cities in split/validation cities: {missing}. "
            f"Expected cities from data/insee_data: {available_cities}"
        )
    if args.split_id < 0 or args.split_id >= len(args.split_cities):
        raise ValueError(f"--split_id must be in [0, {len(args.split_cities) - 1}], got {args.split_id}")
    if args.val_cities:
        if not (0.0 < args.train_val_ratio <= 1.0):
            raise ValueError(f"--train_val_ratio must be in (0, 1] when --val_cities is set, got {args.train_val_ratio}")
    elif not (0.0 < args.train_val_ratio < 1.0):
        raise ValueError(f"--train_val_ratio must be in (0, 1) when validation is split from training cities, got {args.train_val_ratio}")
    if args.train_val_cap_per_city is not None and args.train_val_cap_per_city <= 0:
        raise ValueError(
            f"--train_val_cap_per_city must be > 0 when provided, got {args.train_val_cap_per_city}"
        )
    if args.val_cap_per_city is not None and args.val_cap_per_city <= 0:
        raise ValueError(f"--val_cap_per_city must be > 0 when provided, got {args.val_cap_per_city}")

    test_city = args.split_cities[args.split_id]
    train_val_cities = [c for c in args.split_cities if c != test_city]
    args.train_cities = train_val_cities
    args.val_cities = args.val_cities or train_val_cities
    args.test_cities = [test_city]

    metrics_config["real_root"] = args.metrics_real_root
    metrics_config["results_root"] = args.run_root
    metrics_config["group_by_weekend"] = False  # Paper: all 28 real days of a cell form one distribution.
    args.metrics_config = metrics_config

    return args


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def setup_device(cpu: bool):
    if cpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")



def validate_conditioning_source(model_name: str, conditioning_source: str) -> None:
    if conditioning_source != "insee":
        raise ValueError(f"Unsupported conditioning_source: {conditioning_source!r}; use 'insee'.")


def validate_checkpoint_conditioning(checkpoint, *, conditioning_source: str, cond_dims: int) -> None:
    """Fail before state-dict loading when checkpoint conditioning is known to be incompatible."""
    if not isinstance(checkpoint, dict):
        return
    checkpoint_args = checkpoint.get("args")
    if not isinstance(checkpoint_args, dict):
        return
    checkpoint_source = str(checkpoint_args.get("conditioning_source", "insee"))
    checkpoint_dims = checkpoint_args.get("cond_dims")
    if checkpoint_source != str(conditioning_source):
        raise ValueError(
            "Checkpoint conditioning mismatch: "
            f"checkpoint uses {checkpoint_source!r}, current dataset uses {conditioning_source!r}."
        )
    if checkpoint_dims is not None and int(checkpoint_dims) != int(cond_dims):
        raise ValueError(
            "Checkpoint conditioning dimension mismatch: "
            f"checkpoint cond_dims={checkpoint_dims}, current context has {cond_dims} channels."
        )


def batch_model_inputs(batch, device, model_name: str, use_side_conditioning: bool = False):
    condition = batch["context"].to(device)
    side = None
    return condition, None, None, side


@torch.no_grad()
def sample_diffusion_batch_for_rmse(
    model,
    batch,
    device,
    use_side_conditioning: bool = False,
    fast_sampling: bool = False,
):
    """Sample one diffusion batch and return canonical [B,T,S,H,W] arrays for RMSE."""
    real_batch = batch["x"].to(device)
    x_like = real_batch.permute(0, 2, 1, 3, 4)
    condition, condition_graph, dynamic_graph, side = batch_model_inputs(
        batch,
        device,
        model.model_name,
        use_side_conditioning=use_side_conditioning,
    )
    generated = model.sample_batch(
        x_like,
        condition=condition,
        side=side,
        condition_graph=condition_graph,
        dynamic_graph=dynamic_graph,
        fast_sampling=fast_sampling,
    )
    return generated.permute(0, 2, 1, 3, 4).detach().cpu().numpy()


def build_stratified_cell_plan(n_patches: int, height: int, width: int, n_cells: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Sample physical cell indices almost uniformly across patches."""
    n_patches = int(n_patches)
    cells_per_patch = int(height) * int(width)
    n_keep = min(int(n_cells), n_patches * cells_per_patch)
    if n_patches <= 0 or cells_per_patch <= 0 or n_keep <= 0:
        return [np.empty(0, dtype=np.int64) for _ in range(max(n_patches, 0))]

    base = n_keep // n_patches
    remainder = n_keep % n_patches
    counts = np.full(n_patches, base, dtype=np.int64)
    if remainder > 0:
        extra_patch_ids = rng.choice(n_patches, size=remainder, replace=False)
        counts[extra_patch_ids] += 1

    return [
        rng.choice(cells_per_patch, size=int(count), replace=False).astype(np.int64, copy=False)
        if int(count) > 0 else np.empty(0, dtype=np.int64)
        for count in counts
    ]


def _mean_pairwise_distance(x: np.ndarray) -> float:
    if x.shape[0] <= 1:
        return 0.0
    return float(np.mean(pdist(x, metric="euclidean")))


def _energy_distance(real: np.ndarray, generated: np.ndarray) -> float:
    cross = float(np.mean(cdist(real, generated, metric="euclidean")))
    real_self = _mean_pairwise_distance(real)
    gen_self = _mean_pairwise_distance(generated)
    return float(2.0 * cross - real_self - gen_self)


def _mmd_rbf_sigma1(real: np.ndarray, generated: np.ndarray) -> float:
    d_xx = cdist(real, real, metric="sqeuclidean")
    d_yy = cdist(generated, generated, metric="sqeuclidean")
    d_xy = cdist(real, generated, metric="sqeuclidean")
    gamma = 0.5
    mmd2 = float(np.exp(-gamma * d_xx).mean() + np.exp(-gamma * d_yy).mean() - 2.0 * np.exp(-gamma * d_xy).mean())
    return max(0.0, mmd2)


def _summarize_distributional_values(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "p05": float("nan"), "p50": float("nan"), "p95": float("nan")}
    return {
        "mean": float(np.mean(arr)),
        "p05": float(np.quantile(arr, 0.05)),
        "p50": float(np.quantile(arr, 0.50)),
        "p95": float(np.quantile(arr, 0.95)),
    }


@torch.no_grad()
def evaluate_distributional_validation(
    model,
    loader,
    device,
    *,
    n_batches: int,
    n_samples: int,
    n_cells: int,
    seed: int,
    use_side_conditioning: bool = False,
    fast_sampling: bool = False,
) -> dict:
    selected_batches = list(islice(loader, int(n_batches)))
    if not selected_batches:
        raise RuntimeError("Distributional validation loader produced no batches.")

    first_shape = tuple(selected_batches[0]["x"].shape)
    if len(first_shape) != 5:
        raise ValueError(f"expected validation batch x shape [B,T,S,H,W], got {first_shape}")
    _, T, S, H, W = first_shape
    n_patches = sum(int(batch["x"].shape[0]) for batch in selected_batches)
    rng = np.random.default_rng(int(seed))
    cell_plan = build_stratified_cell_plan(n_patches, H, W, int(n_cells), rng)
    n_selected_cells = int(sum(len(indices) for indices in cell_plan))
    n_groups = n_selected_cells * int(S)
    if n_groups <= 0:
        raise RuntimeError("Distributional validation selected no cell-service groups.")

    real_cells = np.empty((n_groups, T), dtype=np.float32)
    generated_cells = np.empty((n_groups, int(n_samples), T), dtype=np.float32)

    group_offset = 0
    patch_offset = 0
    for batch in tqdm(selected_batches, desc="Val distributional sampling", leave=False, ncols=100):
        x_cpu = batch["x"]
        B, batch_T, batch_S, batch_H, batch_W = tuple(x_cpu.shape)
        if (batch_T, batch_S, batch_H, batch_W) != (T, S, H, W):
            raise ValueError(
                f"distributional validation batches must share [T,S,H,W], got {(batch_T, batch_S, batch_H, batch_W)} and {(T, S, H, W)}"
            )

        patch_ids = []
        rows = []
        cols = []
        for local_patch_idx in range(B):
            local_cells = cell_plan[patch_offset + local_patch_idx]
            if local_cells.size == 0:
                continue
            patch_ids.extend([local_patch_idx] * int(local_cells.size))
            rows.extend((local_cells // W).tolist())
            cols.extend((local_cells % W).tolist())

        patch_offset += B
        if not patch_ids:
            continue

        patch_ids_np = np.asarray(patch_ids, dtype=np.int64)
        rows_np = np.asarray(rows, dtype=np.int64)
        cols_np = np.asarray(cols, dtype=np.int64)
        n_phys = int(patch_ids_np.size)
        n_batch_groups = n_phys * int(S)
        next_group_offset = group_offset + n_batch_groups

        real_np = x_cpu.detach().cpu().numpy().astype(np.float32, copy=False)
        real_selected = real_np[patch_ids_np, :, :, rows_np, cols_np]
        real_cells[group_offset:next_group_offset] = np.transpose(real_selected, (0, 2, 1)).reshape(n_batch_groups, T)

        real_gpu = x_cpu.to(device)
        x_like = real_gpu.permute(0, 2, 1, 3, 4)
        condition, condition_graph, dynamic_graph, side = batch_model_inputs(
            batch,
            device,
            model.model_name,
            use_side_conditioning=use_side_conditioning,
        )

        for sample_idx in range(int(n_samples)):
            generated = model.sample_batch(
                x_like,
                condition=condition,
                side=side,
                condition_graph=condition_graph,
                dynamic_graph=dynamic_graph,
                fast_sampling=fast_sampling,
            )
            gen_np = generated.permute(0, 2, 1, 3, 4).detach().cpu().numpy().astype(np.float32, copy=False)
            gen_selected = gen_np[patch_ids_np, :, :, rows_np, cols_np]
            generated_cells[group_offset:next_group_offset, sample_idx] = np.transpose(gen_selected, (0, 2, 1)).reshape(n_batch_groups, T)
            del generated, gen_np, gen_selected

        del real_gpu, x_like, condition, condition_graph, dynamic_graph, side
        group_offset = next_group_offset

    if group_offset != n_groups:
        raise RuntimeError(f"filled {group_offset} distributional groups but expected {n_groups}")

    summary, rows = compute_validation_distributional_summary(real_cells, generated_cells)
    return {
        "summary": summary,
        "rows": rows,
        "n_batches": int(len(selected_batches)),
        "n_patches": int(n_patches),
        "n_cells": int(n_selected_cells),
        "n_cell_service_groups": int(n_groups),
        "n_samples": int(n_samples),
    }


def build_loaders(args):
    validate_conditioning_source(args.model, args.conditioning_source)
    train_dataset, val_dataset, test_dataset, split_info = build_leave_one_city_split_datasets(
        split_cities=args.split_cities,
        split_id=args.split_id,
        seed=args.seed,
        data_root=args.data_root,
        test_data_root=args.test_data_root,
        train_val_ratio=args.train_val_ratio,
        train_val_cap_per_city=args.train_val_cap_per_city,
        val_cities=args.val_cities if args.val_cities != args.train_cities else None,
        val_cap_per_city=args.val_cap_per_city,
        log_transform=args.log_transform,
        scaling=args.scaling,
        return_graph=False,
        return_insee_patch=True,
        conditioning_source=args.conditioning_source,
    )
    print(
        "[CitySplit] "
        f"split_id={split_info['split_id']} test_city={split_info['test_city']} "
        f"ratio={split_info['train_val_ratio']} cap={split_info['train_val_cap_per_city']} "
        f"val_cities={split_info['val_cities']} val_cap={split_info['val_cap_per_city']}"
    )
    print(f"[CitySplit] Train per-city counts: {split_info['train_counts']}")
    print(f"[CitySplit] Val per-city counts:   {split_info['val_counts']}")

    train_loader = build_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.n_workers,
        shuffle=True,
        drop_last=True,
        pin_memory=args.pin_memory,
    )
    val_loader = build_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.n_workers,
        shuffle=True,
        drop_last=False,
        pin_memory=args.pin_memory,
    )
    test_loader = build_dataloader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.n_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=args.pin_memory,
    )

    return train_loader, val_loader, test_loader




def should_collect_branch_stats(args, use_wandb: bool, global_steps: int) -> bool:
    return (
        bool(use_wandb)
        and bool(getattr(args, "debug_branch_stats", False))
        and str(args.model) in BRANCH_STATS_MODELS
        and int(global_steps) % int(getattr(args, "branch_stats_every", 100)) == 0
    )


def set_branch_stats_collection(model, enabled: bool) -> None:
    denoiser = getattr(model, "model", None)
    setter = getattr(denoiser, "set_branch_stats_collection", None)
    if callable(setter):
        setter(bool(enabled))


def pop_branch_stats(model):
    denoiser = getattr(model, "model", None)
    popper = getattr(denoiser, "pop_branch_stats", None)
    if callable(popper):
        return popper()
    return None


def _mean_row_metric(rows, key: str):
    vals = [float(row[key]) for row in rows if key in row and row[key] is not None]
    if not vals:
        return None
    return float(np.mean(vals))


def build_branch_stats_wandb_payload(stats, model_name: str, epoch: int, step: int, global_steps: int):
    rows = list((stats or {}).get("rows", []))
    if not rows:
        return None

    meta = {"model": model_name, "epoch": int(epoch), "step": int(step), "global_step": int(global_steps)}
    row_keys = sorted({key for row in rows for key in row.keys() if key != "layer"})
    columns = ["model", "epoch", "global_step", "step", "layer"] + row_keys
    table = wandb.Table(columns=columns)
    enriched_rows = []
    for row in rows:
        enriched = dict(meta)
        enriched.update(row)
        enriched_rows.append(enriched)
        table.add_data(*(enriched.get(column) for column in columns))

    payload = {
        "branch_stats/layers": table,
        "branch_stats/num_layers": len(rows),
        "epoch": int(epoch),
        "step": int(step),
        "global_step": int(global_steps),
    }
    summary_keys = (
        "gate_1d_mean",
        "gate_3d_mean",
        "gate_graph_mean",
        "act_1d_ratio",
        "act_3d_ratio",
        "act_graph_ratio",
        "act_graph_rms",
        "w_res_1d_ratio",
        "w_res_3d_ratio",
        "w_res_graph_ratio",
        "w_skip_1d_ratio",
        "w_skip_3d_ratio",
        "w_skip_graph_ratio",
    )
    for key in summary_keys:
        value = _mean_row_metric(enriched_rows, key)
        if value is not None:
            payload[f"branch_stats/mean_{key}"] = value
    return payload

def _output_projection_norm_spec(model_name: str, layer):
    output_projection = getattr(layer, "output_projection", None)
    if output_projection is None:
        return None

    out_channels = int(output_projection.out_channels)
    out_mid = out_channels // 2
    output_slices = (("res", 0, out_mid), ("skip", out_mid, out_channels))

    if model_name == "urbandiff_3d1d":
        residual_channels = getattr(layer, "residual_channels", None)
        if residual_channels is None:
            return None
        c = int(residual_channels) // 2
        return {
            "columns": URBANDIFF_OUTPUT_PROJECTION_NORM_COLUMNS,
            "labels": URBANDIFF_OUTPUT_PROJECTION_NORM_LABELS,
            "output_slices": output_slices,
            "branch_slices": (("3d", 0, c), ("1d", c, 2 * c)),
        }

    return None


def collect_output_projection_norms(model, args):
    model_name = str(getattr(args, "model", ""))
    if not (bool(getattr(args, "debug_branch_stats", False)) and model_name == "urbandiff_3d1d"):
        return None

    denoiser = getattr(model, "model", model)
    residual_layers = getattr(denoiser, "residual_layers", None)
    if residual_layers is None:
        return None

    rows = []
    columns = None
    labels = None
    for layer_idx, layer in enumerate(residual_layers):
        spec = _output_projection_norm_spec(model_name, layer)
        if spec is None:
            return None
        columns = tuple(spec["columns"])
        labels = tuple(spec["labels"])
        row = {"layer": int(layer_idx)}
        with torch.no_grad():
            weight = layer.output_projection.weight.detach().float()
            for output_name, output_start, output_end in spec["output_slices"]:
                for branch_name, input_start, input_end in spec["branch_slices"]:
                    norm = torch.linalg.vector_norm(weight[output_start:output_end, input_start:input_end])
                    row[f"w_{output_name}_from_{branch_name}_norm"] = float(norm.detach().cpu().item())
        rows.append(row)

    if not rows or columns is None or labels is None:
        return None
    return {"rows": rows, "columns": columns, "labels": labels}




def _normalize_output_projection_norm_payload(data):
    if data is None:
        return None
    if isinstance(data, dict):
        rows = list(data.get("rows", []))
        columns = tuple(data.get("columns", URBANDIFF_OUTPUT_PROJECTION_NORM_COLUMNS))
        labels = tuple(data.get("labels", URBANDIFF_OUTPUT_PROJECTION_NORM_LABELS))
    else:
        rows = list(data or [])
        columns = URBANDIFF_OUTPUT_PROJECTION_NORM_COLUMNS
        labels = URBANDIFF_OUTPUT_PROJECTION_NORM_LABELS
    if not rows:
        return None
    return rows, columns, labels


def build_output_projection_norms_wandb_payload(data, epoch: int):
    normalized = _normalize_output_projection_norm_payload(data)
    if normalized is None:
        return None
    rows, columns, _ = normalized

    table = wandb.Table(columns=list(columns))
    for row in sorted(rows, key=lambda item: int(item.get("layer", 0))):
        table.add_data(*(float(row[column]) for column in columns))

    return {
        "branch_stats/output_projection_norms_by_layer": table,
        "branch_stats/output_projection_norms_epoch": int(epoch),
        "branch_stats/output_projection_norms_num_layers": len(rows),
    }


def save_output_projection_norm_heatmap(data, output_path: Path, model_name: str, epoch: int):
    normalized = _normalize_output_projection_norm_payload(data)
    if normalized is None:
        return None
    rows, columns, labels = normalized
    rows = sorted(rows, key=lambda item: int(item.get("layer", 0)))

    matrix = np.asarray(
        [[float(row[column]) for column in columns] for row in rows],
        dtype=float,
    )
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig_width = max(6.4, 1.3 + 1.15 * len(columns))
    fig_height = max(3.2, 1.2 + 0.34 * len(rows))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([str(int(row.get("layer", idx))) for idx, row in enumerate(rows)])
    ax.set_xlabel("output_projection block")
    ax.set_ylabel("residual layer")
    ax.set_title(f"{model_name} output_projection block L2 norms - epoch {int(epoch)}")
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("L2 norm")

    threshold = float(np.nanmax(matrix)) * 0.55 if matrix.size else 0.0
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            color = "white" if value > threshold else "black"
            ax.text(col_idx, row_idx, f"{value:.2f}", ha="center", va="center", color=color, fontsize=7)

    fig.tight_layout()
    fig.savefig(output_path, dpi=170, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return output_path


def build_model(args, device, cond_dims):
    model = Diffusion(
        model_name=args.model,
        timesteps=args.timesteps,
        image_size=args.image_size,
        in_channels=args.in_channels,
        sequence_length=args.sequence_length,
        residual_channels=args.residual_channels,
        residual_layers=args.residual_layers,
        dilation_cycle_length=args.dilation_cycle_length,
        device=device,
        condition_dropout=args.condition_dropout,
        cond_dims=cond_dims,
        debug=args.debug,
        debug_log_path=args.debug_log_path,
        debug_max_steps=args.debug_max_steps,
        debug_log_values=args.debug_log_values,
        prediction_type=args.prediction_type,
        min_snr_gamma=args.min_snr_gamma,
        cond_projection_variant=getattr(args, "cond_projection_variant", "no_bottleneck"),
        disable_side_conditioning=getattr(args, "disable_side_conditioning", False),
    ).to(device)
    model_emas = {}
    model_ema_update_steps = {}
    for spec in VALIDATION_EMA_SPECS:
        key = str(spec["key"])
        decay = float(spec["decay"])
        update_steps = int(spec["update_steps"])
        print(f"Validation EMA {key}: decay={decay:.4f} update every {update_steps} step(s)")
        model_emas[key] = ExponentialMovingAverage(model, device=device, decay=float(decay))
        model_ema_update_steps[key] = update_steps
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    return model, model_emas, model_ema_update_steps, optimizer


def train_one_epoch(model, model_emas, model_ema_update_steps, loader, optimizer, device, epoch, args, global_steps, use_wandb=False):
    model.train()
    running_loss = 0.0
    count = 0

    for step, batch in enumerate(tqdm(loader, desc=f"Train {epoch + 1}/{args.epochs}", ncols=100)):
        global_steps += 1
        patch = batch["x"].to(device).permute(0, 2, 1, 3, 4)  # (B, S, T, H, W)
        condition, condition_graph, dynamic_graph, side = batch_model_inputs(
            batch,
            device,
            args.model,
            use_side_conditioning=not bool(args.disable_side_conditioning),
        )

        collect_branch_stats = should_collect_branch_stats(args, use_wandb=use_wandb, global_steps=global_steps)
        set_branch_stats_collection(model, collect_branch_stats)

        noise = torch.randn_like(patch)
        loss = model.denoising_loss(
            patch,
            noise,
            condition=condition,
            side=side,
            condition_graph=condition_graph,
            dynamic_graph=dynamic_graph,
        )
        branch_stats = pop_branch_stats(model) if collect_branch_stats else None

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
        for ema_name, model_ema in model_emas.items():
            update_steps = int(model_ema_update_steps.get(ema_name, 1))
            if global_steps % update_steps == 0:
                model_ema.update_parameters(model)

        if step % args.log_freq == 0:
            loss_val = loss.detach().cpu().item()
            print(
                f"Epoch {epoch + 1}/{args.epochs} | Step {step}/{len(loader)} | loss={loss_val:.6f}",
                flush=True,
            )
            if use_wandb:
                log_payload = {"train/denoising_loss_step": loss_val, "epoch": epoch, "step": step}
                if False:
                    gate_stats = getattr(model.model, "last_gate_stats", None)
                    if gate_stats is not None:
                        log_payload.update(gate_stats)
                wandb.log(log_payload)

        if use_wandb and branch_stats is not None:
            branch_payload = build_branch_stats_wandb_payload(
                branch_stats,
                model_name=args.model,
                epoch=epoch,
                step=step,
                global_steps=global_steps,
            )
            if branch_payload is not None:
                wandb.log(branch_payload)

        bs = patch.shape[0]
        running_loss += float(loss.detach().cpu().item()) * bs
        count += bs

    return running_loss / max(count, 1), global_steps


@torch.no_grad()
def evaluate(model, loader, device, tag="Val", n_batches: int | None = None, use_side_conditioning: bool = False):
    model.eval()
    total_loss = 0.0
    total_count = 0
    max_batches = None if n_batches is None else int(n_batches)
    iterable = loader if max_batches is None else islice(loader, max_batches)
    total_batches = len(loader) if max_batches is None else max_batches

    for batch in tqdm(iterable, total=total_batches, desc=f"{tag}", ncols=100):
        patch = batch["x"].to(device).permute(0, 2, 1, 3, 4)
        condition, condition_graph, dynamic_graph, side = batch_model_inputs(
            batch,
            device,
            model.model_name,
            use_side_conditioning=use_side_conditioning,
        )


        noise = torch.randn_like(patch)
        loss = model.denoising_loss(
            patch,
            noise,
            condition=condition,
            side=side,
            condition_graph=condition_graph,
            dynamic_graph=dynamic_graph,
        )

        bs = patch.shape[0]
        total_loss += float(loss.detach().cpu().item()) * bs
        total_count += bs

    return total_loss / max(total_count, 1)


def snapshot_validation_batches(loader, n_batches: int) -> list[dict]:
    """Materialize one validation batch subset so every EMA sees the same examples."""
    batches = list(islice(loader, int(n_batches)))
    if not batches:
        raise RuntimeError("Validation loader produced no batches; check validation split and --n_batches.")
    return batches


def _print_test_metrics_summary(test_summary: dict) -> None:
    print(
        "[Test Metrics] "
        f"crps_fwd={test_summary.get('crps_forward', float('nan')):.6f} "
        f"crps_rev={test_summary.get('crps_reverse', float('nan')):.6f} "
        f"rmse={test_summary.get('rmse', float('nan')):.6f} "
        f"wasserstein={test_summary.get('wasserstein_multivariate', float('nan')):.6f} "
        f"energy={test_summary.get('energy', float('nan')):.6f} "
        f"mmd={test_summary.get('mmd_rbf_sigma1', float('nan')):.6f} "
        f"jsd_pair={test_summary.get('jsd_pairwise_mean', float('nan')):.6f} "
        f"jsd_g2r={test_summary.get('jsd_min_gen_to_real', float('nan')):.6f} "
        f"jsd_r2g={test_summary.get('jsd_min_real_to_gen', float('nan')):.6f} "
        f"jsd_w={test_summary.get('jsd_wasserstein', float('nan')):.6f} "
        f"dtw_pair={test_summary.get('dtw_pairwise_mean', float('nan')):.6f} "
        f"dtw_g2r={test_summary.get('dtw_min_gen_to_real', float('nan')):.6f} "
        f"dtw_r2g={test_summary.get('dtw_min_real_to_gen', float('nan')):.6f} "
        f"dtw_w={test_summary.get('dtw_wasserstein', float('nan')):.6f} "
        f"psd_pair={test_summary.get('psd_pairwise_mean', float('nan')):.6f} "
        f"psd_w={test_summary.get('psd_wasserstein', float('nan')):.6f} "
        f"ssim={test_summary.get('ssim_mean', float('nan')):.6f} "
        f"psnr={test_summary.get('psnr_mean', float('nan')):.6f} "
        f"autocorr_h1={test_summary.get('autocorr_wd_hop1', float('nan')):.6f} "
        f"autocorr_h2={test_summary.get('autocorr_wd_hop2', float('nan')):.6f} "
        f"tstr_rmse={test_summary.get('tstr_test_rmse', float('nan')):.6f}"
    )


def run_post_generation_steps(
    *,
    args,
    use_wandb: bool,
    run_dir: Path,
    run_storage_id: str,
    generated_data_dir: Path,
    city: str,
    seed: int,
    generation_elapsed_sec: float | None = None,
    test_loss_payload: dict | None = None,
):
    test_metrics = None
    if bool(args.compute_metrics):
        real_root = Path(args.metrics_real_root)
        if not real_root.exists():
            warnings.warn(
                f"Skipping test metrics: real parquet root not found at {real_root}. "
                "Set --metrics_real_root to a valid directory with <city>_<service>.parquet files."
            )
        else:
            metrics_started_at = time.perf_counter()
            test_metrics = evaluate_test_from_parquets(
                real_root=args.metrics_real_root,
                gen_run_dir=generated_data_dir,
                city=city,
                seed=int(seed),
                metrics_config=args.metrics_config,
                results_dir=run_dir,
                plot_dir=run_dir / "plots" / "test",
            )
            metrics_elapsed_sec = time.perf_counter() - metrics_started_at
            log_timer("test/metrics_total_call", metrics_elapsed_sec)
            test_summary = test_metrics.get("summary", {})
            _print_test_metrics_summary(test_summary)

            if use_wandb:
                test_timing_payload = dict(test_loss_payload or {})
                if generation_elapsed_sec is not None:
                    test_timing_payload["time/test_generate_samples_sec"] = float(generation_elapsed_sec)
                test_timing_payload["time/test_metrics_total_sec"] = metrics_elapsed_sec
                test_timing_payload.update(
                    {f"test_timing/{key}": float(value) for key, value in test_metrics.get("timings", {}).items()}
                )
                wandb.log(test_timing_payload)
                log_metrics_and_plots_to_wandb(
                    wandb_module=wandb,
                    stage="test",
                    metrics_summary=test_summary,
                    plot_paths=test_metrics.get("plot_paths", []),
                    max_images=int(args.metrics_config.get("wandb_max_images", 16)),
                )
    else:
        print("[Test Metrics] Skipping test metrics because --compute_metrics was not set.", flush=True)

    if test_metrics is None and use_wandb:
        test_timing_payload = dict(test_loss_payload or {})
        if generation_elapsed_sec is not None:
            test_timing_payload["time/test_generate_samples_sec"] = float(generation_elapsed_sec)
        if test_timing_payload:
            wandb.log(test_timing_payload)

    return test_metrics


def main():
    args = parse_args()
    if args.resume_training_from and (args.resume_generation_from or args.checkpoint):
        raise ValueError("--resume-training-from cannot be combined with inference checkpoint options")
    inference_reference = args.checkpoint or args.resume_generation_from
    resume_checkpoint_path = (
        resolve_checkpoint_reference(inference_reference, cache_dir=Path(args.run_root) / "checkpoint_cache", wandb_module=wandb)
        if inference_reference else None
    )
    training_resume_path = (
        resolve_checkpoint_reference(args.resume_training_from, cache_dir=Path(args.run_root) / "checkpoint_cache", wandb_module=wandb)
        if args.resume_training_from else None
    )
    resume_payload = require_training_checkpoint(load_checkpoint(training_resume_path), "urbandiff") if training_resume_path else None
    inference_payload = load_checkpoint(resume_checkpoint_path) if args.checkpoint and resume_checkpoint_path else None
    selected_payload = resume_payload or inference_payload
    checkpoint_args = selected_payload.get("args") if isinstance(selected_payload, dict) else None
    if isinstance(checkpoint_args, dict):
        args = apply_checkpoint_args(args, checkpoint_args, label="ResumeTraining" if resume_payload else "Checkpoint")
    resume_run_dir = infer_run_dir_from_checkpoint(resume_checkpoint_path) if resume_checkpoint_path else None
    resume_run_storage_id = safe_path_name(resume_run_dir.name) if resume_run_dir is not None else None

    # Initialize W&B
    use_wandb = HAS_WANDB and not args.wandb_disabled
    if use_wandb:
        wandb_config = dict(vars(args))
        wandb_config.update(
            {
                "learning_rate": args.lr,
                "validation_ema_specs": list(VALIDATION_EMA_SPECS),
                "primary_ema_key": PRIMARY_EMA_KEY,
                "metrics_results_root": args.run_root,
                "resumed_from_run_id": (resume_payload or {}).get("source_run", {}).get("run_id"),
                "resumed_from_epoch": (resume_payload or {}).get("epoch"),
            }
        )
        wandb_init_kwargs = {
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "name": args.wandb_run_name,
            "config": wandb_config,
            "tags": [f"conditioning_source={args.conditioning_source}"],
        }
        if resume_run_storage_id and not training_resume_path:
            wandb_init_kwargs.update({"id": resume_run_storage_id, "resume": "allow"})
        wandb.init(**wandb_init_kwargs)
        print(f"W&B run initialized: {wandb.run.name}")
    else:
        if HAS_WANDB:
            print("W&B logging disabled")
        else:
            print("W&B not installed, skipping initialization")

    run_name = args.wandb_run_name
    if use_wandb and wandb.run is not None and getattr(wandb.run, "name", None):
        run_name = wandb.run.name
    if not run_name:
        run_name = f"{args.model}_seed{args.seed}"

    run_storage_id = resume_run_storage_id or checkpoint_run_id(str(run_name))
    run_root = resume_run_dir.parent if resume_run_dir is not None else Path(args.run_root)
    run_dir = run_root / run_storage_id
    generated_data_dir = run_dir / "generated_data"
    if use_wandb:
        wandb.config.update(
            {
                "run_storage_id": run_storage_id,
                "run_dir": str(run_dir),
            },
            allow_val_change=True,
        )

    set_seed(args.seed)
    device = setup_device(args.cpu)
    print(f"Using device: {device}")
    print(f"Run artifact directory: {run_dir}")

    train_loader, val_loader, test_loader = build_loaders(args)
    # Print and log split summary by city at training start.
    split_rows = summarize_datasets_by_city(
        train_loader.dataset,
        val_loader.dataset,
        test_loader.dataset,
    )
    print("Dataset split summary (samples per city):")
    print(format_split_summary_table(split_rows))
    if use_wandb:
        split_table = wandb.Table(columns=["city", "train_samples", "val_samples", "test_samples"])
        for row in split_rows:
            split_table.add_data(
                row["city"],
                row["train_samples"],
                row["val_samples"],
                row["test_samples"],
            )
        wandb.log({"dataset_split_summary": split_table})

    first_sample = train_loader.dataset[0]
    cond_dims = int(first_sample["context"].shape[0])

    args.cond_dims = cond_dims
    context_metadata = first_sample.get("metadata", {})
    context_channel_order = list(context_metadata.get("context_channels", []))
    context_mapping_version = context_metadata.get("context_mapping_version")
    model, model_emas, model_ema_update_steps, optimizer = build_model(args, device, cond_dims=cond_dims)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    condition_projection = getattr(model.model, "CondProjection", None)
    condition_projection_parameter_shapes = {
        name: list(parameter.shape)
        for name, parameter in condition_projection.named_parameters()
    } if condition_projection is not None else {}
    if use_wandb:
        wandb.config.update(
            {
                "conditioning_source": args.conditioning_source,
                "context_channel_order": context_channel_order,
                "context_mapping_version": context_mapping_version,
                "cond_dims": cond_dims,
                "cond_projection_dims": getattr(model.model, "cond_projection_dims", None),
                "cond_projection_parameter_shapes": condition_projection_parameter_shapes,
                "total_parameters": total_parameters,
                "trainable_parameters": trainable_parameters,
            },
            allow_val_change=True,
        )
    if PRIMARY_EMA_KEY not in model_emas:
        raise RuntimeError(f"Primary EMA {PRIMARY_EMA_KEY} is missing from validation EMA set")

    best_val = float("inf")
    patience_counter = 0
    global_steps = 0
    start_epoch = 0
    if resume_payload is not None:
        validate_checkpoint_conditioning(
            resume_payload,
            conditioning_source=args.conditioning_source,
            cond_dims=cond_dims,
        )
        model.load_state_dict(resume_payload["models"]["raw"])
        for ema_name, ema_state in resume_payload["models"].get("emas", {}).items():
            if ema_name not in model_emas:
                raise ValueError(f"Checkpoint EMA {ema_name!r} is not configured")
            model_emas[ema_name].load_state_dict(ema_state)
        optimizer.load_state_dict(resume_payload["optimizers"]["optimizer"])
        training_state = resume_payload.get("training_state", {})
        best_val = float(training_state.get("best_val", float("inf")))
        patience_counter = int(training_state.get("patience_counter", 0))
        global_steps = int(resume_payload.get("global_step", 0))
        start_epoch = int(resume_payload["epoch"])
        if start_epoch >= int(args.epochs):
            raise ValueError(f"Resume checkpoint epoch {start_epoch} must be less than --epochs {args.epochs}")
        restore_rng_state(resume_payload.get("rng_state"))
        print(f"[ResumeTraining] Loaded {training_resume_path}; continuing at epoch {start_epoch + 1}")
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.model}_best.pth"
    print(f"Best checkpoint path: {ckpt_path}")
    latest_periodic_path = None

    def save_periodic_checkpoint(epoch_number: int, *, final: bool = False) -> Path:
        nonlocal latest_periodic_path
        payload = build_training_checkpoint(
            trainer="urbandiff",
            epoch=epoch_number,
            global_step=global_steps,
            models={"raw": model.state_dict(), "emas": {name: ema.state_dict() for name, ema in model_emas.items()}},
            optimizers={"optimizer": optimizer.state_dict()},
            schedulers={},
            training_state={
                "best_val": best_val,
                "patience_counter": patience_counter,
                "early_stopping_monitor": args.early_stopping_monitor,
            },
            args=vars(args),
            config=CONFIG,
            source_run={
                "run_id": getattr(getattr(wandb, "run", None), "id", None) if use_wandb else None,
                "run_name": str(run_name),
                "parent_run_id": (resume_payload or {}).get("source_run", {}).get("run_id"),
            },
        )
        latest_periodic_path = atomic_torch_save(payload, checkpoint_path(ckpt_dir, epoch_number))
        print(f"[Checkpoint] Saved {latest_periodic_path}", flush=True)
        if use_wandb:
            publish_checkpoint_artifact(wandb, latest_periodic_path, trainer="urbandiff", epoch=epoch_number, final=final)
        return latest_periodic_path
    val_distr_table = None
    last_output_projection_norm_rows = None
    last_output_projection_norm_epoch = None
    if use_wandb:
        val_distr_table = wandb.Table(
            columns=["epoch", "metric", "mean", "p05", "p50", "p95", "n_cells", "n_samples", "n_batches"]
        )

    if resume_checkpoint_path is not None:
        print(f"[ResumeGeneration] Skipping training; resuming post-training stage from {resume_checkpoint_path}")

    for epoch in range(start_epoch if resume_checkpoint_path is None else args.epochs, args.epochs):
        epoch_started_at = time.perf_counter()
        train_started_at = time.perf_counter()
        train_loss, global_steps = train_one_epoch(
            model,
            model_emas,
            model_ema_update_steps,
            train_loader,
            optimizer,
            device,
            epoch,
            args,
            global_steps,
            use_wandb=use_wandb,
        )
        train_elapsed_sec = time.perf_counter() - train_started_at
        epoch_number = epoch + 1
        log_timer(f"epoch {epoch_number}/{args.epochs} train", train_elapsed_sec)

        if bool(args.disable_validation):
            epoch_elapsed_sec = time.perf_counter() - epoch_started_at
            log_timer(f"epoch {epoch + 1}/{args.epochs} total", epoch_elapsed_sec)
            print(f"[Epoch {epoch + 1}/{args.epochs}] train={train_loss:.6f} | validation disabled")
            checkpoint_payload = {
                "model": model.state_dict(),
                "model_ema": model_emas[PRIMARY_EMA_KEY].module.state_dict(),
                "model_ema_key": PRIMARY_EMA_KEY,
                "validation_ema_specs": list(VALIDATION_EMA_SPECS),
                "args": vars(args),
                "run_name": str(run_name),
                "epoch": int(epoch + 1),
                "val_rmse": None,
                "val_denoising_loss": None,
                "early_stopping_monitor": "disabled",
                "early_stopping_value": None,
            }
            torch.save(checkpoint_payload, ckpt_path)
            if use_wandb:
                log_payload = {
                    "train/denoising_loss": train_loss,
                    "epoch": epoch_number,
                    "time/train_epoch_sec": train_elapsed_sec,
                    "time/epoch_sec": epoch_elapsed_sec,
                }
                output_projection_norm_rows = collect_output_projection_norms(model, args)
                output_projection_payload = build_output_projection_norms_wandb_payload(
                    output_projection_norm_rows,
                    epoch=epoch_number,
                )
                if output_projection_payload is not None:
                    last_output_projection_norm_rows = output_projection_norm_rows
                    last_output_projection_norm_epoch = epoch_number
                    log_payload.update(output_projection_payload)
                wandb.log(log_payload)
            if checkpoint_due(epoch_number, args.epochs, args.checkpoint_every):
                save_periodic_checkpoint(epoch_number, final=epoch_number == args.epochs)
            continue

        ema_results = {}
        should_eval_rmse = int(args.val_rmse_every) > 0 and (
            epoch_number == 1 or epoch_number % int(args.val_rmse_every) == 0 or epoch_number == args.epochs
        )
        should_eval_distr = int(args.val_distr_every) > 0 and (
            epoch_number == 1 or epoch_number % int(args.val_distr_every) == 0 or epoch_number == args.epochs
        )
        val_batches = snapshot_validation_batches(val_loader, int(args.val_rmse_n_batches))
        validation_models = [(RAW_VALIDATION_KEY, model)]
        validation_models.extend((ema_name, model_ema.module) for ema_name, model_ema in model_emas.items())
        for validation_name, validation_model in validation_models:
            validation_model.eval()

            val_denoising_started_at = time.perf_counter()
            val_denoising_loss = evaluate(
                validation_model,
                val_batches,
                device,
                tag=f"Val denoising {validation_name}",
                n_batches=None,
                use_side_conditioning=not bool(args.disable_side_conditioning),
            )
            val_denoising_elapsed_sec = time.perf_counter() - val_denoising_started_at
            log_timer(f"epoch {epoch + 1}/{args.epochs} validation denoising {validation_name}", val_denoising_elapsed_sec)

            metrics_payload = None
            val_metrics_elapsed_sec = 0.0
            if should_eval_rmse:
                val_metrics_started_at = time.perf_counter()
                metrics_payload = evaluate_sampled_batch_rmse(
                    val_batches,
                    device,
                    n_batches=len(val_batches),
                    plot_dir=None,
                    plot_n_cells=0,
                    sample_fn_batch=lambda batch, dev, sampled_model=validation_model: sample_diffusion_batch_for_rmse(
                        sampled_model,
                        batch,
                        dev,
                        use_side_conditioning=not bool(args.disable_side_conditioning),
                        fast_sampling=bool(args.validation_fast_sampling),
                    ),
                    progress_desc=f"Validation metrics {validation_name}",
                )
                if metrics_payload is None:
                    raise RuntimeError("Validation RMSE could not be computed; check --n_batches and validation loader size.")
                val_metrics_elapsed_sec = time.perf_counter() - val_metrics_started_at
                log_timer(f"epoch {epoch + 1}/{args.epochs} validation metrics {validation_name}", val_metrics_elapsed_sec)

            ema_results[validation_name] = {
                "val_denoising_loss": float(val_denoising_loss),
                "val_rmse": None if metrics_payload is None else float(metrics_payload["rmse"]),
                "denoising_elapsed_sec": float(val_denoising_elapsed_sec),
                "metrics_elapsed_sec": float(val_metrics_elapsed_sec),
                "metrics_payload": metrics_payload,
            }

        val_distr_payload = None
        val_distr_elapsed_sec = 0.0
        if should_eval_distr:
            val_distr_started_at = time.perf_counter()
            distr_model = model_emas[PRIMARY_EMA_KEY].module
            distr_model.eval()
            val_distr_payload = evaluate_distributional_validation(
                distr_model,
                val_loader,
                device,
                n_batches=int(args.val_distr_n_batches),
                n_samples=int(args.val_distr_samples),
                n_cells=int(args.val_distr_n_cells),
                seed=int(args.seed) + int(epoch_number),
                use_side_conditioning=not bool(args.disable_side_conditioning),
                fast_sampling=bool(args.validation_fast_sampling),
            )
            val_distr_elapsed_sec = time.perf_counter() - val_distr_started_at
            log_timer(f"epoch {epoch_number}/{args.epochs} validation distributional", val_distr_elapsed_sec)

        epoch_elapsed_sec = time.perf_counter() - epoch_started_at
        log_timer(f"epoch {epoch + 1}/{args.epochs} total", epoch_elapsed_sec)

        primary_result = ema_results[PRIMARY_EMA_KEY]
        val_denoising_loss = primary_result["val_denoising_loss"]
        val_rmse = primary_result["val_rmse"]
        ema_summary = []
        for ema_name, result in ema_results.items():
            text = f"{ema_name}: denoise={result['val_denoising_loss']:.6f}"
            if result["val_rmse"] is not None:
                text += f" rmse={result['val_rmse']:.6f}"
            ema_summary.append(text)
        print(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"train={train_loss:.6f} | " + " | ".join(ema_summary)
        )
        for ema_name, result in ema_results.items():
            if result["metrics_payload"] is not None:
                payload = result["metrics_payload"]
                print(
                    f"[Val {ema_name}] "
                    f"denoising={result['val_denoising_loss']:.6f} "
                    f"rmse={result['val_rmse']:.6f} "
                    f"n_batches={payload['n_selected_batches']} "
                    f"n_patches={payload['n_selected_patches']}"
                )
            else:
                print(f"[Val {ema_name}] denoising={result['val_denoising_loss']:.6f}")
        if val_distr_payload is not None:
            summary_text = []
            for metric_name, stats in val_distr_payload["summary"].items():
                summary_text.append(
                    f"{metric_name}: mean={stats['mean']:.6f} p50={stats['p50']:.6f} p05={stats['p05']:.6f} p95={stats['p95']:.6f}"
                )
            print(
                f"[Val distributional {PRIMARY_EMA_KEY}] "
                f"n_batches={val_distr_payload['n_batches']} "
                f"n_patches={val_distr_payload['n_patches']} "
                f"n_cells={val_distr_payload['n_cells']} "
                f"n_groups={val_distr_payload['n_cell_service_groups']} "
                f"n_samples={val_distr_payload['n_samples']} | "
                + " | ".join(summary_text)
            )

        if use_wandb:
            log_payload = {
                "train/denoising_loss": train_loss,
                "epoch": epoch + 1,
                "time/train_epoch_sec": train_elapsed_sec,
                "time/epoch_sec": epoch_elapsed_sec,
            }
            for ema_name, result in ema_results.items():
                log_payload[f"val/{ema_name}/denoising_loss"] = result["val_denoising_loss"]
                log_payload[f"time/val_denoising_sec/{ema_name}"] = result["denoising_elapsed_sec"]
                if result["val_rmse"] is not None:
                    log_payload[f"val/{ema_name}/rmse"] = result["val_rmse"]
                    log_payload[f"time/val_rmse_sec/{ema_name}"] = result["metrics_elapsed_sec"]
            output_projection_norm_rows = collect_output_projection_norms(model, args)
            output_projection_payload = build_output_projection_norms_wandb_payload(
                output_projection_norm_rows,
                epoch=epoch_number,
            )
            if output_projection_payload is not None:
                last_output_projection_norm_rows = output_projection_norm_rows
                last_output_projection_norm_epoch = epoch_number
                log_payload.update(output_projection_payload)
            if val_distr_payload is not None:
                log_payload["time/val_distributional_sec"] = val_distr_elapsed_sec
                log_payload["val_distr/n_batches"] = val_distr_payload["n_batches"]
                log_payload["val_distr/n_patches"] = val_distr_payload["n_patches"]
                log_payload["val_distr/n_cells"] = val_distr_payload["n_cells"]
                log_payload["val_distr/n_cell_service_groups"] = val_distr_payload["n_cell_service_groups"]
                log_payload["val_distr/n_samples"] = val_distr_payload["n_samples"]
                for metric_name, stats in val_distr_payload["summary"].items():
                    for stat_name, value in stats.items():
                        log_payload[f"val_distr/{metric_name}_{stat_name}"] = value
                if val_distr_table is not None:
                    for row in val_distr_payload["rows"]:
                        val_distr_table.add_data(
                            epoch_number,
                            row["metric"],
                            row["mean"],
                            row["p05"],
                            row["p50"],
                            row["p95"],
                            val_distr_payload["n_cells"],
                            val_distr_payload["n_samples"],
                            val_distr_payload["n_batches"],
                        )
                    log_payload["val_distr/distribution_table"] = val_distr_table
            wandb.log(log_payload)

        monitor_value = val_denoising_loss if args.early_stopping_monitor == "val_denoising_loss" else val_rmse
        monitor_name = str(args.early_stopping_monitor)
        if monitor_value is not None:
            monitor_value = float(monitor_value)
            if monitor_value < best_val - float(args.early_stopping_min_delta):
                best_val = monitor_value
                patience_counter = 0
                checkpoint_payload = {
                    "model": model.state_dict(),
                    "model_ema": model_emas[PRIMARY_EMA_KEY].module.state_dict(),
                    "model_ema_key": PRIMARY_EMA_KEY,
                    "validation_ema_specs": list(VALIDATION_EMA_SPECS),
                    "args": vars(args),
                    "run_name": str(run_name),
                    "epoch": int(epoch + 1),
                    "val_rmse": val_rmse,
                    "val_denoising_loss": val_denoising_loss,
                    "early_stopping_monitor": monitor_name,
                    "early_stopping_value": monitor_value,
                }
                torch.save(checkpoint_payload, ckpt_path)
                print(f"Saved best checkpoint to {ckpt_path}")
                if use_wandb:
                    best_payload = {
                        f"best/primary_ema/{monitor_name}": monitor_value,
                    }
                    if monitor_name == "val_rmse":
                        best_payload["best/queue/rmse"] = monitor_value
                    wandb.log(best_payload)
                    log_checkpoint_artifact(
                        ckpt_path,
                        run_name=str(run_name),
                        model_name=str(args.model),
                        epoch=epoch + 1,
                        validation_metric=monitor_value,
                    )
            else:
                if (epoch + 1) >= int(args.early_stopping_min_epoch):
                    patience_counter += 1
                    print(
                        f"No val improvement. Early stop patience {patience_counter}/{args.early_stopping_patience}",
                        flush=True,
                    )
                    if patience_counter >= args.early_stopping_patience:
                        print(f"Early stopping triggered at epoch {epoch + 1} (best {monitor_name}={best_val:.6f})")
                        save_periodic_checkpoint(epoch_number, final=True)
                        break
                else:
                    print(
                        f"No val improvement before min epoch {args.early_stopping_min_epoch}; patience not incremented.",
                        flush=True,
                    )
        if checkpoint_due(epoch_number, args.epochs, args.checkpoint_every):
            save_periodic_checkpoint(epoch_number, final=epoch_number == args.epochs)

    if use_wandb and last_output_projection_norm_rows is not None:
        heatmap_epoch = int(last_output_projection_norm_epoch or 0)
        heatmap_path = run_dir / "plots" / "branch_stats" / f"output_projection_norm_heatmap_epoch_{heatmap_epoch}.png"
        saved_heatmap_path = save_output_projection_norm_heatmap(
            last_output_projection_norm_rows,
            heatmap_path,
            model_name=str(args.model),
            epoch=heatmap_epoch,
        )
        if saved_heatmap_path is not None:
            wandb.log(
                {
                    "branch_stats/output_projection_norm_heatmap": wandb.Image(str(saved_heatmap_path)),
                    "branch_stats/output_projection_norm_heatmap_epoch": heatmap_epoch,
                    "epoch": heatmap_epoch,
                }
            )
            wandb.run.summary["branch_stats/output_projection_norm_heatmap_path"] = str(saved_heatmap_path)

    checkpoint_for_generation = resume_checkpoint_path or (ckpt_path if ckpt_path.exists() else latest_periodic_path)
    test_model = model_emas[PRIMARY_EMA_KEY].module
    checkpoint_for_generation = Path(checkpoint_for_generation)
    if checkpoint_for_generation.exists():
        checkpoint = load_checkpoint(checkpoint_for_generation, map_location=device)
        validate_checkpoint_conditioning(
            checkpoint,
            conditioning_source=args.conditioning_source,
            cond_dims=cond_dims,
        )
        if use_wandb and bool(args.disable_validation):
            log_checkpoint_artifact(
                checkpoint_for_generation,
                run_name=str(run_name),
                model_name=str(args.model),
                epoch=int(checkpoint.get("epoch", args.epochs)) if isinstance(checkpoint, dict) else int(args.epochs),
                validation_metric=None,
                validation_metric_name="validation_disabled",
            )
            wandb.run.summary["generation_checkpoint_path"] = str(checkpoint_for_generation)
        if is_training_checkpoint(checkpoint, "urbandiff"):
            model.load_state_dict(checkpoint["models"]["raw"])
            ema_states = checkpoint["models"].get("emas", {})
            if args.weights == "ema" and ema_states:
                ema_key = PRIMARY_EMA_KEY if PRIMARY_EMA_KEY in ema_states else next(iter(ema_states))
                model_emas[ema_key].load_state_dict(ema_states[ema_key])
                test_model = model_emas[ema_key].module
            else:
                test_model = model
            print(f"Loaded {args.weights} weights from full checkpoint {checkpoint_for_generation}")
        else:
            model.load_state_dict(checkpoint["model"])
            if "model_ema" in checkpoint and args.weights == "ema":
                ema_key = str(checkpoint.get("model_ema_key", PRIMARY_EMA_KEY))
                if ema_key not in model_emas:
                    print(f"[WARN] Checkpoint EMA key {ema_key!r} is not configured; loading it into {PRIMARY_EMA_KEY}.")
                    ema_key = PRIMARY_EMA_KEY
                model_emas[ema_key].module.load_state_dict(checkpoint["model_ema"])
                test_model = model_emas[ema_key].module
                print(f"Loaded EMA weights ({ema_key}) from {checkpoint_for_generation} before test evaluation")
            else:
                test_model = model
                print(f"Using raw model weights from {checkpoint_for_generation}.")
    elif resume_checkpoint_path is not None:
        raise FileNotFoundError(f"--resume_generation_from checkpoint not found: {resume_checkpoint_path}")
    else:
        print(f"[WARN] No checkpoint found at {ckpt_path}; using current {PRIMARY_EMA_KEY} weights.")

    test_model.eval()
    print("Using loaded generation weights for final test denoising and generation")

    test_eval_started_at = time.perf_counter()
    test_loss = evaluate(
        test_model,
        test_loader,
        device,
        tag="Test",
        use_side_conditioning=not bool(args.disable_side_conditioning),
    )
    test_eval_elapsed_sec = time.perf_counter() - test_eval_started_at
    log_timer("test/denoising", test_eval_elapsed_sec)
    print(f"Test loss: {test_loss:.6f}")

    # Save generated test samples locally (same output family as UrbanDiff).
    print("Generating samples on test set (saved locally, not logged)...")
    generate_model = test_model
    generation_started_at = time.perf_counter()
    generated_files = generate_model.generate(
        model_name=args.model,
        dataloader=test_loader,
        seed=args.seed,
        cpu=bool(args.cpu),
        run_name=run_storage_id,
        output_dir=str(run_root),
        patch_size=args.image_size,
        stride=None,
        use_side_conditioning=not bool(args.disable_side_conditioning),
        n_date_shifts=int(args.n_date_shifts),
        fast_sampling=False,
    )
    generation_elapsed_sec = time.perf_counter() - generation_started_at
    log_timer("test/generate_samples", generation_elapsed_sec)
    print(f"Generated files: {generated_files}")

    run_post_generation_steps(
        args=args,
        use_wandb=use_wandb,
        run_dir=run_dir,
        run_storage_id=run_storage_id,
        generated_data_dir=generated_data_dir,
        city=args.test_cities[0],
        seed=int(args.seed),
        generation_elapsed_sec=generation_elapsed_sec,
        test_loss_payload={
            "test/denoising_loss": test_loss,
            "time/test_denoising_sec": test_eval_elapsed_sec,
        },
    )

    if use_wandb:
        wandb.finish()
        print("W&B run finished")


if __name__ == "__main__":
    main()
