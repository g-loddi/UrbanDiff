#!/usr/bin/env python3
"""Train/evaluate OpenDiff on aligned multiservice NetMob Zarr traffic."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

try:
    import wandb

    HAS_WANDB = True
except ImportError:
    wandb = None
    HAS_WANDB = False

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training_checkpoints import (
    is_training_checkpoint,
    load_checkpoint,
    publish_checkpoint_artifact,
    require_training_checkpoint,
    resolve_checkpoint_reference,
)

try:
    from opendiff.diffusion_model.dataset_netmob_zarr import SERVICES, T_COLS, get_dataloader, split_cities_from_config
    from opendiff.diffusion_model.main_model import OpenDiff
    from opendiff.diffusion_model.utils import train
except ImportError:
    from dataset_netmob_zarr import SERVICES, T_COLS, get_dataloader, split_cities_from_config
    from main_model import OpenDiff
    from utils import train

def resolve_path(path: str | Path, *, base: Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.exists() or candidate.is_absolute():
        return candidate
    if base is not None:
        base_candidate = base / candidate
        if base_candidate.exists():
            return base_candidate
    repo_candidate = Path(__file__).resolve().parents[2] / candidate
    if repo_candidate.exists():
        return repo_candidate
    return candidate


def resolve_output_path(path: str | Path, *, base: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else base / candidate


def safe_run_name(value: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value)).strip("_")
    return safe or "opendiff_netmob"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenDiff NetMob multiservice Zarr training")
    parser.add_argument("--zarr-path", required=True, help="Aligned multiservice Zarr built by build_netmob_multiservice_zarr.py")
    parser.add_argument("--split-id", type=int, required=True)
    parser.add_argument("--model-config", default="../../configs/model_config.json")
    parser.add_argument("--config", default="base.yaml", help="OpenDiff diffusion config under config/ unless absolute.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nsample", type=int, default=1)
    parser.add_argument("--n-date-shifts", type=int, default=8, help="Number of date-shifted generated samples to write; offsets are i*364 days.")
    parser.add_argument("--modelfolder", default="", help="Load ./save/<modelfolder>/model.pth and skip training.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size; batches are chunk-local.")
    parser.add_argument("--epochs", type=int, default=None, help="Override config train.epochs.")
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--resume-training-from", default=None)
    parser.add_argument("--checkpoint", default=None, help="Local path or wandb:// artifact used for generation.")
    parser.add_argument("--weights", choices=("raw",), default="raw")
    parser.add_argument("--pin-memory", action="store_true", help="Use pinned host memory in DataLoaders.")
    parser.add_argument("--max-rows-per-city", type=int, default=0, help="Debug only; <=0 means all rows.")
    parser.add_argument("--valid-epoch-interval", type=int, default=1)
    parser.add_argument("--disable-validation", action="store_true", help="Skip validation during training while still building the validation split metadata.")
    parser.add_argument("--validation-metric", choices=["rmse", "denoising_loss"], default="rmse")
    parser.add_argument("--val-n-batches", type=int, default=8, help="Validation batches used for RMSE/loss; <=0 means all batches.")
    parser.add_argument("--val-rmse-nsample", type=int, default=1)
    parser.add_argument("--run-root", default="run")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--generated-data-dir", default=None)
    parser.add_argument("--compute-metrics", action="store_true")
    parser.add_argument("--metrics-real-root", default="../../data/real_data_by_service_20cities")
    parser.add_argument("--wandb_project", "--wandb-project", dest="wandb_project", default=None, help="W&B project name.")
    parser.add_argument("--wandb_entity", "--wandb-entity", dest="wandb_entity", default=None, help="W&B entity/team name.")
    parser.add_argument("--wandb_run_name", "--wandb-run-name", dest="wandb_run_name", default=None, help="W&B run name.")
    parser.add_argument("--wandb_disabled", "--wandb-disabled", dest="wandb_disabled", action="store_true", help="Disable W&B logging.")
    parser.add_argument("--wandb_mode", "--wandb-mode", dest="wandb_mode", default=None, help="W&B mode, e.g. online, offline, disabled.")
    parser.add_argument("--wandb_tags", "--wandb-tags", dest="wandb_tags", nargs="*", default=[], help="W&B tags.")
    parser.add_argument("--wandb_log_freq", "--wandb-log-freq", dest="wandb_log_freq", type=int, default=100, help="Log train step loss every N optimizer steps.")
    return parser.parse_args()


def load_diffusion_config(config_name: str, *, base: Path) -> dict:
    path = Path(config_name)
    if not path.exists() and not path.is_absolute():
        local_path = base / "config" / config_name
        path = local_path if local_path.exists() else Path("config") / config_name
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def metadata_values(metadata: dict, key: str) -> list:
    values = metadata[key]
    if torch.is_tensor(values):
        return values.detach().cpu().tolist()
    if isinstance(values, np.ndarray):
        return values.tolist()
    if isinstance(values, (list, tuple)):
        return list(values)
    return [values]


def dataset_city_counts(dataset) -> dict[str, int]:
    return dict(getattr(dataset, "city_counts", {}))


def split_summary_rows(train_loader, valid_loader, test_loader, train_cities, val_cities, test_cities) -> list[dict[str, int | str]]:
    train_counts = dataset_city_counts(train_loader.dataset)
    val_counts = dataset_city_counts(valid_loader.dataset)
    test_counts = dataset_city_counts(test_loader.dataset)
    city_order = list(dict.fromkeys(list(train_cities) + list(val_cities) + list(test_cities)))
    return [
        {
            "city": city,
            "train_samples": int(train_counts.get(city, 0)),
            "val_samples": int(val_counts.get(city, 0)),
            "test_samples": int(test_counts.get(city, 0)),
        }
        for city in city_order
    ]


def init_wandb_run(args, *, config, train_cities, val_cities, test_cities, dataset_rows, run_dir, checkpoint_dir, generated_data_dir):
    if bool(args.wandb_disabled) or not args.wandb_project:
        if HAS_WANDB:
            print("W&B logging disabled")
        else:
            print("W&B not installed, skipping initialization")
        return None
    if not HAS_WANDB:
        raise RuntimeError("--wandb_project was set but the wandb package is not installed")

    wandb_config = dict(vars(args))
    wandb_config.update(
        {
            "opendiff_config": config,
            "services": list(SERVICES),
            "target_channels": len(SERVICES),
            "train_cities": list(train_cities),
            "val_cities": list(val_cities),
            "test_cities": list(test_cities),
            "dataset_rows": dict(dataset_rows),
            "run_dir": str(run_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "generated_data_dir": str(generated_data_dir),
            "pin_memory": bool(args.pin_memory),
            "num_workers": int(args.num_workers),
        }
    )
    run_name = args.wandb_run_name or args.run_name or f"opendiff_netmob_multiservice_split{args.split_id}_seed{args.seed}"
    init_kwargs = {
        "project": args.wandb_project,
        "entity": args.wandb_entity,
        "name": run_name,
        "config": wandb_config,
        "tags": list(args.wandb_tags or []),
    }
    if args.wandb_mode:
        init_kwargs["mode"] = args.wandb_mode
    run = wandb.init(**init_kwargs)
    print(f"W&B run initialized: {run.name}")
    return run


def log_split_summary_to_wandb(wandb_module, rows: list[dict]) -> None:
    table = wandb_module.Table(columns=["city", "train_samples", "val_samples", "test_samples"])
    for row in rows:
        table.add_data(row["city"], row["train_samples"], row["val_samples"], row["test_samples"])
    wandb_module.log({"dataset_split_summary": table})


def log_checkpoint_artifact_to_wandb(wandb_module, checkpoint_path: Path, *, args, epoch: int) -> None:
    if not checkpoint_path.exists():
        return
    artifact = wandb_module.Artifact(
        name=f"opendiff-netmob-multiservice-split{args.split_id}-seed{args.seed}",
        type="model",
        metadata={
            "services": list(SERVICES),
            "split_id": int(args.split_id),
            "seed": int(args.seed),
            "epoch": int(epoch),
        },
    )
    artifact.add_file(str(checkpoint_path), name="model.pth")
    wandb_module.log_artifact(artifact, aliases=["final", f"epoch-{int(epoch)}"])
    if getattr(wandb_module, "run", None) is not None:
        wandb_module.run.summary["final_checkpoint_path"] = str(checkpoint_path)


@torch.no_grad()
def generate_netmob_parquet(model, test_loader, *, n_date_shifts: int, seed: int, output_dir: Path) -> list[Path]:
    """
    Generate canonical metrics parquet files, one per service.

    See Paper Methodology: OpenDiff is adapted to the NetMob cell-level setting
    while preserving its satellite-conditioned generation interface.
    """
    n_date_shifts = int(n_date_shifts)
    if n_date_shifts <= 0:
        raise ValueError(f"n_date_shifts must be >= 1, got {n_date_shifts}")
    shifts = tuple(i * 364 for i in range(n_date_shifts))
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    services = list(getattr(test_loader.dataset, "services", SERVICES))
    frames_by_key: dict[tuple[str, str], list[pd.DataFrame]] = {}
    print(
        "OpenDiff generate will produce test_rows * n_date_shifts rows per service "
        f"with n_date_shifts={n_date_shifts} shifts={shifts}",
        flush=True,
    )

    for batch in tqdm(test_loader, desc="Generate canonical parquets", ncols=100):
        samples, _target, _observed_time = model.evaluate(batch, n_date_shifts)
        generated_samples = samples.detach().cpu().numpy().astype(np.float32, copy=False)
        if generated_samples.shape[1:] != (n_date_shifts, len(services), len(T_COLS)):
            raise ValueError(
                f"Expected generated shape (*, {n_date_shifts}, {len(services)}, {len(T_COLS)}), "
                f"got {generated_samples.shape}"
            )

        metadata = batch["metadata"]
        cities = [str(x) for x in metadata_values(metadata, "city")]
        dates = [str(x) for x in metadata_values(metadata, "date")]
        rows = [int(x) for x in metadata_values(metadata, "row")]
        cols = [int(x) for x in metadata_values(metadata, "col")]
        shifted_dates_by_idx = [
            [(pd.Timestamp(date) + pd.Timedelta(days=shift)).strftime("%Y%m%d") for date in dates]
            for shift in shifts
        ]

        for service_idx, service in enumerate(services):
            for shift_idx in range(n_date_shifts):
                generated = generated_samples[:, shift_idx]
                frame = pd.DataFrame(
                    {
                        "city": cities,
                        "date": shifted_dates_by_idx[shift_idx],
                        "service": str(service),
                        "row": rows,
                        "col": cols,
                    }
                )
                for idx, col_name in enumerate(T_COLS):
                    frame[col_name] = generated[:, service_idx, idx]
                for (city, service_name), sub in frame.groupby(["city", "service"], sort=False):
                    frames_by_key.setdefault((str(city), str(service_name)), []).append(sub.copy())

    out_paths: list[Path] = []
    for (city, service), frames in sorted(frames_by_key.items()):
        out = pd.concat(frames, ignore_index=True)
        out = out[["city", "service", "date", "row", "col"] + T_COLS]
        parquet_path = output_dir / f"{city}_{service}_seed{int(seed)}.parquet"
        out.to_parquet(parquet_path, index=False)
        out_paths.append(parquet_path)
        print(f"[write] {parquet_path} rows={len(out)}")
    if not out_paths:
        raise RuntimeError("No generated parquet files were written.")
    return out_paths


def compute_metrics_if_requested(args, *, run_dir: Path, generated_data_dir: Path, test_city: str, wandb_module=None) -> None:
    if not bool(args.compute_metrics):
        print("[Test Metrics] Skipping test metrics because --compute-metrics was not set.")
        return
    from metrics import CONFIG, evaluate_test_from_parquets, log_metrics_and_plots_to_wandb

    metrics_config = dict(CONFIG.get("metrics_config", {}))
    metrics_config["real_root"] = str(args.metrics_real_root)
    metrics_config["results_root"] = str(run_dir)
    test_metrics = evaluate_test_from_parquets(
        real_root=args.metrics_real_root,
        gen_run_dir=generated_data_dir,
        city=test_city,
        seed=int(args.seed),
        metrics_config=metrics_config,
        results_dir=run_dir,
        plot_dir=run_dir / "plots" / "test",
    )
    print(f"[Test Metrics] summary={test_metrics.get('summary', {})}")
    if wandb_module is not None:
        log_metrics_and_plots_to_wandb(
            wandb_module=wandb_module,
            stage="test",
            metrics_summary=test_metrics.get("summary", {}),
            plot_paths=test_metrics.get("plot_paths", []),
            max_images=int(metrics_config.get("wandb_max_images", 16)),
        )
        timing_payload = {f"time/test_{key}": value for key, value in test_metrics.get("timings", {}).items()}
        if timing_payload:
            wandb_module.log(timing_payload)


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    args.zarr_path = str(resolve_path(args.zarr_path, base=script_dir))
    args.model_config = str(resolve_path(args.model_config, base=script_dir))
    args.metrics_real_root = str(resolve_path(args.metrics_real_root, base=script_dir))
    run_root = resolve_output_path(args.run_root, base=REPO_ROOT)
    if args.resume_training_from and (args.checkpoint or args.modelfolder):
        raise ValueError("--resume-training-from cannot be combined with inference checkpoint options")
    training_resume_path = (
        resolve_checkpoint_reference(args.resume_training_from, cache_dir=run_root / "checkpoint_cache", wandb_module=wandb)
        if args.resume_training_from else None
    )
    resume_payload = require_training_checkpoint(load_checkpoint(training_resume_path), "opendiff") if training_resume_path else None
    inference_checkpoint_path = (
        resolve_checkpoint_reference(args.checkpoint, cache_dir=run_root / "checkpoint_cache", wandb_module=wandb)
        if args.checkpoint else None
    )
    inference_payload = load_checkpoint(inference_checkpoint_path) if inference_checkpoint_path else None

    print(args)
    start_time = time.time()
    config = load_diffusion_config(args.config, base=script_dir)
    checkpoint_payload = resume_payload or (inference_payload if is_training_checkpoint(inference_payload, "opendiff") else None)
    if checkpoint_payload is not None:
        config = checkpoint_payload["config"]
    if resume_payload is not None:
        args.batch_size = int(resume_payload.get("args", {}).get("batch_size", args.batch_size))
    config["train"]["batch_size"] = int(args.batch_size)
    if args.epochs is not None:
        config["train"]["epochs"] = int(args.epochs)
    print(json.dumps(config, indent=4))
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    train_cities, val_cities, test_cities = split_cities_from_config(args.model_config, args.split_id)
    test_city = test_cities[0]
    default_run_name = f"opendiff_netmob_multiservice_split{args.split_id}_seed{args.seed}"
    if resume_payload is not None:
        default_run_name += f"_resume_e{int(resume_payload['epoch']):04d}"
    run_name = safe_run_name(args.run_name or default_run_name)
    run_dir = run_root / run_name
    checkpoint_dir = run_dir / "checkpoints"
    if args.generated_data_dir:
        generated_data_dir = resolve_output_path(args.generated_data_dir, base=REPO_ROOT)
    else:
        generated_data_dir = run_dir / "generated_data"

    print("run_dir:", run_dir)
    print("checkpoint_dir:", checkpoint_dir)
    print("generated_data_dir:", generated_data_dir)
    print(f"services={SERVICES}")
    print(f"train_cities={train_cities}")
    print(f"val_cities={val_cities}")
    print(f"test_cities={test_cities}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    generated_data_dir.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "opendiff_config": config,
                "services": list(SERVICES),
                "target_channels": len(SERVICES),
                "split_id": args.split_id,
                "zarr_path": args.zarr_path,
                "model_config": args.model_config,
                "metrics_real_root": args.metrics_real_root,
                "run_dir": str(run_dir),
                "generated_data_dir": str(generated_data_dir),
                "train_cities": train_cities,
                "val_cities": val_cities,
                "test_cities": test_cities,
                "pin_memory": bool(args.pin_memory),
                "num_workers": int(args.num_workers),
                "validation_enabled": not bool(args.disable_validation),
            },
            handle,
            indent=4,
        )

    max_rows = None if args.max_rows_per_city <= 0 else int(args.max_rows_per_city)
    train_loader, valid_loader, test_loader = get_dataloader(
        zarr_path=args.zarr_path,
        split_id=args.split_id,
        config_path=args.model_config,
        batch_size=config["train"]["batch_size"],
        num_workers=args.num_workers,
        seed=args.seed,
        max_rows_per_city=max_rows,
        pin_memory=args.pin_memory,
    )
    dataset_rows = {
        "train": len(train_loader.dataset),
        "valid": len(valid_loader.dataset),
        "test": len(test_loader.dataset),
    }
    print(
        f"dataset rows: train={dataset_rows['train']} "
        f"valid={dataset_rows['valid']} test={dataset_rows['test']}"
    )
    wandb_run = init_wandb_run(
        args,
        config=config,
        train_cities=train_cities,
        val_cities=val_cities,
        test_cities=test_cities,
        dataset_rows=dataset_rows,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        generated_data_dir=generated_data_dir,
    )
    use_wandb = wandb_run is not None
    if use_wandb and resume_payload is not None:
        wandb.config.update(
            {
                "resumed_from_run_id": resume_payload.get("source_run", {}).get("run_id"),
                "resumed_from_epoch": int(resume_payload["epoch"]),
            },
            allow_val_change=True,
        )
    if use_wandb:
        split_rows = split_summary_rows(train_loader, valid_loader, test_loader, train_cities, val_cities, test_cities)
        log_split_summary_to_wandb(wandb, split_rows)

    data_process_time = time.time()
    device = torch.device(args.device if torch.cuda.is_available() or not str(args.device).startswith("cuda") else "cpu")
    target_channels = len(train_loader.dataset.services)
    model = OpenDiff(config, device, target_channels=target_channels).to(device)

    if inference_checkpoint_path is not None:
        inference_payload = load_checkpoint(inference_checkpoint_path, map_location=device)
        if is_training_checkpoint(inference_payload, "opendiff"):
            model.load_state_dict(inference_payload["models"]["raw"])
        else:
            model.load_state_dict(inference_payload)
        train_result = {"last_epoch": 0, "global_step": 0, "latest_checkpoint": str(inference_checkpoint_path)}
    elif args.modelfolder == "":
        def checkpoint_callback(path, epoch, final):
            if use_wandb:
                publish_checkpoint_artifact(wandb, path, trainer="opendiff", epoch=epoch, final=final)

        train_result = train(
            model,
            config["train"],
            train_loader,
            valid_loader=None if args.disable_validation else valid_loader,
            valid_epoch_interval=args.valid_epoch_interval,
            foldername=str(checkpoint_dir),
            validation_metric=args.validation_metric,
            val_rmse_nsample=args.val_rmse_nsample,
            val_n_batches=None if args.val_n_batches <= 0 else args.val_n_batches,
            wandb_module=wandb,
            wandb_enabled=use_wandb,
            log_freq=args.wandb_log_freq,
            checkpoint_every=args.checkpoint_every,
            resume_checkpoint=resume_payload,
            checkpoint_args=vars(args),
            checkpoint_config=config,
            source_run={
                "run_id": getattr(wandb_run, "id", None) if wandb_run else None,
                "run_name": getattr(wandb_run, "name", run_name) if wandb_run else run_name,
                "parent_run_id": (resume_payload or {}).get("source_run", {}).get("run_id"),
            },
            checkpoint_callback=checkpoint_callback,
        )
    else:
        model.load_state_dict(torch.load("./save/" + args.modelfolder + "/model.pth", map_location=device))
        train_result = {"last_epoch": 0, "global_step": 0}

    if use_wandb and not train_result.get("latest_checkpoint"):
        log_checkpoint_artifact_to_wandb(
            wandb,
            checkpoint_dir / "model.pth",
            args=args,
            epoch=int(train_result.get("last_epoch", config["train"]["epochs"])),
        )

    train_time = time.time()
    generated_files = generate_netmob_parquet(
        model,
        test_loader,
        n_date_shifts=args.n_date_shifts,
        seed=int(args.seed),
        output_dir=generated_data_dir,
    )
    infer_time = time.time()
    print(f"Generated files: {[str(path) for path in generated_files]}")
    compute_metrics_if_requested(args, run_dir=run_dir, generated_data_dir=generated_data_dir, test_city=test_city, wandb_module=wandb if use_wandb else None)
    end_time = time.time()
    print(f"data_process_seconds={data_process_time - start_time:.2f}")
    print(f"train_seconds={train_time - data_process_time:.2f}")
    print(f"generate_seconds={infer_time - train_time:.2f}")
    print(f"overall_seconds={end_time - start_time:.2f}")
    if use_wandb:
        wandb.log(
            {
                "time/data_process_sec": data_process_time - start_time,
                "time/train_total_sec": train_time - data_process_time,
                "time/generate_sec": infer_time - train_time,
                "time/overall_sec": end_time - start_time,
            }
        )
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
