#!/usr/bin/env python
"""Pre-train the frozen TS2Vec encoders used by the Context-FID (C-FID) metrics.

The encoder is trained once on real daily series (96 steps, univariate, all services pooled)
and then shared by every run, so scores stay comparable across models and splits.
One encoder is trained per metric variant (see Appendix E, Table 5). Paper setting:

    python scripts/metrics/train_ts2vec_encoder.py --name cell_d16 --output_dims 16 \
        --n_epochs 20 --save_every_epochs 1      # C-FID_cell uses epochs/epoch_14
    python scripts/metrics/train_ts2vec_encoder.py --name pooled_d320 --output_dims 320 \
        --n_epochs 20 --save_every_epochs 1      # C-FID_city uses epochs/epoch_20

The selected epoch directories are referenced by metrics_config.ts2vec_cell_encoder_dir and
metrics_config.ts2vec_pooled_encoder_dir in configs/model_config.json.

Convergence is tracked with the training contrastive loss and a validation contrastive loss on
held-out cities (run_config.val_cities), written to losses.csv and optionally to W&B.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

try:
    import wandb
except ImportError:  # pragma: no cover - depends on the runtime environment.
    wandb = None

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG
from metrics import T_COLS
from ts2vec import TS2Vec
from ts2vec.models.losses import hierarchical_contrastive_loss
from ts2vec.utils import take_per_row


def parse_args() -> argparse.Namespace:
    metrics_cfg = dict(CONFIG.get("metrics_config", {}))
    run_cfg = dict(CONFIG.get("run_config", {}))
    parser = argparse.ArgumentParser(description="Pre-train a TS2Vec encoder on real parquet series for Fréchet metrics.")
    parser.add_argument("--name", required=True, help="Encoder name; weights go to <out_root>/<name>/.")
    parser.add_argument("--output_dims", type=int, required=True, help="Embedding size (e.g. 16 per-cell, 320 pooled).")
    parser.add_argument("--out_root", default="checkpoints/ts2vec", help="Root directory for saved encoders.")
    parser.add_argument(
        "--real_root",
        default=str(metrics_cfg.get("real_root", "data/real_data_by_service_20cities")),
        help="Directory containing <city>_<service>.parquet real files.",
    )
    parser.add_argument(
        "--cities",
        default=",".join(run_cfg.get("split_cities", [])),
        help="Comma-separated training cities. Defaults to run_config.split_cities (the leave-one-out cities).",
    )
    parser.add_argument("--services", default=None, help="Comma-separated services. Defaults to every service found per city.")
    parser.add_argument(
        "--series_per_city_service",
        type=int,
        default=100000,
        help="Daily series sampled per (city, service) parquet, so cities and services are balanced.",
    )
    parser.add_argument(
        "--val_cities",
        default=",".join(run_cfg.get("val_cities", [])),
        help="Comma-separated held-out cities for the validation loss. Defaults to run_config.val_cities; empty disables it.",
    )
    parser.add_argument("--val_series_per_city_service", type=int, default=500)
    parser.add_argument("--val_every", type=int, default=250, help="Compute the validation loss every N iterations.")
    parser.add_argument("--n_iters", type=int, default=16000, help="Training iterations (batches). Ignored with --n_epochs.")
    parser.add_argument("--n_epochs", type=int, default=None, help="Train for this many full epochs instead of --n_iters.")
    parser.add_argument(
        "--save_every_epochs",
        type=int,
        default=0,
        help="Also save a loadable encoder to <name>/epochs/epoch_XX/ every N epochs (0 disables).",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden_dims", type=int, default=64)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--device", default=None, help="Torch device. Defaults to cuda when available.")
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing encoder with the same name.")
    parser.add_argument("--wandb_project", default=None, help="Optional W&B project to log the loss curves to.")
    parser.add_argument("--wandb_entity", default=None)
    return parser.parse_args()


def _split_list(value: str | None) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _city_services(real_root: Path, city: str, services: Sequence[str] | None) -> list[str]:
    if services:
        return list(services)
    return sorted(path.stem[len(city) + 1 :] for path in real_root.glob(f"{city}_*.parquet"))


def load_training_series(
    real_root: str | Path,
    cities: Sequence[str],
    *,
    services: Sequence[str] | None,
    series_per_city_service: int,
    seed: int,
    split: str = "train",
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    real_root = Path(real_root)
    rng = np.random.default_rng(int(seed))
    blocks: list[np.ndarray] = []
    sources: list[dict[str, Any]] = []
    for city in cities:
        city_services = _city_services(real_root, city, services)
        if not city_services:
            raise FileNotFoundError(f"No real parquet files for city={city!r} in {real_root}")
        for service in city_services:
            path = real_root / f"{city}_{service}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"Real parquet not found: {path}")
            values = pd.read_parquet(path, columns=T_COLS).to_numpy(np.float32)
            values = values[np.all(np.isfinite(values), axis=1)]
            n = min(int(series_per_city_service), values.shape[0])
            idx = np.sort(rng.choice(values.shape[0], size=n, replace=False))
            blocks.append(values[idx])
            sources.append({"city": city, "service": service, "n_available": int(values.shape[0]), "n_sampled": int(n)})
            print(f"[TS2Vec] {split} {city} {service}: sampled {n}/{values.shape[0]} series", flush=True)
    if not blocks:
        raise ValueError("No training series loaded")
    return np.concatenate(blocks, axis=0)[:, :, None], sources


def contrastive_eval_loss(model: TS2Vec, data: np.ndarray, *, seed: int, temporal_unit: int = 0) -> float:
    """TS2Vec contrastive loss of the averaged encoder (the one used for embeddings) in eval mode.

    Crops come from a private RNG reset to ``seed`` on every call, so successive evaluations are
    directly comparable and the training RNG streams are left untouched.
    """
    rng = np.random.RandomState(int(seed))
    net = model.net
    was_training = net.training
    net.eval()
    batch_size = int(model.batch_size)
    losses = []
    with torch.no_grad():
        for start in range(0, data.shape[0] - batch_size + 1, batch_size):
            x = torch.from_numpy(data[start : start + batch_size]).to(torch.float).to(model.device)
            ts_l = x.size(1)
            crop_l = rng.randint(low=2 ** (temporal_unit + 1), high=ts_l + 1)
            crop_left = rng.randint(ts_l - crop_l + 1)
            crop_right = crop_left + crop_l
            crop_eleft = rng.randint(crop_left + 1)
            crop_eright = rng.randint(low=crop_right, high=ts_l + 1)
            crop_offset = rng.randint(low=-crop_eleft, high=ts_l - crop_eright + 1, size=x.size(0))
            out1 = net(take_per_row(x, crop_offset + crop_eleft, crop_right - crop_eleft))[:, -crop_l:]
            out2 = net(take_per_row(x, crop_offset + crop_left, crop_eright - crop_left))[:, :crop_l]
            losses.append(hierarchical_contrastive_loss(out1, out2, temporal_unit=temporal_unit).item())
    net.train(was_training)
    if not losses:
        raise ValueError(f"Validation set has {data.shape[0]} series, fewer than batch_size={batch_size}")
    return float(np.mean(losses))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_encoder(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_root) / args.name
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"Encoder directory is not empty: {out_dir} (use --overwrite to replace it)")
        # Drop checkpoints from a previous run so epochs/ only holds this run's encoders.
        shutil.rmtree(out_dir / "epochs", ignore_errors=True)
    cities = _split_list(args.cities)
    if not cities:
        raise ValueError("--cities is empty and run_config.split_cities is not set")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(int(args.seed))
    train_data, sources = load_training_series(
        args.real_root,
        cities,
        services=_split_list(args.services) or None,
        series_per_city_service=args.series_per_city_service,
        seed=int(args.seed),
    )
    print(f"[TS2Vec] training data shape={train_data.shape} device={device}", flush=True)
    val_cities = _split_list(args.val_cities)
    overlap = sorted(set(val_cities) & set(cities))
    if overlap:
        raise ValueError(f"Validation cities overlap training cities: {overlap}")
    val_data = None
    val_sources: list[dict[str, Any]] = []
    if val_cities:
        val_data, val_sources = load_training_series(
            args.real_root,
            val_cities,
            services=_split_list(args.services) or None,
            series_per_city_service=args.val_series_per_city_service,
            seed=int(args.seed) + 1,
            split="val",
        )
        print(f"[TS2Vec] validation data shape={val_data.shape}", flush=True)

    wandb_run = None
    if args.wandb_project:
        if wandb is None:
            raise RuntimeError("wandb is not installed; drop --wandb_project or install it.")
        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=f"ts2vec_{args.name}",
            job_type="ts2vec_pretrain",
            config={key: value for key, value in vars(args).items() if key not in {"wandb_project", "wandb_entity"}},
        )

    iter_losses: list[float] = []
    curve: list[dict[str, Any]] = []
    epoch_rows: list[dict[str, Any]] = []
    log_every = int(args.log_every)
    val_every = int(args.val_every)
    n_epochs = int(args.n_epochs) if args.n_epochs else None
    save_every_epochs = int(args.save_every_epochs or 0)
    total_iters = n_epochs * (train_data.shape[0] // int(args.batch_size)) if n_epochs else int(args.n_iters)
    out_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.perf_counter()

    def write_curves() -> None:
        pd.DataFrame.from_records(curve, columns=["iter", "epoch", "train_loss", "val_loss"]).to_csv(
            out_dir / "losses.csv", index=False
        )
        if epoch_rows:
            pd.DataFrame.from_records(epoch_rows).to_csv(out_dir / "epochs.csv", index=False)

    def build_meta(model: TS2Vec) -> dict[str, Any]:
        val_losses = [point["val_loss"] for point in curve if "val_loss" in point]
        return {
            "name": args.name,
            "input_dims": 1,
            "series_length": len(T_COLS),
            "output_dims": int(args.output_dims),
            "hidden_dims": int(args.hidden_dims),
            "depth": int(args.depth),
            "lr": float(args.lr),
            "batch_size": int(args.batch_size),
            "n_iters": int(model.n_iters),
            "seed": int(args.seed),
            "real_root": str(args.real_root),
            "cities": cities,
            "series_per_city_service": int(args.series_per_city_service),
            "n_train_series": int(train_data.shape[0]),
            "epochs": float(model.n_iters * int(args.batch_size) / train_data.shape[0]),
            "sources": sources,
            "val_cities": val_cities,
            "val_sources": val_sources,
            "n_val_series": int(val_data.shape[0]) if val_data is not None else 0,
            "final_train_loss": float(np.mean(iter_losses[-log_every:])) if iter_losses else None,
            "final_val_loss": val_losses[-1] if val_losses else None,
            "train_sec": float(time.perf_counter() - started_at),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    def save_encoder(target_dir: Path, model: TS2Vec, extra: dict[str, Any] | None = None) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(target_dir / "encoder.pt"))
        (target_dir / "config.json").write_text(json.dumps({**build_meta(model), **(extra or {})}, indent=2))

    def record(n_iter: int, model: TS2Vec) -> None:
        point: dict[str, Any] = {"iter": n_iter, "epoch": n_iter * int(args.batch_size) / train_data.shape[0]}
        if n_iter > 0 and n_iter % log_every == 0:
            point["train_loss"] = float(np.mean(iter_losses[-log_every:]))
        if val_data is not None and n_iter % val_every == 0:
            point["val_loss"] = contrastive_eval_loss(model, val_data, seed=int(args.seed) + 2)
        if len(point) == 2:
            return
        curve.append(point)
        losses_msg = " ".join(f"{key}={point[key]:.4f}" for key in ("train_loss", "val_loss") if key in point)
        elapsed = time.perf_counter() - started_at
        print(f"[TS2Vec] iter {n_iter}/{total_iters} epoch={point['epoch']:.2f} {losses_msg} elapsed={elapsed:.0f}s", flush=True)
        if wandb_run is not None:
            payload = {"epoch": point["epoch"]}
            if "train_loss" in point:
                payload["train/contrastive_loss"] = point["train_loss"]
            if "val_loss" in point:
                payload["val/contrastive_loss"] = point["val_loss"]
            wandb_run.log(payload, step=n_iter)

    def after_iter(model: TS2Vec, loss: float) -> None:
        iter_losses.append(float(loss))
        record(model.n_iters, model)

    def after_epoch(model: TS2Vec, epoch_loss: float) -> None:
        val_loss = None
        if val_data is not None:
            last = curve[-1] if curve else {}
            if last.get("iter") == model.n_iters and "val_loss" in last:
                val_loss = last["val_loss"]
            else:
                val_loss = contrastive_eval_loss(model, val_data, seed=int(args.seed) + 2)
        row = {"epoch": int(model.n_epochs), "iter": int(model.n_iters), "train_loss": float(epoch_loss), "val_loss": val_loss}
        epoch_rows.append(row)
        print(f"[TS2Vec] epoch {row['epoch']} done: train_loss={row['train_loss']:.4f} val_loss={val_loss}", flush=True)
        if wandb_run is not None:
            payload = {"epoch_end/train_loss": row["train_loss"]}
            if val_loss is not None:
                payload["epoch_end/val_loss"] = val_loss
            wandb_run.log(payload, step=model.n_iters)
        if save_every_epochs and model.n_epochs % save_every_epochs == 0:
            epoch_dir = out_dir / "epochs" / f"epoch_{model.n_epochs:02d}"
            save_encoder(epoch_dir, model, {"checkpoint_epoch": row["epoch"], "checkpoint_val_loss": val_loss})
            print(f"[TS2Vec] saved epoch checkpoint {epoch_dir}", flush=True)
        write_curves()

    model = TS2Vec(
        input_dims=1,
        output_dims=int(args.output_dims),
        hidden_dims=int(args.hidden_dims),
        depth=int(args.depth),
        device=device,
        lr=float(args.lr),
        batch_size=int(args.batch_size),
        after_iter_callback=after_iter,
        after_epoch_callback=after_epoch,
    )
    try:
        record(0, model)
        if n_epochs:
            model.fit(train_data, n_epochs=n_epochs)
        else:
            model.fit(train_data, n_iters=int(args.n_iters))

        save_encoder(out_dir, model)
        write_curves()
        meta = json.loads((out_dir / "config.json").read_text())
        if wandb_run is not None:
            wandb_run.summary.update({"final_train_loss": meta["final_train_loss"], "final_val_loss": meta["final_val_loss"]})
    finally:
        if wandb_run is not None:
            wandb_run.finish()
    print(
        f"[TS2Vec] saved encoder to {out_dir} (train {meta['train_sec']:.0f}s, "
        f"final train loss {meta['final_train_loss']}, final val loss {meta['final_val_loss']})",
        flush=True,
    )
    return out_dir


def main() -> int:
    train_encoder(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
