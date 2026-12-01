import argparse
import os
import random
import time
import warnings
from datetime import datetime, timedelta
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    wandb = None
    HAS_WANDB = False

from config import CONFIG, DATASET_CONFIG
from dataloader import build_leave_one_city_split_datasets, format_split_summary_table, summarize_datasets_by_city
from dataset_zarr import DatasetReaderZarr
from metrics import (
    build_stratified_cell_plan,
    compute_validation_distributional_summary,
    evaluate_test_from_parquets,
    evaluate_validation_batches,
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
from utils import aggregate_parquets_by_service, build_blend_mask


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


def log_generator_artifact(
    path: Path,
    *,
    run_name: str,
    epoch: int,
    val_generator_l1: float | None,
    early_stopping_monitor: str,
    early_stopping_value: float | None,
) -> None:
    if not HAS_WANDB or wandb.run is None:
        return
    metadata = {
        "run_name": str(run_name),
        "model": "AppShot",
        "epoch": int(epoch),
        "early_stopping_monitor": str(early_stopping_monitor),
        "checkpoint_path": str(path),
    }
    if val_generator_l1 is not None:
        metadata["val_generator_l1"] = float(val_generator_l1)
    if early_stopping_value is not None:
        metadata["early_stopping_value"] = float(early_stopping_value)
    artifact = wandb.Artifact(
        name=f"{safe_path_name(run_name)}-appshot-generator",
        type="model",
        metadata=metadata,
    )
    artifact.add_file(str(path), name=path.name)
    wandb.log_artifact(artifact, aliases=["best", f"epoch-{int(epoch)}"])
    wandb.run.summary["best_generator_path"] = str(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def collate_batch(batch):
    metadatas = [b["metadata"] for b in batch]
    patches = [b["x"] for b in batch]
    contexts = [b.get("context", b.get("insee")) for b in batch]
    if any(value is None for value in contexts):
        raise ValueError("Every AppShot sample must contain a context tensor")
    meta = {
        "city": [m["city"] for m in metadatas],
        "date": [m["date"] for m in metadatas],
        "coords": torch.tensor([m["coords"] for m in metadatas], dtype=torch.long),
        "services": metadatas[0].get("services", []),
    }
    return {
        "metadata": meta,
        "x": torch.stack(patches),  # [B, L, S, H, W]
        "context": torch.stack(contexts),
    }


def parse_city_list(value: str):
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    raise argparse.ArgumentTypeError(f"Invalid city list: {value}")


def center_crop_cond(cond: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """
    Center-crop conditioning map to match traffic spatial size if larger.
    cond: [B, C, Hc, Wc]
    returns: [B, C, target_h, target_w]
    """
    _, _, h, w = cond.shape
    if h == target_h and w == target_w:
        return cond
    top = max((h - target_h) // 2, 0)
    left = max((w - target_w) // 2, 0)
    return cond[:, :, top : top + target_h, left : left + target_w]

def build_weekend_side(dates):
    return {
        "date": [
            1 if datetime.strptime(d, "%Y%m%d").weekday() >= 5 else 0
            for d in dates
        ]
    }

def maybe_build_weekend_side(dates, args):
    return None if bool(getattr(args, "disable_side_conditioning", False)) else build_weekend_side(dates)

def shift_dates(dates, days: int):
    if days == 0:
        return list(dates)
    return [
        (datetime.strptime(d, "%Y%m%d") + timedelta(days=days)).strftime("%Y%m%d")
        for d in dates
    ]


def build_date_shifts(n_date_shifts: int):
    n_date_shifts = int(n_date_shifts)
    if n_date_shifts <= 0:
        raise ValueError(f"n_date_shifts must be >= 1, got {n_date_shifts}")
    return tuple(i * 364 for i in range(n_date_shifts))



def dataset_to_df(dataset, max_samples=None):
    """Flatten DatasetReader samples into a per-pixel dataframe with t00 column."""
    rows = []
    for idx, sample in enumerate(dataset):
        if max_samples is not None and idx >= max_samples:
            break
        meta = sample["metadata"]
        X_np = sample["x"].numpy()  # (L, S, H, W)
        L, S, H, W = X_np.shape
        services = meta.get("services", [])
        for s in range(S):
            flat = X_np[:, s, :, :].transpose(1, 2, 0).reshape(H * W, L)
            for i in range(flat.shape[0]):
                row_idx = i // W
                col_idx = i % W
                row = {
                    "city": meta["city"],
                    "date": meta["date"],
                    "row": meta["coords"][0] + row_idx,
                    "col": meta["coords"][1] + col_idx,
                    "service": services[s] if services else s,
                }
                for t in range(L):
                    row[f"t{t:02d}"] = float(flat[i, t])
                rows.append(row)
    return pd.DataFrame(rows)


def ensure_real_data_parquet(cities, args):
    """Ensure per-city real parquet files exist for downstream metrics."""
    if not cities:
        return
    os.makedirs("data/real_data", exist_ok=True)
    dataset_tag = Path(args.data_root).name
    for city in cities:
        real_path = os.path.join("data", "real_data", f"real_{city}_{dataset_tag}.parquet")
        if os.path.exists(real_path):
            print(f"Real data parquet already present: {real_path}")
            continue
        print(f"Creating real data parquet for {city} at {real_path}...")
        city_dataset = DatasetReaderZarr(
            city_anchor_map={city: None},
            data_root=args.data_root,
            log_transform=args.log_transform,
            scaling=args.scaling,
        )
        df_city = dataset_to_df(city_dataset)
        df_city.to_parquet(real_path, index=False)
        print(f"Saved real data to {real_path} shape={df_city.shape}")


def setup_wandb(args, metadata):
    if not HAS_WANDB or not args.enable_wandb:
        return None
    try:
        init_kwargs = {
            "project": args.wandb_project,
            "config": vars(args),
            "name": args.wandb_run_name,
            "tags": [f"{k}={v}"[:64] for k, v in metadata.items()],
        }
        resume_run_id = None
        resume_run_dir = infer_run_dir_from_checkpoint(args.resume_generation_from) if args.resume_generation_from else None
        if resume_run_dir is not None:
            resume_run_id = safe_path_name(resume_run_dir.name)
        if resume_run_id:
            init_kwargs.update({"id": resume_run_id, "resume": "allow"})
        run = wandb.init(**init_kwargs)
        print(f"W&B run: {run.name}")
        return run
    except Exception as exc:
        warnings.warn(f"Could not initialize wandb: {exc}")
        return None


@torch.no_grad()
def generate_synthetic_parquet(model, loader, device, args, output_dir: Path):
    """
    Generate full sequences on a loader and save Parquet files (one per city+service),
    compatible with downstream metrics (Wasserstein/autocorr/TSTR).

    See Paper Methodology: AppShot is adapted from snapshot generation by folding
    the temporal dimension into the generated channel dimension.
    """
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as exc:
        raise RuntimeError(
            "pyarrow is required to stream generated Parquet files. Install pyarrow and retry."
        ) from exc

    # Peek service list from the dataset
    sample_meta = loader.dataset[0]["metadata"]
    service_names = sample_meta.get("services", [])
    if not service_names:
        raise ValueError("Could not infer service names from dataset metadata (expected meta['services']).")

    writers: dict[tuple[str, str], dict] = {}

    def _writer_for(city: str, service: str, schema):
        key = (city, service)
        entry = writers.get(key)
        if entry is None:
            filename = output_dir / f"{city}_{service}_seed{args.seed}_unmerged.parquet"
            entry = {"filename": str(filename), "writer": None, "schema": schema}
            writers[key] = entry
        if entry["writer"] is None:
            entry["writer"] = pq.ParquetWriter(entry["filename"], schema)
        return entry["writer"]

    shifts = build_date_shifts(getattr(args, "n_date_shifts", 8))
    # Use the same patch blending protocol as UrbanDiff; see Appendix B.
    base_mask = build_blend_mask(args.patch_size, args.stride)
    for batch in tqdm(loader, desc="Generate", ncols=100):
        meta = batch["metadata"]
        patches = batch["x"].to(device)
        insees = batch["context"].to(device)
        seq_len = patches.size(1)
        if args.time_steps > seq_len:
            raise ValueError(f"time_steps {args.time_steps} out of range for sequence length {seq_len}")
        real0 = patches[:, 0]  # only used for spatial sizing
        insees = center_crop_cond(insees, real0.shape[-2] + 2, real0.shape[-1] + 2)
        b = patches.size(0)
        coords_tensor = meta["coords"]  # [B,2] tensor
        cities_list = meta["city"]
        dates_list = meta["date"]

        for shift in shifts:
            shifted_dates = shift_dates(dates_list, shift)
            noise = torch.randn(b, args.noise_dim, device=device)
            side = maybe_build_weekend_side(shifted_dates, args)
            fake_t = model.generator(insees, noise, side)
            fake_np = fake_t.detach().cpu().numpy()

            B, S, T, H, W = fake_np.shape
            if H != int(args.patch_size) or W != int(args.patch_size):
                raise ValueError(
                    f"Generated patch shape ({H},{W}) does not match patch_size={args.patch_size}."
                )
            mask_np = np.broadcast_to(base_mask, (B, H, W)).reshape(B * H * W)
            if len(service_names) != S:
                raise ValueError(f"Expected {len(service_names)} services, got generated S={S}")
            if T != args.time_steps:
                raise ValueError(f"Expected T={args.time_steps}, got generated T={T}")

            for s_idx, service in enumerate(service_names):
                # [B, T, H, W] -> [B, H, W, T] -> [B*H*W, T]
                this_service = fake_np[:, s_idx, :, :, :].transpose(0, 2, 3, 1).reshape(B * H * W, T)
                rows = []
                for i in range(this_service.shape[0]):
                    parent_idx = i // (H * W)
                    city = str(cities_list[parent_idx])
                    date = shifted_dates[parent_idx]
                    base_row = int(coords_tensor[parent_idx, 0])
                    base_col = int(coords_tensor[parent_idx, 1])
                    local_idx = i % (H * W)
                    row_idx = local_idx // W
                    col_idx = local_idx % W
                    row = {
                        "city": city,
                        "date": date,
                        "service": service,
                        "row": base_row + row_idx,
                        "col": base_col + col_idx,
                        "mask": float(mask_np[i]),
                    }
                    for t in range(T):
                        row[f"t{t:02d}"] = float(this_service[i, t])
                    rows.append(row)

                df_batch = pd.DataFrame(rows)
                table = pa.Table.from_pandas(df_batch, preserve_index=False)

                for city, sub in df_batch.groupby("city", sort=False):
                    table_city = pa.Table.from_pandas(sub, schema=table.schema, preserve_index=False)
                    w = _writer_for(str(city), str(service), table.schema)
                    w.write_table(table_city)

    for entry in writers.values():
        if entry["writer"] is not None:
            entry["writer"].close()

    out_files = sorted({entry["filename"] for entry in writers.values()})
    agg_paths = []
    for city in sorted({city for city, _service in writers.keys()}):
        agg_paths.extend(aggregate_parquets_by_service(str(output_dir), city, int(args.seed)))
    if agg_paths:
        print(f"Aggregated parquet files: {len(agg_paths)}")
        out_files = agg_paths
    print(f"Generated parquet files: {len(out_files)}")
    return out_files


def load_appshot_config() -> dict:
    """Load AppShot GAN config from model_config.json."""
    return dict(CONFIG.get("appshot_config", {}))


def _check_stride(dataset, *, expected: int, name: str):
    try:
        meta = dataset[0]["metadata"]
    except Exception as exc:
        print(f"[WARN] Unable to read first sample to validate stride for {name}: {exc}")
        return
    if not isinstance(meta, dict):
        return
    stride = meta.get("stride")
    if stride is None:
        print(f"[WARN] {name} metadata has no stride. Expected stride={expected}.")
        return
    if int(stride) != int(expected):
        print(f"[WARN] {name} stride mismatch: dataset stride={stride}, expected={expected}.")


def build_dataloaders(args):
    train_cities = args.train_cities
    val_cities = args.val_cities
    test_cities = args.test_cities

    if args.stride <= 0:
        raise ValueError(f"--stride must be > 0, got {args.stride}")

    if getattr(args, "use_city_split", False):
        train_dataset, val_dataset, test_dataset, split_info = build_leave_one_city_split_datasets(
            split_cities=args.split_cities,
            split_id=args.split_id,
            seed=args.seed,
            data_root=args.data_root,
            test_data_root=args.test_data_root or args.data_root,
            train_val_ratio=args.train_val_ratio,
            train_val_cap_per_city=args.train_val_cap_per_city,
            val_cities=args.val_cities,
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
        test_cities = [split_info["test_city"]]
        train_cities = [c for c in args.split_cities if c != split_info["test_city"]]
        val_cities = args.val_cities or train_cities
        args.train_cities = train_cities
        args.val_cities = val_cities
        args.test_cities = test_cities
    else:
        reader_kwargs = dict(
            data_root=args.data_root,
            log_transform=args.log_transform,
            scaling=args.scaling,
            conditioning_source=args.conditioning_source,
        )
        test_reader_kwargs = dict(reader_kwargs)
        test_reader_kwargs["data_root"] = args.test_data_root or args.data_root
        train_dataset = DatasetReaderZarr(city_anchor_map={c: None for c in train_cities}, **reader_kwargs)
        val_dataset = DatasetReaderZarr(city_anchor_map={c: None for c in val_cities}, **reader_kwargs)
        test_dataset = DatasetReaderZarr(city_anchor_map={c: None for c in test_cities}, **test_reader_kwargs)

    _check_stride(train_dataset, expected=args.stride, name="train")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.n_workers,
        pin_memory=args.pin_memory,
        drop_last=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.n_workers,
        pin_memory=args.pin_memory,
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.n_workers,
        pin_memory=args.pin_memory,
        collate_fn=collate_batch,
    )
    return train_loader, val_loader, test_loader, train_cities, val_cities, test_cities


def train_one_epoch(model, train_loader, optim_g, optim_d, bce, device, args, *, l1_only: bool = False):
    model.train()
    total_g, total_d, total_l1 = 0.0, 0.0, 0.0
    n_samples = 0
    n_d_samples = 0
    for step, batch in enumerate(tqdm(train_loader, desc="Train", ncols=100)):
        patches = batch["x"].to(device)  # [B, L, S, H, W]
        insees = batch["context"].to(device)
        side = maybe_build_weekend_side(batch["metadata"]["date"], args)
        b = patches.size(0)
        seq_len = patches.size(1)
        if args.time_steps > seq_len:
            raise ValueError(f"time_steps {args.time_steps} out of range for sequence length {seq_len}")
        # Train on full sequence: compare all timesteps, discriminator applied per-frame (faithful to original)
        real_seq = patches[:, : args.time_steps].permute(0, 2, 1, 3, 4).contiguous()  # [B, S, T, H, W]
        real0 = real_seq[:, :, 0]
        insees = center_crop_cond(insees, real0.shape[-2] + 2, real0.shape[-1] + 2)
        ones = torch.ones((b, 1), device=device)
        real_target = torch.full((b, 1), 1.0 - args.label_smoothing, device=device)
        fake_target = torch.zeros((b, 1), device=device)

        if l1_only:
            optim_g.zero_grad()
            noise = torch.randn(b, args.noise_dim, device=device)
            fake = model.generator(insees, noise, side)
            l1 = F.l1_loss(fake, real_seq)
            g_loss = args.lambda_l1 * l1
            g_loss.backward()
            optim_g.step()
            total_g += g_loss.detach().item() * b
            total_l1 += l1.detach().item() * b
            n_samples += b
            if (step + 1) % args.log_freq == 0:
                print(
                    f"  step {step+1}/{len(train_loader)} | L1-only | G {g_loss.item():.4f} | L1 {l1.item():.4f}",
                    flush=True,
                )
            continue

        # --- Discriminators ---
        d_loss = torch.tensor(0.0, device=device)
        if args.d_update_freq <= 0:
            raise ValueError(f"d_update_freq must be >= 1, got {args.d_update_freq}")
        if (step % args.d_update_freq) == 0:
            optim_d.zero_grad()
            noise = torch.randn(b, args.noise_dim, device=device)
            fake = model.generator(insees, noise, side).detach()
            # Per-frame discriminator (no architecture changes)
            for t in range(args.time_steps):
                real_t = real_seq[:, :, t]
                fake_t = fake[:, :, t]
                real_pad_t = F.pad(real_t, (1, 1, 1, 1))
                fake_pad_t = F.pad(fake_t, (1, 1, 1, 1))

                d1_real = model.patch_disc(torch.cat([real_pad_t, insees], dim=1))
                d1_fake = model.patch_disc(torch.cat([fake_pad_t, insees], dim=1))

                real_total = real_pad_t.sum(dim=1, keepdim=True)
                fake_total = fake_pad_t.sum(dim=1, keepdim=True)
                d2_real = model.total_disc(torch.cat([real_total, insees], dim=1))
                d2_fake = model.total_disc(torch.cat([fake_total, insees], dim=1))

                d_loss = d_loss + (
                    bce(d1_real, real_target)
                    + bce(d1_fake, fake_target)
                    + bce(d2_real, real_target)
                    + bce(d2_fake, fake_target)
                )
            d_loss = d_loss / float(args.time_steps)

            d_loss.backward()
            optim_d.step()
            total_d += d_loss.detach().item() * b
            n_d_samples += b

        # --- Generator ---
        def generator_step() -> tuple[torch.Tensor, torch.Tensor]:
            noise_local = torch.randn(b, args.noise_dim, device=device)
            fake_local = model.generator(insees, noise_local, side)
            adv_sum = torch.tensor(0.0, device=device)
            for t in range(args.time_steps):
                fake_t = fake_local[:, :, t]
                fake_pad_t = F.pad(fake_t, (1, 1, 1, 1))
                adv_t = bce(model.patch_disc(torch.cat([fake_pad_t, insees], dim=1)), ones)
                fake_total_t = fake_pad_t.sum(dim=1, keepdim=True)
                adv_t = adv_t + bce(model.total_disc(torch.cat([fake_total_t, insees], dim=1)), ones)
                adv_sum = adv_sum + adv_t
            adv_local = adv_sum / float(args.time_steps)
            l1_local = F.l1_loss(fake_local, real_seq)
            g_loss_local = args.lambda_adv * adv_local + args.lambda_l1 * l1_local
            return g_loss_local, l1_local

        optim_g.zero_grad()
        g_loss, l1 = generator_step()
        g_loss.backward()
        optim_g.step()
        total_g += g_loss.detach().item() * b
        total_l1 += l1.detach().item() * b
        n_samples += b

        if (step + 1) % args.log_freq == 0:
            print(
                f"  step {step+1}/{len(train_loader)} | "
                f"D {d_loss.item():.4f} | G {g_loss.item():.4f} | L1 {l1.item():.4f}",
                flush=True,
            )

    g_denom = max(n_samples, 1)
    d_denom = max(n_d_samples, 1)
    return total_g / g_denom, total_d / d_denom, total_l1 / g_denom


@torch.no_grad()
def evaluate_l1(model, loader, device, time_steps: int, args, n_batches: int | None = None):
    model.eval()
    total_l1 = 0.0
    n = 0
    for batch_idx, batch in enumerate(tqdm(loader, desc="Val", ncols=100)):
        if n_batches is not None and batch_idx >= int(n_batches):
            break
        patches = batch["x"].to(device)  # [B, L, S, H, W]
        insees = batch["context"].to(device)
        side = maybe_build_weekend_side(batch["metadata"]["date"], args)
        b = patches.size(0)
        seq_len = patches.size(1)
        if time_steps > seq_len:
            raise ValueError(f"time_steps {time_steps} out of range for sequence length {seq_len}")
        real_seq = patches[:, :time_steps].permute(0, 2, 1, 3, 4).contiguous()  # [B, S, T, H, W]
        real0 = real_seq[:, :, 0]
        insees = center_crop_cond(insees, real0.shape[-2] + 2, real0.shape[-1] + 2)
        noise = torch.randn(b, model.generator.noise_dim, device=device)
        fake = model.generator(insees, noise, side)
        l1 = F.l1_loss(fake, real_seq)
        total_l1 += l1.item() * b
        n += b
    return total_l1 / max(n, 1)


@torch.no_grad()
def generate_appshot_samples_batch(model, batch, device, args):
    patches = batch["x"].to(device)
    insees = batch["context"].to(device)
    side = maybe_build_weekend_side(batch["metadata"]["date"], args)
    b = patches.size(0)
    seq_len = patches.size(1)
    if args.time_steps > seq_len:
        raise ValueError(f"time_steps {args.time_steps} out of range for sequence length {seq_len}")
    real_seq = patches[:, : args.time_steps].permute(0, 2, 1, 3, 4).contiguous()
    real0 = real_seq[:, :, 0]
    insees = center_crop_cond(insees, real0.shape[-2] + 2, real0.shape[-1] + 2)
    noise = torch.randn(b, model.generator.noise_dim, device=device)
    fake = model.generator(insees, noise, side)
    return fake.permute(0, 2, 1, 3, 4).detach().cpu().numpy()


@torch.no_grad()
def evaluate_appshot_distributional_validation(
    model,
    loader,
    device,
    args,
    *,
    n_batches: int,
    n_samples: int,
    n_cells: int,
    seed: int,
) -> dict:
    selected_batches = list(islice(loader, int(n_batches)))
    if not selected_batches:
        raise RuntimeError("Distributional validation loader produced no batches.")

    first_shape = tuple(selected_batches[0]["x"].shape)
    if len(first_shape) != 5:
        raise ValueError(f"expected validation batch x shape [B,T,S,H,W], got {first_shape}")
    _, T, S, H, W = first_shape
    if int(args.time_steps) != T:
        raise ValueError(
            f"AppShot distributional validation expects time_steps to match batch length, got {args.time_steps} and {T}"
        )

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
        patches = batch["x"]
        B, batch_T, batch_S, batch_H, batch_W = tuple(patches.shape)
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

        real_np = patches.detach().cpu().numpy().astype(np.float32, copy=False)
        real_selected = real_np[patch_ids_np, :, :, rows_np, cols_np]
        real_cells[group_offset:next_group_offset] = np.transpose(real_selected, (0, 2, 1)).reshape(n_batch_groups, T)

        patches_gpu = patches.to(device)
        insees = batch["context"].to(device)
        side = maybe_build_weekend_side(batch["metadata"]["date"], args)
        real_seq = patches_gpu[:, : args.time_steps].permute(0, 2, 1, 3, 4).contiguous()
        real0 = real_seq[:, :, 0]
        insees = center_crop_cond(insees, real0.shape[-2] + 2, real0.shape[-1] + 2)
        for sample_idx in range(int(n_samples)):
            noise = torch.randn(B, model.generator.noise_dim, device=device)
            generated = model.generator(insees, noise, side)
            gen_np = generated.permute(0, 2, 1, 3, 4).detach().cpu().numpy().astype(np.float32, copy=False)
            gen_selected = gen_np[patch_ids_np, :, :, rows_np, cols_np]
            generated_cells[group_offset:next_group_offset, sample_idx] = np.transpose(gen_selected, (0, 2, 1)).reshape(n_batch_groups, T)
            del generated, gen_np, gen_selected

        del patches_gpu, insees, side, real_seq, real0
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


APPSHOT_CHECKPOINT_ARG_KEYS = (
    "batch_size", "noise_dim", "gen_channels", "disc_channels", "lambda_l1", "lambda_adv",
    "cond_dropout", "time_steps", "version", "conditioning_source",
    "patch_size", "stride", "scaling", "log_transform", "drop_superficie_id", "data_root",
    "test_data_root", "split_cities", "val_cities", "split_id", "train_val_ratio",
    "train_val_cap_per_city", "val_cap_per_city", "disable_side_conditioning", "l1_only_epochs",
)


def apply_appshot_checkpoint_args(args, payload):
    saved_args = payload.get("args") if isinstance(payload, dict) else None
    if not isinstance(saved_args, dict):
        return args
    for key in APPSHOT_CHECKPOINT_ARG_KEYS:
        if key in saved_args and saved_args[key] is not None:
            setattr(args, key, saved_args[key])
    print("[Checkpoint] Applied saved AppShot architecture/data arguments", flush=True)
    return args


def parse_args():
    app_cfg = load_appshot_config()
    train_cfg = app_cfg.get("training", {})
    model_cfg = app_cfg.get("model", {})
    opt_cfg = app_cfg.get("optimizer", {})
    data_cfg = app_cfg.get("data", {})
    runtime_cfg = app_cfg.get("runtime", {})
    run_cfg = CONFIG.get("run_config", {})
    metrics_cfg = dict(CONFIG.get("metrics_config", {}))

    parser = argparse.ArgumentParser(description="Train AppShot-style conditional GAN baseline on NetMob patches.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=train_cfg.get("epochs", CONFIG.get("runtime_config", {}).get("epochs", 80)),
    )
    parser.add_argument("--checkpoint_every", "--checkpoint-every", type=int, default=5)
    parser.add_argument("--resume_training_from", "--resume-training-from", default=None)
    parser.add_argument("--batch_size", type=int, default=train_cfg.get("batch_size", 32))
    parser.add_argument("--noise_dim", type=int, default=model_cfg.get("noise_dim", 128))
    parser.add_argument("--gen_channels", type=int, default=model_cfg.get("gen_channels", 64))
    parser.add_argument("--disc_channels", type=int, default=model_cfg.get("disc_channels", 64))
    parser.add_argument("--lambda_l1", type=float, default=model_cfg.get("lambda_l1", 0.5))
    parser.add_argument("--lambda_adv", type=float, default=model_cfg.get("lambda_adv", 1.0))
    parser.add_argument("--cond_dropout", type=float, default=model_cfg.get("cond_dropout", 0.02))
    parser.add_argument("--learning_rate", type=float, default=opt_cfg.get("learning_rate", 2e-4))
    parser.add_argument("--g_learning_rate", type=float, default=opt_cfg.get("g_learning_rate", None))
    parser.add_argument("--d_learning_rate", type=float, default=opt_cfg.get("d_learning_rate", None))
    parser.add_argument("--betas", nargs=2, type=float, default=opt_cfg.get("betas", [0.5, 0.999]))
    parser.add_argument("--d_update_freq", type=int, default=opt_cfg.get("d_update_freq", 1))
    parser.add_argument("--label_smoothing", type=float, default=opt_cfg.get("label_smoothing", 0.0))
    parser.add_argument("--log_freq", type=int, default=train_cfg.get("log_freq", 50))
    validation_cfg = CONFIG.get("validation_config", {})
    parser.add_argument("--n_batches", type=int, default=validation_cfg.get("n_batches", 8))
    parser.add_argument(
        "--val_every",
        type=int,
        default=int(validation_cfg.get("val_every", 0)),
        help="Legacy alias for --val_rmse_every. Use 0 to disable generated validation RMSE.",
    )
    parser.add_argument(
        "--val_rmse_every",
        type=int,
        default=validation_cfg.get("val_rmse_every", None),
        help="Compute generated validation RMSE every N epochs. Defaults to legacy --val_every.",
    )
    parser.add_argument(
        "--val_rmse_n_batches",
        type=int,
        default=validation_cfg.get("val_rmse_n_batches", None),
        help="Validation batches used for generated RMSE. Defaults to legacy --n_batches.",
    )
    parser.add_argument(
        "--val_distr_every",
        type=int,
        default=int(validation_cfg.get("val_distr_every", 10)),
        help="Compute distributional validation every N epochs. Use 0 to disable.",
    )
    parser.add_argument(
        "--val_distr_n_batches",
        type=int,
        default=int(validation_cfg.get("val_distr_n_batches", 8)),
        help="Validation batches used for distributional validation.",
    )
    parser.add_argument(
        "--val_distr_samples",
        type=int,
        default=int(validation_cfg.get("val_distr_samples", 28)),
        help="Generated samples per distributional validation batch.",
    )
    parser.add_argument(
        "--val_distr_n_cells",
        type=int,
        default=int(validation_cfg.get("val_distr_n_cells", 10000)),
        help="Physical cells sampled for distributional validation.",
    )
    parser.add_argument(
        "--disable_validation",
        action="store_true",
        help="Skip validation metrics and early stopping during training; keep the final epoch generator.",
    )
    parser.add_argument(
        "--disable_side_conditioning",
        action="store_true",
        default=bool(CONFIG.get("common_config", {}).get("disable_side_conditioning", False)),
        help="Disable weekday/weekend side conditioning for training, validation, and generation.",
    )
    parser.add_argument(
        "--l1_only_epochs",
        type=int,
        default=train_cfg.get("l1_only_epochs", 0),
        help="Number of initial epochs with L1-only generator training (no discriminator updates).",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=train_cfg.get("early_stopping_patience", 10),
        help="Number of epochs without val improvement before stopping.",
    )
    parser.add_argument(
        "--early_stopping_min_delta",
        type=float,
        default=train_cfg.get("early_stopping_min_delta", 0.0),
        help="Minimum improvement on monitored validation metric to reset patience.",
    )
    parser.add_argument(
        "--early_stopping_min_epoch",
        type=int,
        default=train_cfg.get("early_stopping_min_epoch", 50),
        help="Minimum epoch before early stopping can trigger.",
    )
    parser.add_argument(
        "--early_stopping_monitor",
        choices=("val_l1", "val_rmse"),
        default=str(train_cfg.get("early_stopping_monitor", "val_l1")),
        help="Validation metric used for best generator checkpointing and early stopping.",
    )
    parser.add_argument("--seed", type=int, default=train_cfg.get("seed", 42))
    parser.add_argument("--run_root", type=str, default="run", help="Root directory for local run artifacts: checkpoints, generated_data, tables, plots.")
    parser.add_argument("--compute_metrics", action="store_true", help="Compute test metrics after generated parquet files are aggregated. Disabled by default.")
    parser.add_argument("--output_dir", type=str, default=runtime_cfg.get("output_dir", "runs/appshot_gan"), help="Deprecated: checkpoints are now saved under --run_root/<run-id-or-name>/checkpoints.")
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
        help="Skip training and resume the post-training test/generation/metrics stage from this generator checkpoint.",
    )
    parser.add_argument("--checkpoint", default=None, help="Local path or wandb:// artifact used for generation.")
    parser.add_argument("--weights", choices=("raw",), default="raw")
    parser.add_argument("--metrics_real_root", type=str, default=str(metrics_cfg.get("real_root", "data/real_data_by_service")))
    parser.add_argument("--metrics_results_root", type=str, default=str(metrics_cfg.get("results_root", "results")), help="Deprecated: metrics tables and plots are now saved under --run_root/<run-id-or-name>.")
    parser.add_argument(
        "--train_cities",
        type=parse_city_list,
        default=train_cfg.get("train_cities", ["Lille", "Marseille", "Nantes"]),
        help='Comma-separated city names for training split, e.g. "Lille,Marseille,Nantes"',
    )
    parser.add_argument(
        "--val_cities",
        type=parse_city_list,
        default=run_cfg.get("val_cities", None),
        help='Comma-separated city names for validation split, e.g. "Toulouse"',
    )
    parser.add_argument(
        "--test_cities",
        type=parse_city_list,
        default=train_cfg.get("test_cities", ["Lyon"]),
        help='Comma-separated city names for test split, e.g. "Lyon"',
    )
    parser.add_argument(
        "--split_cities",
        type=parse_city_list,
        default=run_cfg.get("split_cities", None),
        help="Cities used for leave-one-city-out test split mode.",
    )
    parser.add_argument("--split_id", type=int, default=None, help="Test-city split id into --split_cities.")
    parser.add_argument(
        "--train_val_ratio",
        type=float,
        default=run_cfg.get("train_val_ratio", 0.8),
        help="Train ratio for per-city sample split on the 9 non-test cities.",
    )
    parser.add_argument(
        "--train_val_cap_per_city",
        type=int,
        default=run_cfg.get("train_val_cap_per_city", 2100),
        help="Max train+val samples per non-test city.",
    )
    parser.add_argument(
        "--val_cap_per_city",
        type=int,
        default=run_cfg.get("val_cap_per_city", None),
        help="Max validation samples per dedicated validation city.",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=data_cfg.get("data_root", DATASET_CONFIG.get("data_root", "./data/tensor_data_28days_water")),
    )
    parser.add_argument(
        "--conditioning_source",
        choices=("insee",),
        default="insee",
        help="Static raster context supplied to AppShot.",
    )
    parser.add_argument(
        "--test_data_root",
        type=str,
        default=data_cfg.get("test_data_root", DATASET_CONFIG.get("test_data_root")),
        help="Optional dataset root for test split; defaults to --data_root if unset.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=data_cfg.get("stride", DATASET_CONFIG.get("stride", 8)),
        help="Expected patch stride used when building the dataset (for logging/validation).",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=data_cfg.get("patch_size", DATASET_CONFIG.get("patch_size", 16)),
        help="Patch size used when building the dataset (used for blending mask at aggregation time).",
    )
    parser.add_argument("--scaling", type=str, default=data_cfg.get("scaling", DATASET_CONFIG.get("scaling", "minmax")))
    parser.add_argument(
        "--log_transform",
        action="store_true",
        default=data_cfg.get("log_transform", DATASET_CONFIG.get("log_transform", False)),
        help="Enable log1p transform before scaling.",
    )
    parser.add_argument(
        "--no_log_transform",
        action="store_false",
        dest="log_transform",
        help="Disable log1p transform (overrides dataset_config).",
    )
    parser.add_argument(
        "--drop_superficie_id",
        action="store_true",
        default=data_cfg.get("drop_superficie_id", DATASET_CONFIG.get("drop_superficie_id", True)),
        help="Drop the Superficie INSEE feature (second column).",
    )
    parser.add_argument(
        "--keep_superficie_id",
        action="store_false",
        dest="drop_superficie_id",
        help="Keep the Superficie INSEE feature in conditioning inputs.",
    )
    parser.add_argument(
        "--n_workers",
        type=int,
        default=data_cfg.get("n_workers", CONFIG.get("runtime_config", {}).get("n_workers", 0)),
    )
    parser.add_argument(
        "--pin_memory",
        action="store_true",
        default=bool(data_cfg.get("pin_memory", CONFIG.get("runtime_config", {}).get("pin_memory", False))),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=runtime_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
    )
    # time_steps is intended to be controlled via model_config.json (appshot_config.training.time_steps).
    parser.add_argument(
        "--enable_wandb",
        action="store_true",
        default=runtime_cfg.get("enable_wandb", False),
        help="Enable Weights & Biases logging when --wandb_project is also set.",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="W&B project name.",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=runtime_cfg.get("wandb_run_name"),
        help="Optional W&B run name.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=train_cfg.get("version", "v1"),
        help='AppShot version label to log on W&B (e.g. "v1").',
    )
    args = parser.parse_args()
    args.time_steps = int(train_cfg.get("time_steps", 96))
    if not args.wandb_project:
        args.enable_wandb = False
    if args.g_learning_rate is None:
        args.g_learning_rate = args.learning_rate
    if args.d_learning_rate is None:
        args.d_learning_rate = args.learning_rate
    early_checkpoint_ref = args.resume_training_from or args.checkpoint
    if early_checkpoint_ref:
        early_checkpoint_path = resolve_checkpoint_reference(
            early_checkpoint_ref,
            cache_dir=Path(args.run_root) / "checkpoint_cache",
            wandb_module=wandb,
        )
        args = apply_appshot_checkpoint_args(
            args,
            load_checkpoint(early_checkpoint_path, map_location="cpu"),
        )
    if not (0.0 <= args.label_smoothing < 0.5):
        raise ValueError(f"label_smoothing must be in [0, 0.5), got {args.label_smoothing}")
    if args.lambda_adv < 0.0:
        raise ValueError(f"lambda_adv must be >= 0, got {args.lambda_adv}")
    if args.patch_size <= 0:
        raise ValueError(f"patch_size must be > 0, got {args.patch_size}")
    if args.stride <= 0:
        raise ValueError(f"stride must be > 0, got {args.stride}")
    if int(args.n_batches) <= 0:
        raise ValueError("--n_batches must be > 0 for validation L1")
    if int(args.val_every) < 0:
        raise ValueError(f"--val_every must be >= 0, got {args.val_every}")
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
    if args.val_rmse_every < 0:
        raise ValueError(f"--val_rmse_every must be >= 0, got {args.val_rmse_every}")
    if args.val_rmse_n_batches <= 0:
        raise ValueError(f"--val_rmse_n_batches must be > 0, got {args.val_rmse_n_batches}")
    if args.early_stopping_monitor == "val_rmse" and args.val_rmse_every <= 0:
        raise ValueError("--early_stopping_monitor val_rmse requires --val_rmse_every > 0")
    if int(args.early_stopping_min_epoch) < 0:
        raise ValueError(f"--early_stopping_min_epoch must be >= 0, got {args.early_stopping_min_epoch}")
    if args.val_distr_every < 0:
        raise ValueError(f"--val_distr_every must be >= 0, got {args.val_distr_every}")
    if args.val_distr_every > 0:
        if args.val_distr_n_batches <= 0:
            raise ValueError(f"--val_distr_n_batches must be > 0, got {args.val_distr_n_batches}")
        if args.val_distr_samples <= 0:
            raise ValueError(f"--val_distr_samples must be > 0, got {args.val_distr_samples}")
        if args.val_distr_n_cells <= 0:
            raise ValueError(f"--val_distr_n_cells must be > 0, got {args.val_distr_n_cells}")
    args.use_city_split = args.split_cities is not None or args.split_id is not None
    if not args.use_city_split and args.val_cities is None:
        args.val_cities = train_cfg.get("val_cities", ["Toulouse"])
    if args.use_city_split:
        if args.split_cities is None or args.split_id is None:
            raise ValueError("Both --split_cities and --split_id must be provided when city split mode is enabled")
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
        if args.split_id < 0 or args.split_id >= len(args.split_cities):
            raise ValueError(f"--split_id must be in [0, {len(args.split_cities) - 1}], got {args.split_id}")
        if args.val_cities:
            if not (0.0 < args.train_val_ratio <= 1.0):
                raise ValueError(f"--train_val_ratio must be in (0, 1] when --val_cities is set, got {args.train_val_ratio}")
        elif not (0.0 < args.train_val_ratio < 1.0):
            raise ValueError(f"--train_val_ratio must be in (0, 1) when validation is split from training cities, got {args.train_val_ratio}")
        if args.train_val_cap_per_city is not None and args.train_val_cap_per_city <= 0:
            raise ValueError(f"--train_val_cap_per_city must be > 0 when provided, got {args.train_val_cap_per_city}")
        if args.val_cap_per_city is not None and args.val_cap_per_city <= 0:
            raise ValueError(f"--val_cap_per_city must be > 0 when provided, got {args.val_cap_per_city}")
    for split_name in ("train_cities", "val_cities", "test_cities"):
        cities = getattr(args, split_name, None)
        if not isinstance(cities, (list, tuple)) or any(not isinstance(c, str) for c in cities):
            raise ValueError(f"{split_name} must be a list of strings, got: {cities}")
        if len(cities) == 0:
            raise ValueError(f"{split_name} cannot be empty.")
    metrics_cfg["real_root"] = args.metrics_real_root
    metrics_cfg["results_root"] = args.run_root
    metrics_cfg["group_by_weekend"] = False  # Paper: all 28 real days of a cell form one distribution.
    args.metrics_config = metrics_cfg
    return args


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
    run,
    run_dir: Path,
    run_storage_id: str,
    gen_dir: Path,
    city: str,
    seed: int,
    generation_elapsed_sec: float | None = None,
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
                gen_run_dir=gen_dir,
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

            if run:
                test_timing_payload = {"time/test_metrics_total_sec": metrics_elapsed_sec}
                if generation_elapsed_sec is not None:
                    test_timing_payload["time/test_generate_samples_sec"] = float(generation_elapsed_sec)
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

    if test_metrics is None and run and generation_elapsed_sec is not None:
        wandb.log({"time/test_generate_samples_sec": float(generation_elapsed_sec)})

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
    resume_payload = require_training_checkpoint(load_checkpoint(training_resume_path), "appshot") if training_resume_path else None
    inference_payload = load_checkpoint(resume_checkpoint_path) if args.checkpoint and resume_checkpoint_path else None
    selected_payload = resume_payload or inference_payload
    args = apply_appshot_checkpoint_args(args, selected_payload)
    resume_run_dir = infer_run_dir_from_checkpoint(resume_checkpoint_path) if resume_checkpoint_path else None
    resume_run_storage_id = safe_path_name(resume_run_dir.name) if resume_run_dir is not None else None

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"Using device: {device}")
    print("TRAINING -", vars(args))

    train_loader, val_loader, test_loader, train_cities, val_cities, test_cities = build_dataloaders(args)

    # Infer shapes from the first train sample
    sample = train_loader.dataset[0]
    sample_patch = sample["x"]
    sample_insee = sample.get("context", sample.get("insee"))
    if sample_insee is None:
        raise ValueError("Training sample has no context tensor")
    seq_len, services, height, width = sample_patch.shape
    if args.time_steps <= 1:
        raise ValueError(f"time_steps must be >1, got {args.time_steps}")
    if args.time_steps > seq_len:
        raise ValueError(f"time_steps {args.time_steps} out of range for sequence length {seq_len}")
    sample_insee = center_crop_cond(sample_insee.unsqueeze(0), height + 2, width + 2).squeeze(0)
    cond_channels = sample_insee.shape[0]
    context_channel_names = list(sample["metadata"].get("context_channels", []))
    context_mapping_version = None

    if args.version == "v1":
        from models.appshot_gan import AppShotGAN
        model_kwargs = {}
    else:
        raise ValueError(f"Unknown --version value: {args.version} (expected v1)")

    model = AppShotGAN(
        cond_channels=cond_channels,
        service_channels=services,
        image_size=height,
        noise_dim=args.noise_dim,
        gen_channels=args.gen_channels,
        disc_channels=args.disc_channels,
        time_steps=args.time_steps,
        cond_dropout=args.cond_dropout,
        **model_kwargs,
    ).to(device)

    optim_g = optim.Adam(model.generator.parameters(), lr=args.g_learning_rate, betas=tuple(args.betas))
    optim_d = optim.Adam(
        list(model.patch_disc.parameters()) + list(model.total_disc.parameters()),
        lr=args.d_learning_rate,
        betas=tuple(args.betas),
    )
    bce = nn.BCEWithLogitsLoss()

    metadata = {
        "model": "CartaGenie" if args.l1_only_epochs == args.epochs else "AppShot",
        "version": args.version,
        "conditioning_source": args.conditioning_source,
        "context_channels": cond_channels,
        "context_mapping_version": context_mapping_version,
        "resumed_from_run_id": (resume_payload or {}).get("source_run", {}).get("run_id"),
        "resumed_from_epoch": (resume_payload or {}).get("epoch"),
        "time_steps": args.time_steps,
        "train_cities": ",".join(train_cities),
        "val_cities": ",".join(val_cities),
        "test_cities": ",".join(test_cities),
        "stride": args.stride,
        "cond_dropout": args.cond_dropout,
    }
    run = setup_wandb(args, metadata)
    if run and resume_payload is not None:
        wandb.config.update(
            {
                "resumed_from_run_id": resume_payload.get("source_run", {}).get("run_id"),
                "resumed_from_epoch": int(resume_payload["epoch"]),
            },
            allow_val_change=True,
        )
    run_name = run.name if run and getattr(run, "name", None) else args.wandb_run_name
    if not run_name:
        run_name = f"appshot_{args.version}_seed{args.seed}"
    run_storage_id = resume_run_storage_id or checkpoint_run_id(str(run_name))
    run_dir = resume_run_dir or (Path(args.run_root) / run_storage_id)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best_generator.pth"
    last_path = ckpt_dir / "last_generator.pth"
    print(f"Run artifact directory: {run_dir}")
    print(f"Checkpoint directory: {ckpt_dir}")
    if run:
        wandb.config.update(
            {
                "run_storage_id": run_storage_id,
                "run_dir": str(run_dir),
                "context_channel_names": context_channel_names,
                "context_mapping_version": context_mapping_version,
            },
            allow_val_change=True,
        )

    split_rows = summarize_datasets_by_city(
        train_loader.dataset,
        val_loader.dataset,
        test_loader.dataset,
    )
    print("Dataset split summary (samples per city):")
    print(format_split_summary_table(split_rows))
    if run:
        split_table = wandb.Table(columns=["city", "train_samples", "val_samples", "test_samples"])
        for row in split_rows:
            split_table.add_data(
                row["city"],
                row["train_samples"],
                row["val_samples"],
                row["test_samples"],
            )
        wandb.log({"dataset_split_summary": split_table})

    val_distr_table = None
    if run:
        val_distr_table = wandb.Table(
            columns=["epoch", "metric", "mean", "p05", "p50", "p95", "n_cells", "n_samples", "n_batches"]
        )

    best_val = float("inf")
    patience_counter = 0
    global_step = 0
    start_epoch = 0
    if resume_payload is not None:
        model.load_state_dict(resume_payload["models"]["model"])
        optim_g.load_state_dict(resume_payload["optimizers"]["generator"])
        optim_d.load_state_dict(resume_payload["optimizers"]["discriminator"])
        training_state = resume_payload.get("training_state", {})
        best_val = float(training_state.get("best_val", float("inf")))
        patience_counter = int(training_state.get("patience_counter", 0))
        global_step = int(resume_payload.get("global_step", 0))
        start_epoch = int(resume_payload["epoch"])
        if start_epoch >= int(args.epochs):
            raise ValueError(f"Resume checkpoint epoch {start_epoch} must be less than --epochs {args.epochs}")
        restore_rng_state(resume_payload.get("rng_state"))
        print(f"[ResumeTraining] Loaded {training_resume_path}; continuing at epoch {start_epoch + 1}")

    latest_periodic_path = None

    def save_periodic_checkpoint(epoch_number: int, *, final: bool = False) -> Path:
        nonlocal latest_periodic_path
        payload = build_training_checkpoint(
            trainer="appshot",
            epoch=epoch_number,
            global_step=global_step,
            models={"model": model.state_dict()},
            optimizers={"generator": optim_g.state_dict(), "discriminator": optim_d.state_dict()},
            schedulers={},
            training_state={
                "best_val": best_val,
                "patience_counter": patience_counter,
                "early_stopping_monitor": args.early_stopping_monitor,
            },
            args=vars(args),
            config=CONFIG,
            source_run={
                "run_id": getattr(run, "id", None) if run else None,
                "run_name": str(run_name),
                "parent_run_id": (resume_payload or {}).get("source_run", {}).get("run_id"),
            },
        )
        latest_periodic_path = atomic_torch_save(payload, checkpoint_path(ckpt_dir, epoch_number))
        print(f"[Checkpoint] Saved {latest_periodic_path}", flush=True)
        if run:
            publish_checkpoint_artifact(wandb, latest_periodic_path, trainer="appshot", epoch=epoch_number, final=final)
        return latest_periodic_path
    if resume_checkpoint_path is not None:
        print(f"[ResumeGeneration] Skipping training; resuming post-training stage from {resume_checkpoint_path}")

    for epoch in range(start_epoch if resume_checkpoint_path is None else args.epochs, args.epochs):
        epoch_started_at = time.perf_counter()
        l1_warmup = epoch < args.l1_only_epochs
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        train_started_at = time.perf_counter()
        g_loss, d_loss, l1_loss = train_one_epoch(
            model,
            train_loader,
            optim_g,
            optim_d,
            bce,
            device,
            args,
            l1_only=l1_warmup,
        )
        global_step += len(train_loader)
        train_elapsed_sec = time.perf_counter() - train_started_at
        log_timer(f"epoch {epoch + 1}/{args.epochs} train", train_elapsed_sec)
        if bool(args.disable_validation):
            epoch_elapsed_sec = time.perf_counter() - epoch_started_at
            log_timer(f"epoch {epoch + 1}/{args.epochs} total", epoch_elapsed_sec)
            phase = "L1-only" if l1_warmup else "GAN"
            print(
                f"Epoch {epoch+1} [{phase}] | G {g_loss:.4f} | D {d_loss:.4f} | "
                f"L1 {l1_loss:.4f} | validation disabled",
                flush=True,
            )
            torch.save(model.generator.state_dict(), last_path)
            torch.save(model.generator.state_dict(), best_path)
            if run:
                wandb.log(
                    {
                        "train/g_loss": g_loss,
                        "train/d_loss": d_loss,
                        "train/generator_l1": l1_loss,
                        "phase": phase,
                        "epoch": epoch + 1,
                        "time/train_epoch_sec": train_elapsed_sec,
                        "time/epoch_sec": epoch_elapsed_sec,
                    }
                )
            if checkpoint_due(epoch + 1, args.epochs, args.checkpoint_every):
                save_periodic_checkpoint(epoch + 1, final=(epoch + 1) == args.epochs)
            continue

        val_l1_started_at = time.perf_counter()
        val_l1 = evaluate_l1(model, val_loader, device, args.time_steps, args, n_batches=int(args.n_batches))
        val_l1_elapsed_sec = time.perf_counter() - val_l1_started_at
        log_timer(f"epoch {epoch + 1}/{args.epochs} validation l1", val_l1_elapsed_sec)
        epoch_number = epoch + 1
        metrics_payload = None
        val_metrics_elapsed_sec = 0.0
        should_eval_metrics = int(args.val_rmse_every) > 0 and (
            epoch_number == 1 or epoch_number % int(args.val_rmse_every) == 0 or epoch_number == args.epochs
        )
        should_eval_distr = int(args.val_distr_every) > 0 and (
            epoch_number == 1 or epoch_number % int(args.val_distr_every) == 0 or epoch_number == args.epochs
        )
        if should_eval_metrics:
            val_metrics_started_at = time.perf_counter()
            metrics_payload = evaluate_validation_batches(
                val_loader,
                device,
                n_batches=int(args.val_rmse_n_batches),
                sample_fn_batch=lambda batch, dev: generate_appshot_samples_batch(model, batch, dev, args),
                plot_dir=None,
                plot_n_cells=0,
                progress_desc="Val metrics",
            )
            if metrics_payload is None:
                raise RuntimeError("Validation RMSE could not be computed; check --n_batches and validation loader size.")
            val_metrics_elapsed_sec = time.perf_counter() - val_metrics_started_at
            log_timer(f"epoch {epoch + 1}/{args.epochs} validation metrics", val_metrics_elapsed_sec)
        val_distr_payload = None
        val_distr_elapsed_sec = 0.0
        if should_eval_distr:
            val_distr_started_at = time.perf_counter()
            val_distr_payload = evaluate_appshot_distributional_validation(
                model,
                val_loader,
                device,
                args,
                n_batches=int(args.val_distr_n_batches),
                n_samples=int(args.val_distr_samples),
                n_cells=int(args.val_distr_n_cells),
                seed=int(args.seed) + int(epoch_number),
            )
            val_distr_elapsed_sec = time.perf_counter() - val_distr_started_at
            log_timer(f"epoch {epoch_number}/{args.epochs} validation distributional", val_distr_elapsed_sec)
        val_rmse = float(metrics_payload["rmse"]) if metrics_payload is not None else None
        epoch_elapsed_sec = time.perf_counter() - epoch_started_at
        log_timer(f"epoch {epoch + 1}/{args.epochs} total", epoch_elapsed_sec)
        phase = "L1-only" if l1_warmup else "GAN"
        val_rmse_text = f" | Val RMSE {val_rmse:.4f}" if val_rmse is not None else ""
        print(
            f"Epoch {epoch+1} [{phase}] | G {g_loss:.4f} | D {d_loss:.4f} | "
            f"L1 {l1_loss:.4f} | Val L1 {val_l1:.4f}{val_rmse_text}",
            flush=True,
        )
        if metrics_payload is not None:
            print(
                "[Metrics] "
                f"rmse={metrics_payload['rmse']:.6f} "
                f"n_batches={metrics_payload['n_selected_batches']} "
                f"n_patches={metrics_payload['n_selected_patches']}",
                flush=True,
            )
        if val_distr_payload is not None:
            summary_text = []
            for metric_name, stats in val_distr_payload["summary"].items():
                summary_text.append(
                    f"{metric_name}: mean={stats['mean']:.6f} p50={stats['p50']:.6f} p05={stats['p05']:.6f} p95={stats['p95']:.6f}"
                )
            print(
                "[Val distributional generator] "
                f"n_batches={val_distr_payload['n_batches']} "
                f"n_patches={val_distr_payload['n_patches']} "
                f"n_cells={val_distr_payload['n_cells']} "
                f"n_groups={val_distr_payload['n_cell_service_groups']} "
                f"n_samples={val_distr_payload['n_samples']} | "
                + " | ".join(summary_text),
                flush=True,
            )
        if run:
            log_payload = {
                "train/g_loss": g_loss,
                "train/d_loss": d_loss,
                "train/generator_l1": l1_loss,
                "val/generator_l1": val_l1,
                "phase": phase,
                "epoch": epoch + 1,
                "time/train_epoch_sec": train_elapsed_sec,
                "time/val_generator_l1_sec": val_l1_elapsed_sec,
                "time/epoch_sec": epoch_elapsed_sec,
            }
            if metrics_payload is not None:
                log_payload.update({
                    "val/generator/rmse": metrics_payload["rmse"],
                    "val_metrics/n_selected_batches": metrics_payload["n_selected_batches"],
                    "val_metrics/n_selected_patches": metrics_payload["n_selected_patches"],
                    "time/val_metrics_sec": float(metrics_payload.get("elapsed_sec", val_metrics_elapsed_sec)),
                })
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

        torch.save(model.generator.state_dict(), last_path)
        monitor_name = str(args.early_stopping_monitor)
        monitor_value = val_l1 if monitor_name == "val_l1" else val_rmse
        if monitor_value is None:
            print(f"  Early stop monitor {monitor_name} not evaluated this epoch; patience unchanged.", flush=True)
            continue
        monitor_value = float(monitor_value)
        improved = monitor_value < (best_val - args.early_stopping_min_delta)
        if improved:
            best_val = monitor_value
            patience_counter = 0
            torch.save(model.generator.state_dict(), best_path)
            print(f"  Saved new best generator to {best_path}")
            if run:
                best_payload = {f"best/generator/{monitor_name}": monitor_value}
                if monitor_name == "val_l1":
                    best_payload["best/generator_l1"] = monitor_value
                elif monitor_name == "val_rmse":
                    best_payload["best/generator/rmse"] = monitor_value
                    best_payload["best/queue/rmse"] = monitor_value
                wandb.log(best_payload)
                log_generator_artifact(
                    best_path,
                    run_name=str(run_name),
                    epoch=epoch + 1,
                    val_generator_l1=val_l1,
                    early_stopping_monitor=monitor_name,
                    early_stopping_value=monitor_value,
                )
        elif (epoch + 1) >= args.early_stopping_min_epoch:
            patience_counter += 1
            print(
                f"  Early stop patience {patience_counter}/{args.early_stopping_patience}",
                flush=True,
            )
            if patience_counter >= args.early_stopping_patience:
                print(
                    f"  Early stopping at epoch {epoch+1} (best {monitor_name}={best_val:.4f})",
                    flush=True,
                )
                save_periodic_checkpoint(epoch + 1, final=True)
                break
        else:
            print(
                f"  No {monitor_name} improvement before min epoch {args.early_stopping_min_epoch}; patience not incremented.",
                flush=True,
            )
        if checkpoint_due(epoch + 1, args.epochs, args.checkpoint_every):
            save_periodic_checkpoint(epoch + 1, final=(epoch + 1) == args.epochs)

    try:
        # Use the same best generator for test L1 and downstream generation.
        checkpoint_for_generation = resume_checkpoint_path or (best_path if best_path.exists() else latest_periodic_path)
        checkpoint_for_generation = Path(checkpoint_for_generation)
        if checkpoint_for_generation.exists():
            generator_state = load_checkpoint(checkpoint_for_generation, map_location=device)
            if run and bool(args.disable_validation):
                log_generator_artifact(
                    checkpoint_for_generation,
                    run_name=str(run_name),
                    epoch=int(args.epochs),
                    val_generator_l1=None,
                    early_stopping_monitor="validation_disabled",
                    early_stopping_value=None,
                )
                wandb.run.summary["generation_checkpoint_path"] = str(checkpoint_for_generation)
            if is_training_checkpoint(generator_state, "appshot"):
                model.load_state_dict(generator_state["models"]["model"])
                generator_state = model.generator.state_dict()
            elif isinstance(generator_state, dict) and "generator" in generator_state:
                generator_state = generator_state["generator"]
            model.generator.load_state_dict(generator_state)
            print(f"Loaded generator from {checkpoint_for_generation} before test evaluation")
        elif resume_checkpoint_path is not None:
            raise FileNotFoundError(f"--resume_generation_from checkpoint not found: {resume_checkpoint_path}")
        else:
            print(f"[WARN] best_generator.pth not found at {best_path}; using current weights.")

        test_l1_started_at = time.perf_counter()
        test_l1 = evaluate_l1(model, test_loader, device, args.time_steps, args)
        test_l1_elapsed_sec = time.perf_counter() - test_l1_started_at
        log_timer("test/l1", test_l1_elapsed_sec)
        test_city = test_cities[0]
        print(f"Test L1 ({test_city}): {test_l1:.4f}")
        if run:
            wandb.log({"test/generator_l1": test_l1, "time/test_generator_l1_sec": test_l1_elapsed_sec})

        print("Generating samples on test set (saved locally, not logged)...")
        gen_dir = run_dir / "generated_data"
        generation_started_at = time.perf_counter()
        generated_files = generate_synthetic_parquet(model, test_loader, device, args, gen_dir)
        generation_elapsed_sec = time.perf_counter() - generation_started_at
        log_timer("test/generate_samples", generation_elapsed_sec)
        print(f"Generated files: {generated_files}")

        run_post_generation_steps(
            args=args,
            run=run,
            run_dir=run_dir,
            run_storage_id=run_storage_id,
            gen_dir=gen_dir,
            city=test_city,
            seed=int(args.seed),
            generation_elapsed_sec=generation_elapsed_sec,
        )
    finally:
        if run:
            run.finish()


if __name__ == "__main__":
    main()
