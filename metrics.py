from __future__ import annotations

import hashlib
import gc
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.linalg import sqrtm
from scipy.optimize import linprog
from scipy.spatial.distance import cdist, jensenshannon, pdist
from scipy.stats import pearsonr, wasserstein_distance, wasserstein_distance_nd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from compute_tstr import TSTRConfig, seq2seq_forecast_from_dataframes, tstr_seq2seq_from_dataframes
from config import CONFIG, get_city_dims

try:
    import ot
except ImportError:  # pragma: no cover - exercised only on environments without POT
    ot = None


CITY_DIMS = get_city_dims()
T_COLS = [f"t{i:02d}" for i in range(96)]
NORMALIZED_PLOT_VMIN = -1.0
NORMALIZED_PLOT_VMAX = 1.0
KEY_COLS = ["city", "date", "service", "row", "col"]


@dataclass(frozen=True)
class GeneratedRunMetadata:
    city: str
    seed: int
    parquet_files: Tuple[Path, ...]


def _format_elapsed(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rem:.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m {rem:.1f}s"


def _log_timing(label: str, seconds: float) -> None:
    print(f"[TIMER] {label}: {_format_elapsed(seconds)}", flush=True)


# ===== Tensor RMSE: validation and test reconstruction quality =====

def _as_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _batch_rmse_values(real: Any, generated: Any) -> np.ndarray:
    """RMSE per time series: sqrt(mean_t((x_t - x'_t)^2)).

    Both tensors are expected in canonical batch layout [B, T, S, H, W].
    The output has one value for each tuple (batch item, service, row, col).
    """
    xr = _as_numpy(real).astype(np.float64, copy=False)
    xg = _as_numpy(generated).astype(np.float64, copy=False)
    if xg.ndim == 6:
        if xg.shape[0] != 1:
            raise ValueError("Batch RMSE expects exactly one generated sample")
        xg = xg[0]
    if xr.shape != xg.shape:
        raise ValueError(f"real and generated must have the same shape, got {xr.shape} and {xg.shape}")
    if xr.ndim != 5:
        raise ValueError(f"expected [B,T,S,H,W] tensors, got shape {xr.shape}")
    if xr.shape[1] != 96:
        raise ValueError(f"expected 96 timesteps, got {xr.shape[1]}")

    series_rmse = np.sqrt(np.mean((xr - xg) ** 2, axis=1))
    return series_rmse.reshape(-1)


def compute_batch_rmse(real: Any, generated: Any) -> float:
    """Mean RMSE over all time series in a generated batch."""
    vals = _batch_rmse_values(real, generated)
    return float(np.mean(vals))


def _batch_crps_values(real: Any, generated_samples: Any) -> np.ndarray:
    """Empirical CRPS per scalar series element from generated samples.

    ``real`` is expected in [B,T,S,H,W] layout. ``generated_samples`` is
    expected in [M,B,T,S,H,W] layout, where M is the number of stochastic
    generations for the same real batch.
    """
    xr = _as_numpy(real).astype(np.float64, copy=False)
    xg = _as_numpy(generated_samples).astype(np.float64, copy=False)
    if xr.ndim != 5:
        raise ValueError(f"expected real [B,T,S,H,W] tensor, got shape {xr.shape}")
    if xg.ndim != 6:
        raise ValueError(f"expected generated samples [M,B,T,S,H,W], got shape {xg.shape}")
    if xg.shape[1:] != xr.shape:
        raise ValueError(f"real and generated sample shapes do not align, got {xr.shape} and {xg.shape}")
    if xr.shape[1] != 96:
        raise ValueError(f"expected 96 timesteps, got {xr.shape[1]}")

    n_samples = int(xg.shape[0])
    if n_samples <= 0:
        raise ValueError("CRPS requires at least one generated sample")

    term1 = np.mean(np.abs(xg - xr[None, ...]), axis=0)
    if n_samples == 1:
        term2 = np.zeros_like(term1)
    else:
        sorted_samples = np.sort(xg.reshape(n_samples, -1), axis=0)
        coef = (2.0 * np.arange(n_samples, dtype=np.float64) - (n_samples - 1)).reshape(n_samples, 1)
        mean_abs_diff = (2.0 / (n_samples * n_samples)) * np.sum(sorted_samples * coef, axis=0)
        term2 = 0.5 * mean_abs_diff.reshape(xr.shape)
    crps = term1 - term2
    return np.mean(crps, axis=1).reshape(-1)


def compute_batch_crps(real: Any, generated_samples: Any) -> float:
    """Mean empirical CRPS over all time series in a generated batch."""
    vals = _batch_crps_values(real, generated_samples)
    return float(np.mean(vals))


def _save_first_cell_service_timeseries_plots(
    real: np.ndarray,
    generated: np.ndarray,
    metadata: Dict[str, Any],
    out_dir: Path,
) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)

    services = [str(s) for s in metadata.get("services", [])]
    cities = metadata.get("city", [])
    dates = metadata.get("date", [])
    coords = metadata.get("coords")
    coords_np = _as_numpy(coords) if coords is not None else None

    paths: List[str] = []
    x = np.arange(96)
    bsz, _, n_services, h, w = real.shape
    if bsz == 0 or h == 0 or w == 0:
        return paths

    b, rr, cc = 0, 0, 0
    city = str(cities[b]) if b < len(cities) else "city"
    date = str(dates[b]) if b < len(dates) else "date"
    base_row = int(coords_np[b, 0]) if coords_np is not None else 0
    base_col = int(coords_np[b, 1]) if coords_np is not None else 0
    for s in range(n_services):
        service = services[s] if s < len(services) else f"service{s}"
        service_dir = out_dir / service
        service_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.2, 2.8))
        ax.plot(x, real[b, :, s, rr, cc], color="black", linewidth=1.5, label="real")
        ax.plot(x, generated[b, :, s, rr, cc], color="#1f77b4", linewidth=1.4, label="generated")
        ax.set_title(f"{city} {service} {date} ({base_row + rr},{base_col + cc})", fontsize=8)
        ax.set_xticks([0, 24, 48, 72, 95])
        ax.grid(alpha=0.2, linewidth=0.4)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        plt.tight_layout()
        path = service_dir / f"cell_{city}_{date}_{base_row + rr}_{base_col + cc}.jpg"
        fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        paths.append(str(path))
    return paths


@torch.no_grad()
def evaluate_sampled_batch_rmse(
    loader,
    device,
    *,
    n_batches: int,
    sample_fn_batch,
    plot_dir: Optional[str | Path],
    plot_n_cells: int,
    progress_desc: str = "Validation metrics",
) -> Optional[Dict[str, Any]]:
    """Generate one sample per batch and compute tensor RMSE without writing parquet."""
    if n_batches <= 0:
        return None

    started_at = time.perf_counter()
    rmse_sum = 0.0
    n_series = 0
    selected_batches = 0
    selected_patches = 0
    plot_paths: List[str] = []

    max_batches = int(n_batches)
    for batch in tqdm(islice(loader, max_batches), total=max_batches, desc=progress_desc, leave=False, ncols=100):
        real = batch["x"]
        generated = sample_fn_batch(batch, device)
        vals = _batch_rmse_values(real, generated)
        rmse_sum += float(np.sum(vals))
        n_series += int(vals.size)
        selected_batches += 1
        selected_patches += int(_as_numpy(real).shape[0])

        if plot_dir is not None and int(plot_n_cells) > 0 and not plot_paths:
            plot_paths.extend(
                _save_first_cell_service_timeseries_plots(
                    real=_as_numpy(real),
                    generated=_as_numpy(generated),
                    metadata=batch.get("metadata", {}),
                    out_dir=Path(plot_dir),
                )
            )

    if n_series == 0:
        return None

    elapsed_sec = time.perf_counter() - started_at
    _log_timing(progress_desc, elapsed_sec)
    return {
        "rmse": float(rmse_sum / n_series),
        "n_selected_batches": int(selected_batches),
        "n_selected_patches": int(selected_patches),
        "n_series": int(n_series),
        "plot_paths": sorted(plot_paths),
        "elapsed_sec": float(elapsed_sec),
    }


@torch.no_grad()
def evaluate_validation_batches(*args, **kwargs) -> Optional[Dict[str, Any]]:
    """Backward-compatible alias for sampled-batch RMSE evaluation."""
    return evaluate_sampled_batch_rmse(*args, **kwargs)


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


def summarize_distributional_values(values: list[float]) -> Dict[str, float]:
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


def compute_validation_distributional_summary(
    real_cells: np.ndarray,
    generated_cells: np.ndarray,
) -> Tuple[Dict[str, Dict[str, float]], List[Dict[str, Any]]]:
    """Compute the compact validation distributional metrics used during training.

    ``real_cells`` is [G,T] and ``generated_cells`` is [G,M,T], where G is a
    cell-service group and M is the number of generated samples for that group.
    """
    real_arr = np.asarray(real_cells)
    gen_arr = np.asarray(generated_cells)
    if real_arr.ndim != 2:
        raise ValueError(f"expected real_cells [G,T], got shape {real_arr.shape}")
    if gen_arr.ndim != 3:
        raise ValueError(f"expected generated_cells [G,M,T], got shape {gen_arr.shape}")
    if gen_arr.shape[0] != real_arr.shape[0] or gen_arr.shape[2] != real_arr.shape[1]:
        raise ValueError(f"real and generated cells do not align, got {real_arr.shape} and {gen_arr.shape}")

    metric_values = {
        "wasserstein": [],
        "energy": [],
        "mmd_rbf_sigma1": [],
    }
    for group_idx in tqdm(range(real_arr.shape[0]), desc="Val distributional metrics", leave=False, ncols=100):
        real = real_arr[group_idx:group_idx + 1].astype(np.float64, copy=False)
        generated = gen_arr[group_idx].astype(np.float64, copy=False)
        metric_values["wasserstein"].append(float(wasserstein_distance_nd(real, generated)))
        metric_values["energy"].append(energy_distance_timeseries(real, generated))
        metric_values["mmd_rbf_sigma1"].append(mmd_rbf_sigma1_timeseries(real, generated))

    summary = {
        metric_name: summarize_distributional_values(values)
        for metric_name, values in metric_values.items()
    }
    rows = [
        {
            "metric": metric_name,
            **stats,
        }
        for metric_name, stats in summary.items()
    ]
    return summary, rows


@torch.no_grad()
def evaluate_sampled_batch_crps(
    loader,
    device,
    *,
    n_batches: int,
    num_samples: int,
    sample_fn_batch,
    seed: Optional[int],
    progress_desc: str = "Validation CRPS",
) -> Optional[Dict[str, Any]]:
    """Generate multiple samples per batch and compute empirical tensor CRPS."""
    if int(n_batches) <= 0 or int(num_samples) <= 0:
        return None

    crps_sum = 0.0
    n_series = 0
    selected_batches = 0
    selected_patches = 0

    generator_devices = []
    if getattr(device, "type", None) == "cuda":
        generator_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    rng_context = torch.random.fork_rng(devices=generator_devices)
    with rng_context:
        if seed is not None:
            torch.manual_seed(int(seed))
            if getattr(device, "type", None) == "cuda":
                torch.cuda.manual_seed_all(int(seed))

        started_at = time.perf_counter()
        max_batches = int(n_batches)
        with tqdm(total=max_batches * int(num_samples), desc=progress_desc, leave=False, ncols=100) as pbar:
            for batch in islice(loader, max_batches):
                real = batch["x"]
                generated_samples = []
                for _ in range(int(num_samples)):
                    generated_samples.append(sample_fn_batch(batch, device, 1))
                    pbar.update(1)
                samples = np.stack(generated_samples, axis=0)
                vals = _batch_crps_values(real, samples)
                crps_sum += float(np.sum(vals))
                n_series += int(vals.size)
                selected_batches += 1
                selected_patches += int(_as_numpy(real).shape[0])

    if n_series == 0:
        return None

    elapsed_sec = time.perf_counter() - started_at
    _log_timing(progress_desc, elapsed_sec)
    return {
        "crps": float(crps_sum / n_series),
        "num_samples": int(num_samples),
        "n_selected_batches": int(selected_batches),
        "n_selected_patches": int(selected_patches),
        "n_series": int(n_series),
        "elapsed_sec": float(elapsed_sec),
    }


@torch.no_grad()
def evaluate_generation_crps(*args, **kwargs) -> Optional[Dict[str, Any]]:
    """Backward-compatible alias for sampled-batch CRPS evaluation."""
    return evaluate_sampled_batch_crps(*args, **kwargs)


# ===== Canonical parquet loading =====

def _parquet_schema_names(source: Path) -> List[str]:
    try:
        import pyarrow.parquet as pq

        return list(pq.ParquetFile(source).schema.names)
    except ImportError:
        return list(pd.read_parquet(source).columns)


def _require_canonical_schema(df: pd.DataFrame, source: Path) -> None:
    missing = [c for c in KEY_COLS + T_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"{source} is not a canonical metrics parquet; missing columns: {missing}")


def _require_canonical_parquet_schema(source: Path) -> None:
    names = set(_parquet_schema_names(source))
    missing = [c for c in KEY_COLS + T_COLS if c not in names]
    if missing:
        raise KeyError(f"{source} is not a canonical metrics parquet; missing columns: {missing}")


def _read_first_parquet_city(source: Path) -> str:
    try:
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(source)
        for batch in parquet_file.iter_batches(columns=["city"], batch_size=1):
            if batch.num_rows:
                value = batch.column("city")[0].as_py()
                return str(value)
    except ImportError:
        df = pd.read_parquet(source, columns=["city"])
        if not df.empty:
            return str(df["city"].iloc[0])
    raise ValueError(f"{source} has no rows; cannot infer generated city")


def infer_generated_run_metadata(gen_run_dir: str | Path) -> GeneratedRunMetadata:
    """Infer the single city and seed represented by canonical generated parquet files."""
    gen_run_dir = Path(gen_run_dir)
    if not gen_run_dir.is_dir():
        raise FileNotFoundError(f"Generated data directory not found: {gen_run_dir}")

    seed_re = re.compile(r"^.+_seed(?P<seed>\d+)$")
    parquet_files: List[Path] = []
    cities: set[str] = set()
    seeds: set[int] = set()

    for path in sorted(gen_run_dir.glob("*.parquet")):
        stem = path.stem
        if stem.endswith("_unmerged") or ".tmp" in path.name or "aggregated" in path.name:
            continue
        match = seed_re.match(stem)
        if not match:
            raise ValueError(f"Generated parquet name must end with _seed<number>.parquet: {path}")
        _require_canonical_parquet_schema(path)
        parquet_files.append(path)
        seeds.add(int(match.group("seed")))
        cities.add(_read_first_parquet_city(path))

    if not parquet_files:
        raise FileNotFoundError(f"No canonical generated parquet files found in {gen_run_dir}")
    if len(cities) != 1:
        raise ValueError(f"Generated parquet files must contain exactly one city, found: {sorted(cities)}")
    if len(seeds) != 1:
        raise ValueError(f"Generated parquet files must contain exactly one seed, found: {sorted(seeds)}")

    return GeneratedRunMetadata(
        city=next(iter(cities)),
        seed=next(iter(seeds)),
        parquet_files=tuple(parquet_files),
    )


def _read_service_parquet(root: Path, city: str, service: str) -> pd.DataFrame:
    matches = sorted(root.glob(f"{city}_{service}*.parquet"))
    if not matches:
        raise FileNotFoundError(f"No parquet found for city={city!r}, service={service!r} in {root}")
    frames = []
    for path in matches:
        df = pd.read_parquet(path)
        _require_canonical_schema(df, path)
        frames.append(df[KEY_COLS + T_COLS].copy())
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"].astype(str), format="%Y%m%d")
    out["is_weekend"] = out["date"].dt.dayofweek >= 5
    out["row"] = out["row"].astype(int)
    out["col"] = out["col"].astype(int)
    out["city"] = out["city"].astype(str)
    out["service"] = out["service"].astype(str)
    return out


def _services_in_run(run_dir: Path, city: str) -> List[str]:
    services = set()
    for path in sorted(run_dir.glob(f"{city}_*.parquet")):
        stem = path.stem
        rest = stem[len(city) + 1 :]
        service = rest.rsplit("_seed", 1)[0] if "_seed" in rest else rest
        services.add(service)
    return sorted(services)


def _load_real_and_generated(real_root: Path, gen_run_dir: Path, city: str) -> Dict[str, Dict[str, pd.DataFrame]]:
    frames: Dict[str, Dict[str, pd.DataFrame]] = {}
    for service in _services_in_run(gen_run_dir, city):
        frames[service] = {
            "real": _read_service_parquet(real_root, city, service),
            "generated": _read_service_parquet(gen_run_dir, city, service),
        }
    if not frames:
        raise FileNotFoundError(f"No generated service parquet found in {gen_run_dir} for city={city!r}")
    return frames


def _stable_hash(seed: int, salt: str, values: Iterable[Any]) -> bytes:
    payload = f"{seed}:{salt}:" + ":".join(str(v) for v in values)
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).digest()


def _sample_rows(df: pd.DataFrame, n: int, seed: int, salt: str, sort_cols: List[str]) -> pd.DataFrame:
    df = df.sort_values(sort_cols).reset_index(drop=True)
    if len(df) <= int(n):
        return df
    keys = [(_stable_hash(seed, salt, row), i) for i, row in enumerate(df[sort_cols].itertuples(index=False, name=None))]
    keys.sort(key=lambda item: item[0])
    idx = [i for _, i in keys[: int(n)]]
    return df.iloc[idx].sort_values(sort_cols).reset_index(drop=True)


def _write_table(path: Path, rows: List[Dict[str, Any]], sort_cols: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame.from_records(rows)
    if not df.empty:
        df = df.sort_values(sort_cols).reset_index(drop=True)
    df.to_csv(path, index=False)


# ===== Fréchet distance on embeddings (Context-FID) =====

def _empirical_mean_cov(embeddings: np.ndarray, cov_epsilon: float) -> Tuple[np.ndarray, np.ndarray]:
    values = np.asarray(embeddings, dtype=np.float64)
    mean = np.mean(values, axis=0)
    if values.shape[0] <= 1:
        cov = np.zeros((values.shape[1], values.shape[1]), dtype=np.float64)
    else:
        cov = np.asarray(np.cov(values, rowvar=False), dtype=np.float64)
        if cov.ndim == 0:
            cov = np.asarray([[float(cov)]], dtype=np.float64)
    cov = cov + np.eye(values.shape[1], dtype=np.float64) * float(cov_epsilon)
    return mean, cov


def frechet_distance_embeddings(
    real_embeddings: np.ndarray,
    generated_embeddings: np.ndarray,
    *,
    cov_epsilon: float = 1e-6,
) -> float:
    """Frechet distance between real/generated embedding distributions; see Appendix E."""
    real = np.asarray(real_embeddings, dtype=np.float64)
    generated = np.asarray(generated_embeddings, dtype=np.float64)
    if real.ndim != 2 or generated.ndim != 2 or real.shape[0] == 0 or generated.shape[0] == 0:
        return float("nan")
    if real.shape[1] != generated.shape[1] or not np.all(np.isfinite(real)) or not np.all(np.isfinite(generated)):
        return float("nan")

    mu_r, cov_r = _empirical_mean_cov(real, cov_epsilon)
    mu_g, cov_g = _empirical_mean_cov(generated, cov_epsilon)
    covmean = sqrtm(cov_r.dot(cov_g))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.imag(covmean), 0.0, atol=1e-7):
            return float("nan")
        covmean = np.real(covmean)
    if not np.all(np.isfinite(covmean)):
        return float("nan")

    diff = mu_r - mu_g
    distance = float(diff.dot(diff) + np.trace(cov_r + cov_g - 2.0 * covmean))
    if not np.isfinite(distance):
        return float("nan")
    return max(0.0, distance)


def _sampled_cell_series(
    real: pd.DataFrame,
    generated: pd.DataFrame,
    *,
    service: str,
    seed: int,
    max_cells: int,
    group_by_weekend: bool,
) -> Tuple[Dict[Tuple[Any, ...], np.ndarray], Dict[Tuple[Any, ...], np.ndarray], List[Tuple[Any, ...]]]:
    """Sample the cells shared by real and generated data and group their daily series.

    Embedding-based Fréchet metrics share the same salt so they are evaluated on identical cells.
    """
    cells = real[["city", "row", "col"]].drop_duplicates().merge(
        generated[["city", "row", "col"]].drop_duplicates(),
        on=["city", "row", "col"],
        how="inner",
    )
    cells = _sample_rows(cells, max_cells, seed, f"{service}:core_cells", ["city", "row", "col"])
    real_map = _group_series(real.merge(cells, on=["city", "row", "col"], how="inner"), group_by_weekend=group_by_weekend)
    gen_map = _group_series(generated.merge(cells, on=["city", "row", "col"], how="inner"), group_by_weekend=group_by_weekend)
    return real_map, gen_map, sorted(real_map.keys() & gen_map.keys())


def _split_cell_key(key: Tuple[Any, ...], *, group_by_weekend: bool) -> Tuple[str, str, int, int, str]:
    if group_by_weekend:
        city, svc, row, col, is_weekend = key
        return city, svc, row, col, "weekend" if is_weekend else "weekday"
    city, svc, row, col = key
    return city, svc, row, col, "all"


# ===== TS2Vec Fréchet (Context-FID) metrics =====
# Context-FID (C-FID) on embeddings from frozen TS2Vec encoders pre-trained once with
# scripts/metrics/train_ts2vec_encoder.py; see Paper Evaluation Metrics and Appendix E.
# The cell encoder gives C-FID_cell (ts2vec_fid: per cell, then averaged); the pooled
# encoder gives C-FID_city (ts2vec_fid_pooled: all sampled series of a city and service).

_TS2VEC_ENCODER_CACHE: Dict[Tuple[str, str], Any] = {}


def _ts2vec_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    device = cfg.get("ts2vec_device") or ("cuda" if torch.cuda.is_available() else "cpu")
    out = {
        "cell_encoder_dir": cfg.get("ts2vec_cell_encoder_dir") or None,
        "pooled_encoder_dir": cfg.get("ts2vec_pooled_encoder_dir") or None,
        "cov_epsilon": float(cfg.get("ts2vec_cov_epsilon", 1e-6)),
        "batch_size": int(cfg.get("ts2vec_encode_batch_size", 1024)),
        "device": str(device),
    }
    if out["cell_encoder_dir"] is None and out["pooled_encoder_dir"] is None:
        raise ValueError("TS2Vec metrics need ts2vec_cell_encoder_dir and/or ts2vec_pooled_encoder_dir")
    return out


def load_ts2vec_encoder(encoder_dir: str | Path, *, device: str = "cpu"):
    """Load a frozen TS2Vec encoder saved by scripts/metrics/train_ts2vec_encoder.py (cached per process)."""
    encoder_dir = Path(encoder_dir)
    if not encoder_dir.is_absolute():
        encoder_dir = Path(__file__).resolve().parent / encoder_dir
    cache_key = (str(encoder_dir.resolve()), str(device))
    if cache_key in _TS2VEC_ENCODER_CACHE:
        return _TS2VEC_ENCODER_CACHE[cache_key]

    config_path = encoder_dir / "config.json"
    weights_path = encoder_dir / "encoder.pt"
    if not config_path.exists() or not weights_path.exists():
        raise FileNotFoundError(
            f"TS2Vec encoder not found in {encoder_dir} (expected config.json and encoder.pt); "
            "train it with scripts/metrics/train_ts2vec_encoder.py"
        )
    meta = json.loads(config_path.read_text())
    if int(meta.get("series_length", len(T_COLS))) != len(T_COLS):
        raise ValueError(f"TS2Vec encoder {encoder_dir} was trained on series_length={meta['series_length']}, expected {len(T_COLS)}")

    from ts2vec import TS2Vec

    encoder = TS2Vec(
        input_dims=int(meta["input_dims"]),
        output_dims=int(meta["output_dims"]),
        hidden_dims=int(meta["hidden_dims"]),
        depth=int(meta["depth"]),
        device=device,
    )
    encoder.load(str(weights_path))
    _TS2VEC_ENCODER_CACHE[cache_key] = encoder
    return encoder


def _ts2vec_embeddings(series: np.ndarray, encoder, *, batch_size: int = 1024) -> np.ndarray:
    values = np.asarray(series, dtype=np.float32)
    output_dims = int(encoder._net.output_dims)
    if values.ndim != 2 or values.shape[1] != len(T_COLS) or values.shape[0] == 0:
        return np.empty((0, output_dims), dtype=np.float64)
    if not np.all(np.isfinite(values)):
        return np.empty((0, output_dims), dtype=np.float64)

    embeddings = encoder.encode(values[:, :, None], encoding_window="full_series", batch_size=int(batch_size))
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.shape != (values.shape[0], output_dims) or not np.all(np.isfinite(embeddings)):
        return np.empty((0, output_dims), dtype=np.float64)
    return embeddings


def _ts2vec_metric_rows(
    frames: Dict[str, Dict[str, pd.DataFrame]],
    *,
    seed: int,
    max_cells: int,
    group_by_weekend: bool = False,
    ts2vec_config: Optional[Dict[str, Any]] = None,
    timing_sink: Optional[Dict[str, float]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cfg = _ts2vec_config(dict(ts2vec_config or {}))
    cell_encoder = load_ts2vec_encoder(cfg["cell_encoder_dir"], device=cfg["device"]) if cfg["cell_encoder_dir"] else None
    pooled_encoder = load_ts2vec_encoder(cfg["pooled_encoder_dir"], device=cfg["device"]) if cfg["pooled_encoder_dir"] else None
    embed_kwargs = {"batch_size": cfg["batch_size"]}
    cell_rows: List[Dict[str, Any]] = []
    pooled_rows: List[Dict[str, Any]] = []
    ts2vec_sec = 0.0

    for service, pair in tqdm(frames.items(), desc="TS2Vec metrics services", leave=False):
        real_map, gen_map, keys = _sampled_cell_series(
            pair["real"],
            pair["generated"],
            service=service,
            seed=seed,
            max_cells=max_cells,
            group_by_weekend=group_by_weekend,
        )
        # (city, service, weekday_weekend) -> per-cell pooled-encoder embeddings
        pooled_groups: Dict[Tuple[str, str, str], Dict[str, List[np.ndarray]]] = {}
        for key in tqdm(keys, desc=f"TS2Vec {service}", leave=False):
            city, svc, row, col, weekday_weekend = _split_cell_key(key, group_by_weekend=group_by_weekend)
            xr = real_map[key]
            xg = gen_map[key]
            metric_started_at = time.perf_counter()
            if cell_encoder is not None:
                cell_rows.append({
                    "city": city,
                    "service": svc,
                    "weekday_weekend": weekday_weekend,
                    "row": row,
                    "col": col,
                    "ts2vec_fid": frechet_distance_embeddings(
                        _ts2vec_embeddings(xr, cell_encoder, **embed_kwargs),
                        _ts2vec_embeddings(xg, cell_encoder, **embed_kwargs),
                        cov_epsilon=cfg["cov_epsilon"],
                    ),
                    "n_real_series": int(xr.shape[0]),
                    "n_generated_series": int(xg.shape[0]),
                })
            if pooled_encoder is not None:
                group = pooled_groups.setdefault((city, svc, weekday_weekend), {"real": [], "generated": []})
                group["real"].append(_ts2vec_embeddings(xr, pooled_encoder, **embed_kwargs))
                group["generated"].append(_ts2vec_embeddings(xg, pooled_encoder, **embed_kwargs))
            ts2vec_sec += time.perf_counter() - metric_started_at

        for (city, svc, weekday_weekend), group in sorted(pooled_groups.items()):
            metric_started_at = time.perf_counter()
            # A cell with non-finite series yields empty embeddings; make the pooled score NaN instead of silently dropping it.
            complete = all(emb.shape[0] > 0 for emb in group["real"] + group["generated"])
            real_emb = np.concatenate(group["real"], axis=0)
            gen_emb = np.concatenate(group["generated"], axis=0)
            pooled_rows.append({
                "city": city,
                "service": svc,
                "weekday_weekend": weekday_weekend,
                "ts2vec_fid_pooled": (
                    frechet_distance_embeddings(real_emb, gen_emb, cov_epsilon=cfg["cov_epsilon"]) if complete else float("nan")
                ),
                "n_cells": int(len(group["real"])),
                "n_real_series": int(real_emb.shape[0]),
                "n_generated_series": int(gen_emb.shape[0]),
            })
            ts2vec_sec += time.perf_counter() - metric_started_at

    if timing_sink is not None:
        timing_sink["ts2vec_fid_sec"] = float(ts2vec_sec)
    return cell_rows, pooled_rows


def _ts2vec_summary(cell_rows: List[Dict[str, Any]], pooled_rows: List[Dict[str, Any]]) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    if cell_rows:
        summary["ts2vec_fid"] = _mean_of(cell_rows, "ts2vec_fid")
    if pooled_rows:
        summary["ts2vec_fid_pooled"] = _mean_of(pooled_rows, "ts2vec_fid_pooled")
        for row in pooled_rows:
            suffix = re.sub(r"[^a-z0-9]+", "_", str(row["service"]).lower()).strip("_")
            if row["weekday_weekend"] != "all":
                suffix = f"{suffix}_{row['weekday_weekend']}"
            summary[f"ts2vec_fid_pooled_{suffix}"] = float(row["ts2vec_fid_pooled"])
    return summary


# ===== Distribution metrics on time series =====

def _mean_abs_diff_sample(x: np.ndarray) -> float:
    xs = np.sort(np.asarray(x, dtype=np.float64))
    n = xs.size
    if n <= 1:
        return 0.0
    coef = 2.0 * np.arange(n) - (n - 1)
    return float((2.0 / (n * n)) * np.sum(xs * coef))


def _mean_abs_to_sample(y: np.ndarray, x_sorted: np.ndarray) -> np.ndarray:
    cumsum = np.concatenate(([0.0], np.cumsum(x_sorted)))
    idx = np.searchsorted(x_sorted, y, side="left")
    left = y * idx - cumsum[idx]
    right = (cumsum[-1] - cumsum[idx]) - y * (x_sorted.size - idx)
    return (left + right) / x_sorted.size


def empirical_crps_per_timestep(real_values: np.ndarray, generated_values: np.ndarray) -> float:
    """CRPS_t = mean_y mean_x |x-y| - 0.5 mean_x mean_x' |x-x'|."""
    x = np.sort(np.asarray(generated_values, dtype=np.float64))
    y = np.asarray(real_values, dtype=np.float64)
    return float(np.mean(_mean_abs_to_sample(y, x)) - 0.5 * _mean_abs_diff_sample(x))


def empirical_crps_timeseries(real_series: np.ndarray, generated_series: np.ndarray) -> float:
    """Mean empirical CRPS over the 96 scalar timestep distributions."""
    return float(np.mean([
        empirical_crps_per_timestep(real_series[:, t], generated_series[:, t])
        for t in range(real_series.shape[1])
    ]))


def wasserstein_multivariate_timeseries(real_series: np.ndarray, generated_series: np.ndarray) -> float:
    """Optimal transport distance between empirical distributions of points in R^96."""
    return float(wasserstein_distance_nd(real_series.astype(np.float64), generated_series.astype(np.float64)))


def pairwise_rmse_distance_matrix(real_series: np.ndarray, generated_series: np.ndarray) -> np.ndarray:
    """Pairwise RMSE distances between complete time series."""
    real = np.asarray(real_series, dtype=np.float64)
    generated = np.asarray(generated_series, dtype=np.float64)
    if real.shape[1] != generated.shape[1]:
        raise ValueError(f"real and generated series lengths differ: {real.shape[1]} vs {generated.shape[1]}")
    return cdist(real, generated, metric="euclidean") / np.sqrt(real.shape[1])


def compute_rmse_based_metrics(real_series: np.ndarray, generated_series: np.ndarray) -> Dict[str, float]:
    """RMSE metrics from one reused pairwise real/generated distance matrix."""
    distances = pairwise_rmse_distance_matrix(real_series, generated_series)
    if distances.size == 0:
        return {
            "rmse_pairwise_mean": float("nan"),
            "rmse_min_gen_to_real": float("nan"),
            "rmse_min_real_to_gen": float("nan"),
            "rmse_wasserstein": float("nan"),
        }
    return {
        "rmse_pairwise_mean": float(distances.mean()),
        "rmse_min_gen_to_real": float(distances.min(axis=0).mean()),
        "rmse_min_real_to_gen": float(distances.min(axis=1).mean()),
        "rmse_wasserstein": _uniform_ot_cost(distances),
    }


def _mean_offdiag_from_sqeuclidean(sq_distances: np.ndarray) -> float:
    n = int(sq_distances.shape[0])
    if n <= 1:
        return 0.0
    rows, cols = np.triu_indices(n, k=1)
    return float(np.mean(np.sqrt(sq_distances[rows, cols])))


def compute_euclidean_profile_metrics(real_series: np.ndarray, generated_series: np.ndarray) -> Dict[str, float]:
    """Energy-distance block for 96-step profiles; see Paper Evaluation Metrics."""
    real = np.asarray(real_series, dtype=np.float64)
    generated = np.asarray(generated_series, dtype=np.float64)
    if real.shape[1] != generated.shape[1]:
        raise ValueError(f"real and generated series lengths differ: {real.shape[1]} vs {generated.shape[1]}")
    if real.shape[0] == 0 or generated.shape[0] == 0:
        return {
            "rmse_pairwise_mean": float("nan"),
            "rmse_min_gen_to_real": float("nan"),
            "rmse_min_real_to_gen": float("nan"),
            "rmse_wasserstein": float("nan"),
            "wasserstein_multivariate": float("nan"),
            "energy": float("nan"),
            "mmd_rbf_sigma1": float("nan"),
        }

    d_xx_sq = cdist(real, real, metric="sqeuclidean")
    d_yy_sq = cdist(generated, generated, metric="sqeuclidean")
    d_xy_sq = cdist(real, generated, metric="sqeuclidean")
    d_xy = np.sqrt(d_xy_sq)
    rmse_distances = d_xy / np.sqrt(real.shape[1])

    gamma = 0.5
    mmd2 = float(
        np.exp(-gamma * d_xx_sq).mean()
        + np.exp(-gamma * d_yy_sq).mean()
        - 2.0 * np.exp(-gamma * d_xy_sq).mean()
    )
    return {
        "rmse_pairwise_mean": float(rmse_distances.mean()),
        "rmse_min_gen_to_real": float(rmse_distances.min(axis=0).mean()),
        "rmse_min_real_to_gen": float(rmse_distances.min(axis=1).mean()),
        "rmse_wasserstein": _uniform_ot_cost(rmse_distances),
        "wasserstein_multivariate": _uniform_ot_cost(d_xy),
        "energy": float(2.0 * d_xy.mean() - _mean_offdiag_from_sqeuclidean(d_xx_sq) - _mean_offdiag_from_sqeuclidean(d_yy_sq)),
        "mmd_rbf_sigma1": max(0.0, mmd2),
    }


def _mean_pairwise_distance(x: np.ndarray) -> float:
    if x.shape[0] <= 1:
        return 0.0
    return float(np.mean(pdist(x, metric="euclidean")))


def energy_distance_timeseries(real_series: np.ndarray, generated_series: np.ndarray) -> float:
    """Energy distance between empirical distributions of 96-step series; see Paper Evaluation Metrics."""
    real = np.asarray(real_series, dtype=np.float64)
    generated = np.asarray(generated_series, dtype=np.float64)
    cross = float(np.mean(cdist(real, generated, metric="euclidean")))
    return float(2.0 * cross - _mean_pairwise_distance(real) - _mean_pairwise_distance(generated))


def mmd_rbf_sigma1_timeseries(real_series: np.ndarray, generated_series: np.ndarray) -> float:
    """RBF MMD^2 with sigma=1 over complete 96-step series."""
    real = np.asarray(real_series, dtype=np.float64)
    generated = np.asarray(generated_series, dtype=np.float64)
    d_xx = cdist(real, real, metric="sqeuclidean")
    d_yy = cdist(generated, generated, metric="sqeuclidean")
    d_xy = cdist(real, generated, metric="sqeuclidean")
    gamma = 0.5
    mmd2 = float(np.exp(-gamma * d_xx).mean() + np.exp(-gamma * d_yy).mean() - 2.0 * np.exp(-gamma * d_xy).mean())
    return max(0.0, mmd2)


def _normalize_temporal_distribution(series: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    values = np.asarray(series, dtype=np.float64)
    p = values + float(eps)
    denom = p.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return p / denom


def jensen_shannon_temporal_distance_matrix(
    real_series: np.ndarray,
    generated_series: np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Pairwise JS distance between full 96-step series normalized over time."""
    real = _normalize_temporal_distribution(real_series, eps=eps)
    generated = _normalize_temporal_distribution(generated_series, eps=eps)
    distances = np.empty((real.shape[0], generated.shape[0]), dtype=np.float64)
    for i in range(real.shape[0]):
        for j in range(generated.shape[0]):
            distances[i, j] = float(jensenshannon(real[i], generated[j]))
    return distances


def _uniform_ot_cost(cost_matrix: np.ndarray) -> float:
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] == 0 or cost.shape[1] == 0:
        return float("nan")
    if not np.all(np.isfinite(cost)):
        return float("nan")

    n_real, n_generated = cost.shape
    a = np.ones(n_real, dtype=np.float64) / n_real
    b = np.ones(n_generated, dtype=np.float64) / n_generated
    if ot is not None:
        return float(ot.emd2(a, b, cost))

    n_vars = n_real * n_generated
    a_eq = np.zeros((n_real + n_generated, n_vars), dtype=np.float64)
    for i in range(n_real):
        a_eq[i, i * n_generated : (i + 1) * n_generated] = 1.0
    for j in range(n_generated):
        a_eq[n_real + j, j::n_generated] = 1.0
    result = linprog(
        cost.ravel(),
        A_eq=a_eq,
        b_eq=np.concatenate([a, b]),
        bounds=(0.0, None),
        method="highs",
    )
    return float(result.fun) if result.success else float("nan")


def jsd_temporal_metrics(real_series: np.ndarray, generated_series: np.ndarray) -> Dict[str, float]:
    """JSD shape metrics from one reused pairwise real/generated distance matrix."""
    distances = jensen_shannon_temporal_distance_matrix(real_series, generated_series)
    if distances.size == 0:
        return {
            "jsd_pairwise_mean": float("nan"),
            "jsd_min_gen_to_real": float("nan"),
            "jsd_min_real_to_gen": float("nan"),
            "jsd_wasserstein": float("nan"),
        }
    return {
        "jsd_pairwise_mean": float(distances.mean()),
        "jsd_min_gen_to_real": float(distances.min(axis=0).mean()),
        "jsd_min_real_to_gen": float(distances.min(axis=1).mean()),
        "jsd_wasserstein": _uniform_ot_cost(distances),
    }


def dtw_sakoe_chiba_distance(x: np.ndarray, y: np.ndarray, window: int = 2) -> float:
    """DTW distance for one pair of 1D series with a Sakoe-Chiba band."""
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    n = int(x_values.shape[0])
    m = int(y_values.shape[0])
    if n == 0 or m == 0:
        return float("nan")

    band = max(int(window), abs(n - m))
    costs = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    path_lengths = np.zeros((n + 1, m + 1), dtype=np.int32)
    costs[0, 0] = 0.0

    for i in range(1, n + 1):
        j_start = max(1, i - band)
        j_end = min(m, i + band)
        for j in range(j_start, j_end + 1):
            candidates = (
                (costs[i - 1, j], path_lengths[i - 1, j]),
                (costs[i, j - 1], path_lengths[i, j - 1]),
                (costs[i - 1, j - 1], path_lengths[i - 1, j - 1]),
            )
            prev_cost, prev_length = min(candidates, key=lambda item: item[0])
            if not np.isfinite(prev_cost):
                continue
            costs[i, j] = prev_cost + abs(x_values[i - 1] - y_values[j - 1])
            path_lengths[i, j] = int(prev_length) + 1

    if not np.isfinite(costs[n, m]) or path_lengths[n, m] <= 0:
        return float("nan")
    return float(costs[n, m] / path_lengths[n, m])


def pairwise_dtw_distance_matrix(real_series: np.ndarray, generated_series: np.ndarray, window: int = 2) -> np.ndarray:
    """Pairwise Sakoe-Chiba DTW distances between raw complete time series."""
    real = np.asarray(real_series, dtype=np.float64)
    generated = np.asarray(generated_series, dtype=np.float64)
    distances = np.empty((real.shape[0], generated.shape[0]), dtype=np.float64)
    for i in range(real.shape[0]):
        for j in range(generated.shape[0]):
            distances[i, j] = dtw_sakoe_chiba_distance(real[i], generated[j], window=window)
    return distances


def _quantile_metrics(prefix: str, values: np.ndarray) -> Dict[str, float]:
    finite_values = np.asarray(values, dtype=np.float64)
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        return {
            f"{prefix}_q05": float("nan"),
            f"{prefix}_q25": float("nan"),
            f"{prefix}_q50": float("nan"),
            f"{prefix}_q75": float("nan"),
            f"{prefix}_q95": float("nan"),
        }
    quantiles = np.quantile(finite_values, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        f"{prefix}_q05": float(quantiles[0]),
        f"{prefix}_q25": float(quantiles[1]),
        f"{prefix}_q50": float(quantiles[2]),
        f"{prefix}_q75": float(quantiles[3]),
        f"{prefix}_q95": float(quantiles[4]),
    }


def compute_dtw_based_metrics(real_series: np.ndarray, generated_series: np.ndarray, window: int = 2) -> Dict[str, float]:
    """DTW metrics from one reused pairwise Sakoe-Chiba distance matrix."""
    distances = pairwise_dtw_distance_matrix(real_series, generated_series, window=window)
    if distances.size == 0:
        out = {
            "dtw_pairwise_mean": float("nan"),
            "dtw_min_gen_to_real": float("nan"),
            "dtw_min_real_to_gen": float("nan"),
            "dtw_wasserstein": float("nan"),
        }
        out.update(_quantile_metrics("dtw_min_gen_to_real", np.asarray([], dtype=np.float64)))
        out.update(_quantile_metrics("dtw_min_real_to_gen", np.asarray([], dtype=np.float64)))
        return out

    min_gen_to_real = distances.min(axis=0)
    min_real_to_gen = distances.min(axis=1)
    out = {
        "dtw_pairwise_mean": float(distances.mean()),
        "dtw_min_gen_to_real": float(min_gen_to_real.mean()),
        "dtw_min_real_to_gen": float(min_real_to_gen.mean()),
        "dtw_wasserstein": _uniform_ot_cost(distances),
    }
    out.update(_quantile_metrics("dtw_min_gen_to_real", min_gen_to_real))
    out.update(_quantile_metrics("dtw_min_real_to_gen", min_real_to_gen))
    return out


def compute_psd(series: np.ndarray, remove_dc: bool = True) -> np.ndarray:
    """Power spectral density representation used for spectral fidelity (Paper Evaluation Metrics)."""
    values = np.asarray(series, dtype=np.float64)
    spectrum = np.fft.rfft(values, axis=1)
    psd = np.abs(spectrum) ** 2
    return psd[:, 1:] if remove_dc else psd


def pairwise_psd_distance_matrix(
    real_series: np.ndarray,
    generated_series: np.ndarray,
    remove_dc: bool = True,
) -> np.ndarray:
    """Pairwise L2 distances between real/generated PSD vectors."""
    real_psd = compute_psd(real_series, remove_dc=remove_dc)
    generated_psd = compute_psd(generated_series, remove_dc=remove_dc)
    return cdist(real_psd, generated_psd, metric="euclidean")


def compute_psd_based_metrics(
    real_series: np.ndarray,
    generated_series: np.ndarray,
    remove_dc: bool = True,
) -> Dict[str, float]:
    """PSD Wasserstein metric from one reused pairwise spectral distance matrix."""
    distances = pairwise_psd_distance_matrix(real_series, generated_series, remove_dc=remove_dc)
    if distances.size == 0:
        return {
            "psd_pairwise_mean": float("nan"),
            "psd_wasserstein": float("nan"),
        }
    return {
        "psd_pairwise_mean": float(distances.mean()),
        "psd_wasserstein": _uniform_ot_cost(distances),
    }


def _group_series(df: pd.DataFrame, *, group_by_weekend: bool) -> Dict[Tuple[Any, ...], np.ndarray]:
    grouped = {}
    group_cols = ["city", "service", "row", "col"]
    if group_by_weekend:
        group_cols.append("is_weekend")
    for key, group in df.groupby(group_cols, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        base_key = (str(key[0]), str(key[1]), int(key[2]), int(key[3]))
        if group_by_weekend:
            base_key = base_key + (bool(key[4]),)
        grouped[base_key] = group[T_COLS].to_numpy(np.float64)
    return grouped


def _distribution_metric_rows(
    frames: Dict[str, Dict[str, pd.DataFrame]],
    *,
    seed: int,
    max_cells: int,
    dtw_window: int = 2,
    psd_remove_dc: bool = True,
    group_by_weekend: bool = False,
    timing_sink: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Compute distributional metrics over shared cells, as described in Paper Evaluation Metrics."""
    rows: List[Dict[str, Any]] = []
    euclidean_sec = 0.0
    crps_sec = 0.0
    jsd_sec = 0.0
    dtw_sec = 0.0
    psd_sec = 0.0
    for service, pair in tqdm(frames.items(), desc="Distribution metrics services", leave=False):
        real = pair["real"]
        generated = pair["generated"]
        cells = real[["city", "row", "col"]].drop_duplicates().merge(
            generated[["city", "row", "col"]].drop_duplicates(),
            on=["city", "row", "col"],
            how="inner",
        )
        cells = _sample_rows(cells, max_cells, seed, f"{service}:core_cells", ["city", "row", "col"])
        real_map = _group_series(real.merge(cells, on=["city", "row", "col"], how="inner"), group_by_weekend=group_by_weekend)
        gen_map = _group_series(generated.merge(cells, on=["city", "row", "col"], how="inner"), group_by_weekend=group_by_weekend)

        keys = sorted(real_map.keys() & gen_map.keys())
        for key in tqdm(keys, desc=f"Distribution {service}", leave=False):
            if group_by_weekend:
                city, svc, row, col, is_weekend = key
                weekday_weekend = "weekend" if is_weekend else "weekday"
            else:
                city, svc, row, col = key
                weekday_weekend = "all"
            xr = real_map[key]
            xg = gen_map[key]
            if xr.shape[0] == 0 or xg.shape[0] == 0:
                continue
            euclidean_started_at = time.perf_counter()
            euclidean_metrics = compute_euclidean_profile_metrics(xr, xg)
            euclidean_sec += time.perf_counter() - euclidean_started_at
            crps_started_at = time.perf_counter()
            crps_forward = empirical_crps_timeseries(xr, xg)
            crps_reverse = empirical_crps_timeseries(xg, xr)
            crps_sec += time.perf_counter() - crps_started_at
            jsd_started_at = time.perf_counter()
            jsd_metrics = jsd_temporal_metrics(xr, xg)
            jsd_sec += time.perf_counter() - jsd_started_at
            dtw_started_at = time.perf_counter()
            dtw_metrics = compute_dtw_based_metrics(xr, xg, window=dtw_window)
            dtw_sec += time.perf_counter() - dtw_started_at
            psd_started_at = time.perf_counter()
            psd_metrics = compute_psd_based_metrics(xr, xg, remove_dc=psd_remove_dc)
            psd_sec += time.perf_counter() - psd_started_at
            rows.append({
                "city": city,
                "service": svc,
                "row": row,
                "col": col,
                "weekday_weekend": weekday_weekend,
                **euclidean_metrics,
                "crps_forward": crps_forward,
                "crps_reverse": crps_reverse,
                **jsd_metrics,
                **dtw_metrics,
                **psd_metrics,
                "n_real_series": int(xr.shape[0]),
                "n_generated_series": int(xg.shape[0]),
            })
    if timing_sink is not None:
        timing_sink["euclidean_profile_sec"] = float(euclidean_sec)
        timing_sink["crps_sec"] = float(crps_sec)
        timing_sink["jsd_sec"] = float(jsd_sec)
        timing_sink["dtw_sec"] = float(dtw_sec)
        timing_sink["psd_sec"] = float(psd_sec)
    return rows


def _paired_parquet_rmse_rows(frames: Dict[str, Dict[str, pd.DataFrame]]) -> List[Dict[str, Any]]:
    """RMSE between real/generated series with identical city/date/service/row/col keys."""
    rows: List[Dict[str, Any]] = []
    for service, pair in tqdm(frames.items(), desc="Paired RMSE services", leave=False):
        real = pair["real"]
        generated = pair["generated"]
        aligned = real.merge(
            generated,
            on=KEY_COLS,
            how="inner",
            suffixes=("_real", "_generated"),
        )
        if aligned.empty:
            continue
        real_values = aligned[[f"{t}_real" for t in T_COLS]].to_numpy(np.float64)
        generated_values = aligned[[f"{t}_generated" for t in T_COLS]].to_numpy(np.float64)
        rmse_values = np.sqrt(np.mean((real_values - generated_values) ** 2, axis=1))
        for base, rmse in zip(aligned[KEY_COLS].to_dict("records"), rmse_values):
            row = dict(base)
            row["service"] = service
            row["rmse"] = float(rmse)
            rows.append(row)
    return rows


# ===== Spatial metrics: NEMD, SSIM, PSNR =====

def _normalize_mass(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    min_value = float(np.min(values))
    if min_value < 0.0:
        values = values - min_value
    total = float(np.sum(values))
    if total <= 0.0:
        raise ValueError("Cannot normalize a map with non-positive total mass")
    return values / total


def normalized_earth_movers_distance(coords: np.ndarray, real_values: np.ndarray, generated_values: np.ndarray) -> float:
    """NEMD = EMD(real_mass, generated_mass) / EMD(real_mass, uniform_mass)."""
    real_mass = _normalize_mass(real_values)
    generated_mass = _normalize_mass(generated_values)
    uniform_mass = np.ones(coords.shape[0], dtype=np.float64) / coords.shape[0]
    numerator = _weighted_wasserstein_distance(coords, real_mass, generated_mass)
    denominator = _weighted_wasserstein_distance(coords, real_mass, uniform_mass)
    return float(numerator / denominator) if denominator > 0.0 else float("nan")


def _weighted_wasserstein_distance(coords: np.ndarray, source_mass: np.ndarray, target_mass: np.ndarray) -> float:
    try:
        return float(
            wasserstein_distance_nd(
                coords,
                coords,
                u_weights=source_mass,
                v_weights=target_mass,
            )
        )
    except TypeError as exc:
        # SciPy does not guard against a failed MILP solve when opt_res.fun is None.
        if "NoneType" not in str(exc):
            raise

    coords = np.asarray(coords, dtype=np.float64)
    source_mass = np.asarray(source_mass, dtype=np.float64)
    target_mass = np.asarray(target_mass, dtype=np.float64)
    n_source = int(source_mass.size)
    n_target = int(target_mass.size)
    cost = cdist(coords, coords, metric="euclidean")

    source_constraints = sparse.block_diag(
        [np.ones((1, n_target), dtype=np.float64)] * n_source,
        format="csr",
    )
    target_constraints = sparse.hstack(
        [sparse.eye(n_target, format="csr")] * n_source,
        format="csr",
    )
    constraints = sparse.vstack(
        [source_constraints, target_constraints[:-1]],
        format="csr",
    )
    marginals = np.concatenate([source_mass, target_mass[:-1]])
    result = linprog(
        cost.ravel(),
        A_eq=constraints,
        b_eq=marginals,
        bounds=(0.0, None),
        method="highs",
    )
    if not result.success or result.fun is None:
        raise RuntimeError(f"NEMD optimal transport fallback failed: {result.message}")
    return float(result.fun)


def ssim_psnr_on_city_grid(city: str, coords: np.ndarray, real_values: np.ndarray, generated_values: np.ndarray) -> Tuple[float, float]:
    """SSIM and PSNR after placing aligned cell values into the dense city grid."""
    n_rows, n_cols = CITY_DIMS[city]
    real_grid = np.zeros((n_rows, n_cols), dtype=np.float64)
    generated_grid = np.zeros((n_rows, n_cols), dtype=np.float64)
    rr = coords[:, 0].astype(int)
    cc = coords[:, 1].astype(int)
    real_grid[rr, cc] = real_values
    generated_grid[rr, cc] = generated_values
    data_range = float(max(np.max(real_values), np.max(generated_values)) - min(np.min(real_values), np.min(generated_values)))
    if data_range <= 0.0:
        return float("nan"), float("nan")
    return (
        float(structural_similarity(real_grid, generated_grid, data_range=data_range)),
        float(peak_signal_noise_ratio(real_grid, generated_grid, data_range=data_range)),
    )


def _date_pairs(real_dates: np.ndarray, generated_dates: np.ndarray, n_pairs: int, seed: int, salt: str) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    pairs = []
    for rd in sorted(pd.to_datetime(real_dates)):
        for gd in sorted(pd.to_datetime(generated_dates)):
            pairs.append((_stable_hash(seed, salt, [rd.strftime("%Y%m%d"), gd.strftime("%Y%m%d")]), rd, gd))
    pairs.sort(key=lambda item: item[0])
    return [(rd, gd) for _, rd, gd in pairs[: int(n_pairs)]]


def _daily_maps(df: pd.DataFrame, cells: pd.DataFrame, timesteps: List[str]) -> pd.DataFrame:
    return (
        df.groupby(["date", "row", "col"], as_index=False)[timesteps]
        .mean()
        .merge(cells, on=["row", "col"], how="inner")
    )


def _spatial_metric_rows(
    frames: Dict[str, Dict[str, pd.DataFrame]],
    *,
    city: str,
    seed: int,
    n_cells_nemd: int,
    n_pairs: int,
    timesteps: List[str],
    group_by_weekend: bool = False,
    timing_sink: Optional[Dict[str, float]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    nemd_rows: List[Dict[str, Any]] = []
    image_rows: List[Dict[str, Any]] = []
    nemd_sec = 0.0
    ssim_psnr_sec = 0.0

    if group_by_weekend:
        service_splits = [
            (service, pair, is_weekend, label)
            for service, pair in frames.items()
            for is_weekend, label in ((False, "weekday"), (True, "weekend"))
        ]
    else:
        service_splits = [(service, pair, None, "all") for service, pair in frames.items()]
    for service, pair, is_weekend, label in tqdm(service_splits, desc="Spatial metrics splits", leave=False):
            if group_by_weekend:
                real = pair["real"][pair["real"]["is_weekend"] == is_weekend]
                generated = pair["generated"][pair["generated"]["is_weekend"] == is_weekend]
            else:
                real = pair["real"]
                generated = pair["generated"]
            cells_all = real[["row", "col"]].drop_duplicates().merge(
                generated[["row", "col"]].drop_duplicates(), on=["row", "col"], how="inner"
            )
            if cells_all.empty:
                continue

            cells_nemd = _sample_rows(cells_all, n_cells_nemd, seed, f"{service}:{label}:nemd_cells", ["row", "col"])
            for metric_name, cells in (("nemd", cells_nemd), ("image", cells_all.sort_values(["row", "col"]).reset_index(drop=True))):
                real_daily = _daily_maps(real, cells, timesteps)
                gen_daily = _daily_maps(generated, cells, timesteps)
                pairs = _date_pairs(
                    real_daily["date"].unique(),
                    gen_daily["date"].unique(),
                    n_pairs,
                    seed,
                    f"{service}:{label}:{metric_name}:date_pairs",
                )
                values = {t: [] for t in timesteps}
                values_extra = {t: [] for t in timesteps}
                for rd, gd in tqdm(pairs, desc=f"{metric_name} {service} {label}", leave=False):
                    real_day = real_daily[real_daily["date"] == rd]
                    gen_day = gen_daily[gen_daily["date"] == gd]
                    aligned = cells.merge(real_day, on=["row", "col"], how="inner").merge(
                        gen_day, on=["row", "col"], how="inner", suffixes=("_real", "_generated")
                    )
                    coords = aligned[["row", "col"]].to_numpy(np.float64)
                    for t in timesteps:
                        real_values = aligned[f"{t}_real"].to_numpy(np.float64)
                        gen_values = aligned[f"{t}_generated"].to_numpy(np.float64)
                        if metric_name == "nemd":
                            metric_started_at = time.perf_counter()
                            score = normalized_earth_movers_distance(coords, real_values, gen_values)
                            nemd_sec += time.perf_counter() - metric_started_at
                            if np.isfinite(score):
                                values[t].append(score)
                        else:
                            metric_started_at = time.perf_counter()
                            ssim, psnr = ssim_psnr_on_city_grid(city, coords, real_values, gen_values)
                            ssim_psnr_sec += time.perf_counter() - metric_started_at
                            if np.isfinite(ssim):
                                values[t].append(ssim)
                            if np.isfinite(psnr):
                                values_extra[t].append(psnr)

                for t in timesteps:
                    if metric_name == "nemd":
                        vals = np.asarray(values[t], dtype=np.float64)
                        nemd_rows.append({
                            "city": city,
                            "service": service,
                            "weekday_weekend": label,
                            "timestep": t,
                            "nemd_mean": float(np.mean(vals)) if vals.size else float("nan"),
                            "n_pairs": int(vals.size),
                        })
                    else:
                        ssim_vals = np.asarray(values[t], dtype=np.float64)
                        psnr_vals = np.asarray(values_extra[t], dtype=np.float64)
                        image_rows.append({
                            "city": city,
                            "service": service,
                            "weekday_weekend": label,
                            "timestep": t,
                            "ssim_mean": float(np.mean(ssim_vals)) if ssim_vals.size else float("nan"),
                            "psnr_mean": float(np.mean(psnr_vals)) if psnr_vals.size else float("nan"),
                            "n_pairs": int(max(ssim_vals.size, psnr_vals.size)),
                        })

    if timing_sink is not None:
        timing_sink["nemd_sec"] = float(nemd_sec)
        timing_sink["ssim_psnr_sec"] = float(ssim_psnr_sec)
    return nemd_rows, image_rows


def _image_metric_rows(
    frames: Dict[str, Dict[str, pd.DataFrame]],
    *,
    city: str,
    seed: int,
    n_pairs: int,
    timesteps: List[str],
    group_by_weekend: bool = False,
    timing_sink: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    image_rows: List[Dict[str, Any]] = []
    ssim_psnr_sec = 0.0

    if group_by_weekend:
        service_splits = [
            (service, pair, is_weekend, label)
            for service, pair in frames.items()
            for is_weekend, label in ((False, "weekday"), (True, "weekend"))
        ]
    else:
        service_splits = [(service, pair, None, "all") for service, pair in frames.items()]

    for service, pair, is_weekend, label in tqdm(service_splits, desc="Image metrics splits", leave=False):
        if group_by_weekend:
            real = pair["real"][pair["real"]["is_weekend"] == is_weekend]
            generated = pair["generated"][pair["generated"]["is_weekend"] == is_weekend]
        else:
            real = pair["real"]
            generated = pair["generated"]
        cells = real[["row", "col"]].drop_duplicates().merge(
            generated[["row", "col"]].drop_duplicates(), on=["row", "col"], how="inner"
        )
        if cells.empty:
            continue

        cells = cells.sort_values(["row", "col"]).reset_index(drop=True)
        real_daily = _daily_maps(real, cells, timesteps)
        gen_daily = _daily_maps(generated, cells, timesteps)
        pairs = _date_pairs(
            real_daily["date"].unique(),
            gen_daily["date"].unique(),
            n_pairs,
            seed,
            f"{service}:{label}:image:date_pairs",
        )
        ssim_values = {t: [] for t in timesteps}
        psnr_values = {t: [] for t in timesteps}
        for rd, gd in tqdm(pairs, desc=f"image {service} {label}", leave=False):
            real_day = real_daily[real_daily["date"] == rd]
            gen_day = gen_daily[gen_daily["date"] == gd]
            aligned = cells.merge(real_day, on=["row", "col"], how="inner").merge(
                gen_day, on=["row", "col"], how="inner", suffixes=("_real", "_generated")
            )
            coords = aligned[["row", "col"]].to_numpy(np.float64)
            for t in timesteps:
                real_values = aligned[f"{t}_real"].to_numpy(np.float64)
                gen_values = aligned[f"{t}_generated"].to_numpy(np.float64)
                metric_started_at = time.perf_counter()
                ssim, psnr = ssim_psnr_on_city_grid(city, coords, real_values, gen_values)
                ssim_psnr_sec += time.perf_counter() - metric_started_at
                if np.isfinite(ssim):
                    ssim_values[t].append(ssim)
                if np.isfinite(psnr):
                    psnr_values[t].append(psnr)

        for t in timesteps:
            ssim_vals = np.asarray(ssim_values[t], dtype=np.float64)
            psnr_vals = np.asarray(psnr_values[t], dtype=np.float64)
            image_rows.append({
                "city": city,
                "service": service,
                "weekday_weekend": label,
                "timestep": t,
                "ssim_mean": float(np.mean(ssim_vals)) if ssim_vals.size else float("nan"),
                "psnr_mean": float(np.mean(psnr_vals)) if psnr_vals.size else float("nan"),
                "n_pairs": int(max(ssim_vals.size, psnr_vals.size)),
            })

    if timing_sink is not None:
        timing_sink["ssim_psnr_sec"] = float(ssim_psnr_sec)
    return image_rows


# ===== Spatial autocorrelation Wasserstein =====

def _neighbor_offsets(ring: int) -> List[Tuple[int, int]]:
    if ring == 1:
        return [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
    return [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if max(abs(dr), abs(dc)) == 2]


def _series_lookup(df: pd.DataFrame) -> Dict[Tuple[pd.Timestamp, int, int], np.ndarray]:
    lookup = {}
    for (date, row, col), group in df.groupby(["date", "row", "col"], sort=False):
        lookup[(pd.Timestamp(date), int(row), int(col))] = group[T_COLS].mean().to_numpy(np.float64)
    return lookup


def _local_autocorrelation_distribution(
    lookup: Dict[Tuple[pd.Timestamp, int, int], np.ndarray],
    samples: pd.DataFrame,
    ring: int,
    *,
    desc: str,
) -> List[Dict[str, Any]]:
    """Local neighbor-correlation distribution used for the spatial autocorrelation metric."""
    offsets = _neighbor_offsets(ring)
    out: List[Dict[str, Any]] = []
    sample_iter = samples[["date", "row", "col"]].itertuples(index=False, name=None)
    for date, row, col in tqdm(sample_iter, total=len(samples), desc=desc, leave=False, ncols=100):
        date_ts = pd.Timestamp(date)
        center = lookup.get((date_ts, int(row), int(col)))
        if center is None or float(np.var(center)) == 0.0:
            continue
        vals = []
        for dr, dc in offsets:
            neighbor = lookup.get((date_ts, int(row) + dr, int(col) + dc))
            if neighbor is None or float(np.var(neighbor)) == 0.0:
                continue
            corr = float(pearsonr(center, neighbor).statistic)
            if np.isfinite(corr):
                vals.append(corr)
        if vals:
            out.append({
                "date": date_ts.date().isoformat(),
                "row": int(row),
                "col": int(col),
                "autocorr": float(np.mean(vals)),
                "n_neighbors": int(len(vals)),
            })
    return out


def _autocorrelation_rows(
    frames: Dict[str, Dict[str, pd.DataFrame]],
    *,
    sample_seed: int,
    n_samples: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compare real/generated autocorrelation distributions with Wasserstein distance."""
    rows = []
    value_rows: List[Dict[str, Any]] = []
    for service, pair in tqdm(frames.items(), desc="Autocorr services", leave=False):
        real = pair["real"]
        generated = pair["generated"]
        shared = real[["date", "row", "col"]].drop_duplicates().merge(
            generated[["date", "row", "col"]].drop_duplicates(),
            on=["date", "row", "col"],
            how="inner",
        )
        shared = _sample_rows(shared, n_samples, sample_seed, "autocorr", ["date", "row", "col"])
        print(f"[TEST METRICS] autocorr service={service} samples={len(shared)} sample_seed={sample_seed}", flush=True)
        real_lookup = _series_lookup(real)
        gen_lookup = _series_lookup(generated)
        real_hop1_rows = _local_autocorrelation_distribution(real_lookup, shared, ring=1, desc=f"Autocorr {service} real hop1")
        gen_hop1_rows = _local_autocorrelation_distribution(gen_lookup, shared, ring=1, desc=f"Autocorr {service} gen hop1")
        real_hop2_rows = _local_autocorrelation_distribution(real_lookup, shared, ring=2, desc=f"Autocorr {service} real hop2")
        gen_hop2_rows = _local_autocorrelation_distribution(gen_lookup, shared, ring=2, desc=f"Autocorr {service} gen hop2")

        city = str(real["city"].iloc[0])

        def values(local_rows: List[Dict[str, Any]]) -> List[float]:
            return [float(row["autocorr"]) for row in local_rows]

        def extend_value_rows(source: str, hop: int, local_rows: List[Dict[str, Any]]) -> None:
            for row in local_rows:
                value_rows.append({
                    "city": city,
                    "service": service,
                    "source": source,
                    "hop": int(hop),
                    **row,
                })

        extend_value_rows("real", 1, real_hop1_rows)
        extend_value_rows("generated", 1, gen_hop1_rows)
        extend_value_rows("real", 2, real_hop2_rows)
        extend_value_rows("generated", 2, gen_hop2_rows)

        real_hop1 = values(real_hop1_rows)
        gen_hop1 = values(gen_hop1_rows)
        real_hop2 = values(real_hop2_rows)
        gen_hop2 = values(gen_hop2_rows)

        def wd(a: List[float], b: List[float]) -> float:
            return float(wasserstein_distance(np.asarray(a), np.asarray(b))) if a and b else float("nan")

        rows.append({
            "city": city,
            "service": service,
            "autocorr_wd_hop1": wd(real_hop1, gen_hop1),
            "autocorr_wd_hop2": wd(real_hop2, gen_hop2),
            "n_autocorr_real_hop1": len(real_hop1),
            "n_autocorr_generated_hop1": len(gen_hop1),
            "n_autocorr_real_hop2": len(real_hop2),
            "n_autocorr_generated_hop2": len(gen_hop2),
        })
    return rows, value_rows


# ===== Plots from final parquet =====

def _load_city_outline(city: str) -> Optional[np.ndarray]:
    dims = CITY_DIMS.get(city)
    if dims is None:
        return None
    mask = np.zeros(dims, dtype=np.uint8)
    path = Path("data/geometries/netmob_grids") / f"{city}.geojson"
    if not path.exists():
        return mask
    with path.open("r") as f:
        geojson = json.load(f)
    n_cols = dims[1]
    for feature in geojson.get("features", []):
        tile_id = feature.get("properties", {}).get("tile_id")
        if tile_id is None:
            continue
        row, col = divmod(int(tile_id), n_cols)
        if 0 <= row < dims[0] and 0 <= col < dims[1]:
            mask[row, col] = 1
    return mask


def _plot_final_timeseries(frames: Dict[str, Dict[str, pd.DataFrame]], out_dir: Path, n_cells: int, seed: int) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    x = np.arange(96)
    for service, pair in tqdm(frames.items(), desc="Plot timeseries services", leave=False):
        cells = pair["real"][["city", "row", "col"]].drop_duplicates().merge(
            pair["generated"][["city", "row", "col"]].drop_duplicates(),
            on=["city", "row", "col"],
            how="inner",
        )
        cells = _sample_rows(cells, n_cells, seed, f"{service}:plot_cells", ["city", "row", "col"])
        for city, row, col in tqdm(
            list(cells[["city", "row", "col"]].itertuples(index=False, name=None)),
            desc=f"Plot timeseries {service}",
            leave=False,
        ):
            real = pair["real"][(pair["real"]["city"] == city) & (pair["real"]["row"] == row) & (pair["real"]["col"] == col)]
            generated = pair["generated"][(pair["generated"]["city"] == city) & (pair["generated"]["row"] == row) & (pair["generated"]["col"] == col)]
            xr = real[T_COLS].to_numpy(np.float64)
            xg = generated[T_COLS].to_numpy(np.float64)
            if xr.size == 0 or xg.size == 0:
                continue
            fig, ax = plt.subplots(figsize=(6.2, 2.8))
            real_q10, real_q50, real_q90 = np.quantile(xr, [0.1, 0.5, 0.9], axis=0)
            gen_q10, gen_q50, gen_q90 = np.quantile(xg, [0.1, 0.5, 0.9], axis=0)
            ax.fill_between(x, real_q10, real_q90, color="black", alpha=0.14, linewidth=0)
            ax.fill_between(x, gen_q10, gen_q90, color="#1f77b4", alpha=0.18, linewidth=0)
            ax.plot(x, real_q50, color="black", linewidth=1.5, label="real median")
            ax.plot(x, gen_q50, color="#1f77b4", linewidth=1.4, label="generated median")
            ax.set_title(f"{city} {service} ({row},{col}) all days", fontsize=8)
            ax.set_xticks([0, 24, 48, 72, 95])
            ax.grid(alpha=0.2, linewidth=0.4)
            ax.legend(fontsize=7, frameon=False, loc="upper right")
            plt.tight_layout()
            path = out_dir / service / f"{city}_all_{row}_{col}.pdf"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)
            paths.append(str(path))
    return paths


def _plot_final_heatmaps(frames: Dict[str, Dict[str, pd.DataFrame]], city: str, out_dir: Path, n_dates: int, seed: int) -> List[str]:
    del n_dates, seed
    out_dir.mkdir(parents=True, exist_ok=True)
    dims = CITY_DIMS[city]
    outline = _load_city_outline(city)
    paths: List[str] = []
    timestep_specs = [("t00", "00"), ("t23", "06"), ("t35", "12"), ("t71", "18")]
    for service, pair in tqdm(frames.items(), desc="Plot heatmap services", leave=False):
        real_dates = set(pd.to_datetime(pair["real"]["date"]).unique())
        generated_dates = set(pd.to_datetime(pair["generated"]["date"]).unique())
        common_dates = sorted(real_dates & generated_dates)
        selected_dates = []
        for is_weekend, label in ((False, "weekday"), (True, "weekend")):
            matching = [d for d in common_dates if (pd.Timestamp(d).dayofweek >= 5) == is_weekend]
            if matching:
                selected_dates.append((pd.Timestamp(matching[0]), label))

        for source_name, df in (("real", pair["real"]), ("generated", pair["generated"])):
            plot_items = [
                (date, label, timestep, hour_label)
                for date, label in selected_dates
                for timestep, hour_label in timestep_specs
                if timestep in df.columns
            ]
            for date, label, timestep, hour_label in tqdm(
                plot_items,
                desc=f"Plot heatmaps {service} {source_name}",
                leave=False,
            ):
                day = df[df["date"] == pd.Timestamp(date)]
                grid = np.full(dims, np.nan, dtype=np.float64)
                grid[day["row"].to_numpy(int), day["col"].to_numpy(int)] = day[timestep].to_numpy(np.float64)
                fig, ax = plt.subplots(figsize=(4, 4))
                n_rows, n_cols = grid.shape
                x_edges = np.arange(n_cols + 1, dtype=np.float64) - 0.5
                y_edges = np.arange(n_rows + 1, dtype=np.float64) - 0.5
                ax.pcolormesh(
                    x_edges,
                    y_edges,
                    np.ma.masked_invalid(grid),
                    cmap="magma",
                    shading="flat",
                    vmin=NORMALIZED_PLOT_VMIN,
                    vmax=NORMALIZED_PLOT_VMAX,
                    linewidth=0,
                    rasterized=True,
                )
                ax.set_xlim(-0.5, n_cols - 0.5)
                ax.set_ylim(n_rows - 0.5, -0.5)
                ax.set_aspect("equal")
                if outline is not None and outline.size > 1:
                    ax.contour(outline, levels=[0.5], colors="black", linewidths=0.8)
                date_label = pd.Timestamp(date).strftime("%Y%m%d")
                ax.set_title(f"{city} {service} {source_name} {date_label} {label} {timestep} ({hour_label}:00)", fontsize=8)
                ax.axis("off")
                plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
                path = out_dir / service / f"{source_name}_{date_label}_{label}_{timestep}_{hour_label}h.pdf"
                path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0)
                plt.close(fig)
                paths.append(str(path))
    return paths


# ===== Test entry point =====

def _mean_of(rows: List[Dict[str, Any]], key: str) -> float:
    vals = np.asarray([row.get(key, np.nan) for row in rows], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if vals.size else float("nan")


def evaluate_ts2vec_metrics_from_parquets(
    *,
    real_root: str | Path,
    gen_run_dir: str | Path,
    city: str,
    seed: int,
    metrics_config: Optional[Dict[str, Any]] = None,
    results_dir: str | Path,
) -> Dict[str, Any]:
    total_started_at = time.perf_counter()
    timings: Dict[str, float] = {}

    cfg = dict(CONFIG.get("metrics_config", {}))
    if metrics_config:
        cfg.update(metrics_config)
    cfg["ts2vec_fid_enabled"] = True

    real_root = Path(real_root)
    gen_run_dir = Path(gen_run_dir)
    print(f"[TEST METRICS] scanning generated parquet services city={city}", flush=True)
    services = _services_in_run(gen_run_dir, city)
    if not services:
        raise FileNotFoundError(f"No generated service parquet found in {gen_run_dir} for city={city!r}")
    print(f"[TEST METRICS] services={services}", flush=True)

    tables_dir = Path(results_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    cell_rows: List[Dict[str, Any]] = []
    pooled_rows: List[Dict[str, Any]] = []

    def add_elapsed(key: str, label: str, started_at: float) -> float:
        elapsed = time.perf_counter() - started_at
        timings[key] = float(timings.get(key, 0.0) + elapsed)
        _log_timing(label, elapsed)
        return elapsed

    for service in services:
        print(f"[TEST METRICS] loading parquet frames city={city} service={service}", flush=True)
        load_started_at = time.perf_counter()
        frames = {
            service: {
                "real": _read_service_parquet(real_root, city, service),
                "generated": _read_service_parquet(gen_run_dir, city, service),
            }
        }
        add_elapsed("load_parquet_frames_sec", "test/load_parquet_frames", load_started_at)

        print(f"[TEST METRICS] computing TS2Vec Fréchet service={service}", flush=True)
        step_started_at = time.perf_counter()
        service_timings: Dict[str, float] = {}
        service_cell_rows, service_pooled_rows = _ts2vec_metric_rows(
            frames,
            seed=int(seed),
            max_cells=int(cfg.get("n_cells_eval", 10000)),
            group_by_weekend=bool(cfg.get("group_by_weekend", False)),
            ts2vec_config=cfg,
            timing_sink=service_timings,
        )
        cell_rows.extend(service_cell_rows)
        pooled_rows.extend(service_pooled_rows)
        for key, value in service_timings.items():
            timings[key] = float(timings.get(key, 0.0) + float(value))
        add_elapsed("ts2vec_metrics_sec", "test/ts2vec_metrics", step_started_at)
        print(
            f"[TEST METRICS] TS2Vec rows service={service} cells={len(service_cell_rows)} pooled={len(service_pooled_rows)}",
            flush=True,
        )
        del frames
        gc.collect()

    if "ts2vec_fid_sec" in timings:
        _log_timing("test/ts2vec_fid", timings["ts2vec_fid_sec"])
    print(f"[TEST METRICS] writing TS2Vec tables to {tables_dir}", flush=True)
    _write_table(tables_dir / "ts2vec_fid_cells.csv", cell_rows, ["service", "weekday_weekend", "city", "row", "col"])
    _write_table(tables_dir / "ts2vec_fid_pooled.csv", pooled_rows, ["service", "weekday_weekend", "city"])

    summary = _ts2vec_summary(cell_rows, pooled_rows)
    timings["total_sec"] = float(time.perf_counter() - total_started_at)
    _log_timing("test/total_ts2vec_metrics", timings["total_sec"])

    return {
        "summary": summary,
        "plot_paths": [],
        "timings": timings,
        "tables": {
            "ts2vec_fid_cells": str(tables_dir / "ts2vec_fid_cells.csv"),
            "ts2vec_fid_pooled": str(tables_dir / "ts2vec_fid_pooled.csv"),
        },
    }


def _utility_cells(df: pd.DataFrame) -> pd.DataFrame:
    return df[["row", "col"]].drop_duplicates().sort_values(["row", "col"]).reset_index(drop=True)


def _utility_filter_cells(df: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    if cells.empty:
        return df.iloc[0:0].copy()
    return df.merge(cells[["row", "col"]], on=["row", "col"], how="inner")


def _utility_split_cells(cells: pd.DataFrame, *, split_seed: int, train_fraction: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic spatial split for the TSTR/TRTR utility protocol."""
    cells = _utility_cells(cells)
    if cells.empty:
        raise ValueError("Cannot split an empty utility support cell set")
    train_fraction = float(train_fraction)
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f"utility_train_cell_fraction must be in (0,1), got {train_fraction}")
    keys = [
        (_stable_hash(int(split_seed), "utility_spatial_split", row), i)
        for i, row in enumerate(cells[["row", "col"]].itertuples(index=False, name=None))
    ]
    keys.sort(key=lambda item: item[0])
    n_train = int(round(train_fraction * len(cells)))
    if len(cells) > 1:
        n_train = min(max(1, n_train), len(cells) - 1)
    else:
        n_train = 1
    train_idx = sorted(i for _, i in keys[:n_train])
    test_idx = sorted(i for _, i in keys[n_train:])
    return (
        cells.iloc[train_idx].sort_values(["row", "col"]).reset_index(drop=True),
        cells.iloc[test_idx].sort_values(["row", "col"]).reset_index(drop=True),
    )


def _utility_tstr_config(cfg: Dict[str, Any]) -> TSTRConfig:
    return TSTRConfig(
        in_len=int(cfg.get("tstr_in_len", 12)),
        out_len=int(cfg.get("tstr_out_len", 84)),
        hidden_size=int(cfg.get("tstr_hidden_size", 64)),
        num_layers=int(cfg.get("tstr_num_layers", 3)),
        teacher_forcing_ratio=float(cfg.get("tstr_teacher_forcing_ratio", 0.5)),
        lr=float(cfg.get("tstr_lr", 1e-3)),
        batch_size=int(cfg.get("tstr_batch_size", 256)),
        max_epochs=int(cfg.get("tstr_max_epochs", 100)),
        patience=int(cfg.get("tstr_patience", 3)),
        min_delta=float(cfg.get("tstr_min_delta", 0.0)),
        train_samples=cfg.get("utility_tstr_train_samples", None),
        test_samples=cfg.get("utility_tstr_test_samples", None),
        val_fraction=float(cfg.get("tstr_val_fraction", 0.1)),
    )


def _utility_hparams(cfg: Dict[str, Any], *, split_id: int, split_seed: int) -> Dict[str, Any]:
    keys = [
        "tstr_in_len",
        "tstr_out_len",
        "tstr_hidden_size",
        "tstr_num_layers",
        "tstr_teacher_forcing_ratio",
        "tstr_lr",
        "tstr_batch_size",
        "tstr_max_epochs",
        "tstr_patience",
        "tstr_min_delta",
        "utility_tstr_train_samples",
        "utility_tstr_test_samples",
        "tstr_val_fraction",
        "utility_train_cell_fraction",
        "utility_train_cells",
        "utility_test_cells",
        "utility_missing_cell_threshold",
    ]
    return {"split_id": int(split_id), "utility_split_seed": int(split_seed), **{key: cfg.get(key) for key in keys}}


def _utility_hash_payload(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=12).hexdigest()


def _utility_cache_paths(cache_root: str | Path, *, split_id: int, city: str, service: str) -> Dict[str, Path]:
    base = Path(cache_root) / f"split_{int(split_id)}" / str(city) / str(service)
    return {
        "base": base,
        "support_cells": base / "support_cells.csv",
        "train_cells": base / "train_cells.csv",
        "test_cells": base / "test_cells.csv",
        "support_metadata": base / "support_metadata.json",
        "trtr_metrics": base / "trtr_metrics.json",
    }


def _utility_shared_cache_paths(cache_root: str | Path, *, split_id: int, city: str) -> Dict[str, Path]:
    base = Path(cache_root) / f"split_{int(split_id)}" / str(city) / "_shared"
    return {
        "base": base,
        "support_cells": base / "support_cells.csv",
        "train_cells": base / "train_cells.csv",
        "test_cells": base / "test_cells.csv",
        "support_metadata": base / "support_metadata.json",
    }


def _utility_cap_cells(cells: pd.DataFrame, *, max_cells: Optional[int], split_seed: int, salt: str) -> pd.DataFrame:
    cells = _utility_cells(cells)
    if max_cells is None:
        return cells
    max_cells = int(max_cells)
    if max_cells <= 0:
        raise ValueError(f"utility cell cap must be > 0 when set, got {max_cells}")
    if len(cells) <= max_cells:
        return cells
    keys = [
        (_stable_hash(int(split_seed), salt, row), i)
        for i, row in enumerate(cells[["row", "col"]].itertuples(index=False, name=None))
    ]
    keys.sort(key=lambda item: item[0])
    idx = sorted(i for _, i in keys[:max_cells])
    return cells.iloc[idx].sort_values(["row", "col"]).reset_index(drop=True)


def _intersect_cell_frames(cell_frames: List[pd.DataFrame]) -> pd.DataFrame:
    if not cell_frames:
        return pd.DataFrame(columns=["row", "col"])
    out = _utility_cells(cell_frames[0])
    for cells in cell_frames[1:]:
        out = out.merge(_utility_cells(cells), on=["row", "col"], how="inner")
        out = _utility_cells(out)
    return out


def _build_or_load_utility_shared_support(
    *,
    real_root: Path,
    gen_run_dir: Path,
    city: str,
    services: List[str],
    cache_paths: Dict[str, Path],
    split_id: int,
    split_seed: int,
    train_fraction: float,
    train_cell_cap: Optional[int],
    test_cell_cap: Optional[int],
    hparams: Dict[str, Any],
    model_family: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build the common spatial support used by the utility metric in Appendix E."""
    metadata_path = cache_paths["support_metadata"]
    required = [cache_paths["support_cells"], cache_paths["train_cells"], cache_paths["test_cells"]]
    hparams_hash = _utility_hash_payload(hparams)
    if all(path.exists() for path in required) and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("hparams_hash") == hparams_hash:
            support_cells = _read_utility_cells(cache_paths["support_cells"])
            train_cells = _read_utility_cells(cache_paths["train_cells"])
            test_cells = _read_utility_cells(cache_paths["test_cells"])
            return support_cells, train_cells, test_cells, metadata
        if model_family != "urbandiff":
            raise ValueError(
                f"Shared utility support hparams hash mismatch for {city}/split_{split_id}: "
                f"cached={metadata.get('hparams_hash')} current={hparams_hash}. "
                "Run the UrbanDiff utility phase first to rebuild the shared cache."
            )
        print(
            f"[UTILITY] rebuilding shared support cache city={city} split_id={split_id} "
            f"cached_hash={metadata.get('hparams_hash')} current_hash={hparams_hash}",
            flush=True,
        )

    if model_family != "urbandiff":
        missing = [str(path) for path in [*required, metadata_path] if not path.exists()]
        raise FileNotFoundError(
            "Shared utility support cache must be created by the UrbanDiff run before "
            f"{model_family}; missing: {missing}"
        )

    cell_frames: List[pd.DataFrame] = []
    per_service_counts: Dict[str, Dict[str, int]] = {}
    for service in services:
        real = _read_service_parquet(real_root, city, service)
        generated = _read_service_parquet(gen_run_dir, city, service)
        real_cells = _utility_cells(real)
        generated_cells = _utility_cells(generated)
        cell_frames.append(real_cells.merge(generated_cells, on=["row", "col"], how="inner"))
        per_service_counts[service] = {
            "n_real_cells": int(len(real_cells)),
            "n_urbandiff_generated_cells": int(len(generated_cells)),
            "n_intersection_cells": int(len(_utility_cells(cell_frames[-1]))),
        }
        del real, generated
        gc.collect()

    # Appendix E: all TSTR/TRTR runs use the same cells and deterministic split.
    support_cells = _intersect_cell_frames(cell_frames)
    if support_cells.empty:
        raise ValueError(f"Empty shared utility support for city={city} services={services}")
    full_train_cells, full_test_cells = _utility_split_cells(
        support_cells,
        split_seed=int(split_seed),
        train_fraction=float(train_fraction),
    )
    train_cells = _utility_cap_cells(
        full_train_cells,
        max_cells=train_cell_cap,
        split_seed=int(split_seed),
        salt=f"utility_train_cell_cap:{int(split_id)}:{city}",
    )
    test_cells = _utility_cap_cells(
        full_test_cells,
        max_cells=test_cell_cap,
        split_seed=int(split_seed),
        salt=f"utility_test_cell_cap:{int(split_id)}:{city}",
    )
    metadata = {
        "city": city,
        "split_id": int(split_id),
        "services": list(services),
        "model_family_for_support": "urbandiff",
        "utility_split_seed": int(split_seed),
        "utility_train_cell_fraction": float(train_fraction),
        "utility_train_cells": None if train_cell_cap is None else int(train_cell_cap),
        "utility_test_cells": None if test_cell_cap is None else int(test_cell_cap),
        "n_support_cells": int(len(support_cells)),
        "n_full_train_cells": int(len(full_train_cells)),
        "n_full_test_cells": int(len(full_test_cells)),
        "n_train_cells": int(len(train_cells)),
        "n_test_cells": int(len(test_cells)),
        "per_service_counts": per_service_counts,
        "hparams": hparams,
        "hparams_hash": hparams_hash,
    }
    _write_utility_cells(cache_paths["support_cells"], support_cells)
    _write_utility_cells(cache_paths["train_cells"], train_cells)
    _write_utility_cells(cache_paths["test_cells"], test_cells)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return support_cells, train_cells, test_cells, metadata


def _read_utility_cells(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Utility cell cache not found: {path}")
    df = pd.read_csv(path)
    missing = {"row", "col"} - set(df.columns)
    if missing:
        raise ValueError(f"Utility cell cache {path} is missing columns: {sorted(missing)}")
    df = df[["row", "col"]].copy()
    df["row"] = df["row"].astype(int)
    df["col"] = df["col"].astype(int)
    return _utility_cells(df)


def _write_utility_cells(path: Path, cells: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _utility_cells(cells).to_csv(path, index=False)


def _build_or_load_utility_support(
    *,
    real: pd.DataFrame,
    generated: pd.DataFrame,
    cache_paths: Dict[str, Path],
    city: str,
    service: str,
    split_id: int,
    split_seed: int,
    train_fraction: float,
    hparams: Dict[str, Any],
    model_family: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    metadata_path = cache_paths["support_metadata"]
    required = [cache_paths["support_cells"], cache_paths["train_cells"], cache_paths["test_cells"]]
    if all(path.exists() for path in required) and metadata_path.exists():
        support_cells = _read_utility_cells(cache_paths["support_cells"])
        train_cells = _read_utility_cells(cache_paths["train_cells"])
        test_cells = _read_utility_cells(cache_paths["test_cells"])
        metadata = json.loads(metadata_path.read_text())
        return support_cells, train_cells, test_cells, metadata

    if model_family != "urbandiff":
        missing = [str(path) for path in [*required, metadata_path] if not path.exists()]
        raise FileNotFoundError(
            "Utility support/TRTR cache must be created by the UrbanDiff run before "
            f"{model_family}; missing: {missing}"
        )

    support_cells = _utility_cells(real).merge(_utility_cells(generated), on=["row", "col"], how="inner")
    support_cells = _utility_cells(support_cells)
    train_cells, test_cells = _utility_split_cells(
        support_cells,
        split_seed=int(split_seed),
        train_fraction=float(train_fraction),
    )
    metadata = {
        "city": city,
        "service": service,
        "split_id": int(split_id),
        "model_family_for_support": "urbandiff",
        "utility_split_seed": int(split_seed),
        "utility_train_cell_fraction": float(train_fraction),
        "n_real_cells": int(len(_utility_cells(real))),
        "n_urbandiff_generated_cells": int(len(_utility_cells(generated))),
        "n_support_cells": int(len(support_cells)),
        "n_train_cells": int(len(train_cells)),
        "n_test_cells": int(len(test_cells)),
        "hparams": hparams,
        "hparams_hash": _utility_hash_payload(hparams),
    }
    _write_utility_cells(cache_paths["support_cells"], support_cells)
    _write_utility_cells(cache_paths["train_cells"], train_cells)
    _write_utility_cells(cache_paths["test_cells"], test_cells)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return support_cells, train_cells, test_cells, metadata


def _load_or_compute_trtr_metrics(
    *,
    real: pd.DataFrame,
    train_cells: pd.DataFrame,
    test_cells: pd.DataFrame,
    cache_paths: Dict[str, Path],
    city: str,
    service: str,
    split_id: int,
    split_seed: int,
    config: TSTRConfig,
    hparams: Dict[str, Any],
    model_family: str,
    progress: bool,
) -> Dict[str, Any]:
    """Compute the train-on-real/test-on-real denominator for the utility ratio."""
    trtr_path = cache_paths["trtr_metrics"]
    hparams_hash = _utility_hash_payload(hparams)
    if trtr_path.exists():
        payload = json.loads(trtr_path.read_text())
        if payload.get("hparams_hash") == hparams_hash:
            return payload
        if model_family != "urbandiff":
            raise ValueError(
                f"Cached TRTR hparams hash mismatch for {city}/{service}/split_{split_id}: "
                f"cached={payload.get('hparams_hash')} current={hparams_hash}. "
                "Run the UrbanDiff utility phase first to rebuild TRTR."
            )
        print(
            f"[UTILITY] recomputing TRTR due to hparams hash mismatch city={city} service={service} split_id={split_id} "
            f"cached_hash={payload.get('hparams_hash')} current_hash={hparams_hash}",
            flush=True,
        )

    if model_family != "urbandiff":
        raise FileNotFoundError(f"TRTR cache not found for {city}/{service}/split_{split_id}: {trtr_path}")

    real_train = _utility_filter_cells(real, train_cells)
    real_test = _utility_filter_cells(real, test_cells)
    if real_train.empty or real_test.empty:
        raise ValueError(
            f"Empty TRTR train/test frame for city={city} service={service}: "
            f"train_rows={len(real_train)} test_rows={len(real_test)}"
        )
    print(
        f"[UTILITY] computing TRTR city={city} service={service} "
        f"train_rows={len(real_train)} test_rows={len(real_test)}",
        flush=True,
    )
    metrics = seq2seq_forecast_from_dataframes(
        df_train_source=real_train,
        df_test_source=real_test,
        service=service,
        config=config,
        random_state=int(split_seed),
        device=None,
        progress=progress,
        train_label="real_train",
        test_label="real_test",
    )
    payload = {
        "city": city,
        "service": service,
        "split_id": int(split_id),
        "utility_split_seed": int(split_seed),
        "hparams": hparams,
        "hparams_hash": hparams_hash,
        "test_mse": float(metrics["test_mse"]),
        "test_rmse": float(metrics["test_rmse"]),
        "n_train": float(metrics["n_train"]),
        "n_val": float(metrics["n_val"]),
        "n_test": float(metrics["n_test"]),
        "best_val_mse": float(metrics.get("best_val_mse", float("nan"))),
        "best_epoch": float(metrics.get("best_epoch", float("nan"))),
    }
    trtr_path.parent.mkdir(parents=True, exist_ok=True)
    trtr_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def evaluate_utility_metrics_from_parquets(
    *,
    real_root: str | Path,
    gen_run_dir: str | Path,
    city: str,
    seed: int,
    split_id: int,
    model_family: str,
    utility_cache_root: str | Path,
    metrics_config: Optional[Dict[str, Any]] = None,
    results_dir: str | Path,
    run_id: Optional[str] = None,
    source_run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate the TSTR/TRTR utility ratio reported in the paper."""
    total_started_at = time.perf_counter()
    cfg = dict(CONFIG.get("metrics_config", {}))
    if metrics_config:
        cfg.update(metrics_config)

    model_family = str(model_family).strip().lower()
    if model_family not in {"appshot", "urbandiff", "opendiff"}:
        raise ValueError(f"Unknown model_family={model_family!r}")

    real_root = Path(real_root)
    gen_run_dir = Path(gen_run_dir)
    services = _services_in_run(gen_run_dir, city)
    if not services:
        raise FileNotFoundError(f"No generated service parquet found in {gen_run_dir} for city={city!r}")

    split_seed = int(cfg.get("utility_split_seed", 42))
    train_fraction = float(cfg.get("utility_train_cell_fraction", 0.8))
    train_cell_cap = cfg.get("utility_train_cells", 2000)
    test_cell_cap = cfg.get("utility_test_cells", 1000)
    train_cell_cap = None if train_cell_cap is None else int(train_cell_cap)
    test_cell_cap = None if test_cell_cap is None else int(test_cell_cap)
    missing_threshold = float(cfg.get("utility_missing_cell_threshold", 0.01))
    tcfg = _utility_tstr_config(cfg)
    hparams = _utility_hparams(cfg, split_id=int(split_id), split_seed=split_seed)

    shared_cache_paths = _utility_shared_cache_paths(utility_cache_root, split_id=int(split_id), city=city)
    support_cells, train_cells, test_cells, shared_metadata = _build_or_load_utility_shared_support(
        real_root=real_root,
        gen_run_dir=gen_run_dir,
        city=city,
        services=services,
        cache_paths=shared_cache_paths,
        split_id=int(split_id),
        split_seed=split_seed,
        train_fraction=train_fraction,
        train_cell_cap=train_cell_cap,
        test_cell_cap=test_cell_cap,
        hparams=hparams,
        model_family=model_family,
    )
    print(
        f"[UTILITY] shared cells city={city} split_id={split_id} "
        f"support={len(support_cells)} train={len(train_cells)} test={len(test_cells)} "
        f"cache={shared_cache_paths['base']}",
        flush=True,
    )

    tables_dir = Path(results_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    timings: Dict[str, float] = {}

    for service in tqdm(services, desc="Utility services", leave=False, ncols=100):
        service_started_at = time.perf_counter()
        print(f"[UTILITY] loading city={city} service={service} model_family={model_family}", flush=True)
        real = _read_service_parquet(real_root, city, service)
        generated = _read_service_parquet(gen_run_dir, city, service)
        cache_paths = _utility_cache_paths(utility_cache_root, split_id=int(split_id), city=city, service=service)

        trtr_metrics = _load_or_compute_trtr_metrics(
            real=real,
            train_cells=train_cells,
            test_cells=test_cells,
            cache_paths=cache_paths,
            city=city,
            service=service,
            split_id=int(split_id),
            split_seed=split_seed,
            config=tcfg,
            hparams=hparams,
            model_family=model_family,
            progress=True,
        )

        gen_train_cells = _utility_cells(generated).merge(train_cells, on=["row", "col"], how="inner")
        missing_fraction = 1.0 - (float(len(gen_train_cells)) / float(len(train_cells)) if len(train_cells) else 0.0)
        if missing_fraction > missing_threshold:
            raise ValueError(
                f"Generated support coverage too low for {model_family} city={city} service={service}: "
                f"missing_train_cell_fraction={missing_fraction:.6f} threshold={missing_threshold:.6f} "
                f"present={len(gen_train_cells)} expected={len(train_cells)}"
            )

        generated_train = _utility_filter_cells(generated, train_cells)
        real_test = _utility_filter_cells(real, test_cells)
        if generated_train.empty or real_test.empty:
            raise ValueError(
                f"Empty TSTR train/test frame for city={city} service={service}: "
                f"generated_train_rows={len(generated_train)} real_test_rows={len(real_test)}"
            )
        print(
            f"[UTILITY] computing TSTR city={city} service={service} "
            f"train_rows={len(generated_train)} test_rows={len(real_test)} "
            f"missing_train_cell_fraction={missing_fraction:.6f}",
            flush=True,
        )
        tstr_metrics = seq2seq_forecast_from_dataframes(
            df_train_source=generated_train,
            df_test_source=real_test,
            service=service,
            config=tcfg,
            random_state=int(seed),
            device=None,
            progress=True,
            train_label=f"{model_family}_generated_train",
            test_label="real_test",
        )

        trtr_rmse = float(trtr_metrics["test_rmse"])
        tstr_rmse = float(tstr_metrics["test_rmse"])
        utility_ratio = float(tstr_rmse / trtr_rmse) if np.isfinite(trtr_rmse) and trtr_rmse != 0.0 else float("nan")
        row = {
            "run_id": run_id or "",
            "source_run_id": source_run_id or "",
            "model_family": model_family,
            "split_id": int(split_id),
            "city": city,
            "service": service,
            "tstr_test_mse": float(tstr_metrics["test_mse"]),
            "tstr_test_rmse": tstr_rmse,
            "trtr_test_mse": float(trtr_metrics["test_mse"]),
            "trtr_test_rmse": trtr_rmse,
            "utility_ratio": utility_ratio,
            "utility_gap": float(tstr_rmse - trtr_rmse) if np.isfinite(tstr_rmse) and np.isfinite(trtr_rmse) else float("nan"),
            "n_support_cells": int(len(support_cells)),
            "n_train_cells": int(len(train_cells)),
            "n_test_cells": int(len(test_cells)),
            "n_tstr_train_series": int(round(float(tstr_metrics["n_train"]) + float(tstr_metrics.get("n_val", 0.0)))),
            "n_trtr_train_series": int(round(float(trtr_metrics["n_train"]) + float(trtr_metrics.get("n_val", 0.0)))),
            "n_test_series": int(round(float(tstr_metrics["n_test"]))),
            "support_cache_path": str(shared_cache_paths["base"]),
            "trtr_cache_path": str(cache_paths["trtr_metrics"]),
            "generated_train_cell_missing_fraction": float(missing_fraction),
        }
        rows.append(row)
        timings[f"utility_{service}_sec"] = float(time.perf_counter() - service_started_at)
        del real, generated, generated_train, real_test
        gc.collect()

    table_path = tables_dir / "utility_tstr_trtr.csv"
    _write_table(table_path, rows, ["service"])
    timings["utility_sec"] = float(sum(value for key, value in timings.items() if key.startswith("utility_")))
    timings["total_sec"] = float(time.perf_counter() - total_started_at)
    _log_timing("test/utility_tstr_trtr", timings["total_sec"])

    summary = {
        "utility_ratio": _mean_of(rows, "utility_ratio"),
        "utility_gap": _mean_of(rows, "utility_gap"),
        "tstr_test_rmse": _mean_of(rows, "tstr_test_rmse"),
        "trtr_test_rmse": _mean_of(rows, "trtr_test_rmse"),
        "tstr_test_mse": _mean_of(rows, "tstr_test_mse"),
        "trtr_test_mse": _mean_of(rows, "trtr_test_mse"),
        "n_services": int(len(services)),
    }
    return {
        "summary": summary,
        "plot_paths": [],
        "timings": timings,
        "tables": {"utility_tstr_trtr": str(table_path)},
    }

def evaluate_autocorr_metrics_from_parquets(
    *,
    real_root: str | Path,
    gen_run_dir: str | Path,
    city: str,
    seed: int,
    metrics_config: Optional[Dict[str, Any]] = None,
    results_dir: str | Path,
) -> Dict[str, Any]:
    total_started_at = time.perf_counter()
    cfg = dict(CONFIG.get("metrics_config", {}))
    if metrics_config:
        cfg.update(metrics_config)

    real_root = Path(real_root)
    gen_run_dir = Path(gen_run_dir)
    services = _services_in_run(gen_run_dir, city)
    if not services:
        raise FileNotFoundError(f"No generated service parquet found in {gen_run_dir} for city={city!r}")

    tables_dir = Path(results_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    autocorr_rows: List[Dict[str, Any]] = []
    autocorr_value_rows: List[Dict[str, Any]] = []

    started_at = time.perf_counter()
    for service in services:
        print(f"[TEST METRICS] computing autocorrelation-only metrics service={service}", flush=True)
        frames = {
            service: {
                "real": _read_service_parquet(real_root, city, service),
                "generated": _read_service_parquet(gen_run_dir, city, service),
            }
        }
        service_rows, service_value_rows = _autocorrelation_rows(
            frames,
            sample_seed=int(cfg.get("autocorr_sample_seed", 42)),
            n_samples=int(cfg.get("autocorr_n_samples", 10000)),
        )
        autocorr_rows.extend(service_rows)
        autocorr_value_rows.extend(service_value_rows)
        del frames
        gc.collect()

    timings = {
        "autocorrelation_sec": float(time.perf_counter() - started_at),
        "total_sec": float(time.perf_counter() - total_started_at),
    }
    _log_timing("test/autocorrelation", timings["autocorrelation_sec"])
    _log_timing("test/total_autocorrelation_metrics", timings["total_sec"])

    print(f"[TEST METRICS] autocorr rows={len(autocorr_rows)}", flush=True)
    print(f"[TEST METRICS] autocorr value rows={len(autocorr_value_rows)}", flush=True)
    print(f"[TEST METRICS] writing autocorrelation tables to {tables_dir}", flush=True)
    _write_table(tables_dir / "autocorr_wd.csv", autocorr_rows, ["service"])
    _write_table(tables_dir / "autocorr_values.csv", autocorr_value_rows, ["service", "source", "hop", "date", "row", "col"])

    summary = {
        "autocorr_wd_hop1": _mean_of(autocorr_rows, "autocorr_wd_hop1"),
        "autocorr_wd_hop2": _mean_of(autocorr_rows, "autocorr_wd_hop2"),
        "n_services": int(len(services)),
    }

    return {
        "summary": summary,
        "plot_paths": [],
        "timings": timings,
        "tables": {
            "autocorr_wd": str(tables_dir / "autocorr_wd.csv"),
            "autocorr_values": str(tables_dir / "autocorr_values.csv"),
        },
    }


def evaluate_test_plots_from_parquets(
    *,
    real_root: str | Path,
    gen_run_dir: str | Path,
    city: str,
    seed: int,
    metrics_config: Optional[Dict[str, Any]] = None,
    results_dir: str | Path,
    plot_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    total_started_at = time.perf_counter()
    cfg = dict(CONFIG.get("metrics_config", {}))
    if metrics_config:
        cfg.update(metrics_config)

    real_root = Path(real_root)
    gen_run_dir = Path(gen_run_dir)
    plot_root = Path(plot_dir) if plot_dir is not None else Path(results_dir) / "plots" / "test"

    print(f"[TEST PLOTS] scanning generated parquet services city={city}", flush=True)
    services = _services_in_run(gen_run_dir, city)
    if not services:
        raise FileNotFoundError(f"No generated service parquet found in {gen_run_dir} for city={city!r}")
    print(f"[TEST PLOTS] services={services}", flush=True)

    plot_paths: List[str] = []
    plotting_sec = 0.0
    for service in services:
        print(f"[TEST PLOTS] loading parquet frames city={city} service={service}", flush=True)
        frames = {
            service: {
                "real": _read_service_parquet(real_root, city, service),
                "generated": _read_service_parquet(gen_run_dir, city, service),
            }
        }
        print(f"[TEST PLOTS] plotting service={service} to {plot_root}", flush=True)
        started_at = time.perf_counter()
        before_count = len(plot_paths)
        plot_paths.extend(_plot_final_timeseries(frames, plot_root / "timeseries", int(cfg.get("test_plot_n_cells", 10)), int(seed)))
        plot_paths.extend(_plot_final_heatmaps(frames, city, plot_root / "heatmaps", int(cfg.get("test_n_heatmaps_per_split", 10)), int(seed)))
        elapsed = time.perf_counter() - started_at
        plotting_sec += elapsed
        _log_timing("test/plotting", elapsed)
        print(f"[TEST PLOTS] wrote {len(plot_paths) - before_count} plot files for service={service}", flush=True)
        del frames
        gc.collect()

    timings = {
        "plotting_sec": float(plotting_sec),
        "total_sec": float(time.perf_counter() - total_started_at),
    }
    _log_timing("test/total_plots", timings["total_sec"])
    print(f"[TEST PLOTS] wrote {len(plot_paths)} plot files", flush=True)
    return {
        "summary": {},
        "plot_paths": sorted(plot_paths),
        "timings": timings,
        "tables": {},
    }


def evaluate_test_from_parquets(
    *,
    real_root: str | Path,
    gen_run_dir: str | Path,
    city: str,
    seed: int,
    metrics_config: Optional[Dict[str, Any]] = None,
    results_dir: str | Path,
    plot_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    total_started_at = time.perf_counter()
    timings: Dict[str, float] = {}

    def finish_timing(key: str, label: str, started_at: float) -> None:
        elapsed = time.perf_counter() - started_at
        timings[key] = float(elapsed)
        _log_timing(label, elapsed)

    cfg = dict(CONFIG.get("metrics_config", {}))
    if metrics_config:
        cfg.update(metrics_config)
    ts2vec_enabled = bool(cfg.get("ts2vec_fid_enabled", True))
    if ts2vec_enabled:
        # Fail before the expensive metrics if the pre-trained C-FID encoders are missing.
        ts2vec_cfg = _ts2vec_config(cfg)
        for encoder_dir in (ts2vec_cfg["cell_encoder_dir"], ts2vec_cfg["pooled_encoder_dir"]):
            if encoder_dir:
                load_ts2vec_encoder(encoder_dir, device=ts2vec_cfg["device"])

    real_root = Path(real_root)
    gen_run_dir = Path(gen_run_dir)
    print(f"[TEST METRICS] scanning generated parquet services city={city}", flush=True)
    services = _services_in_run(gen_run_dir, city)
    if not services:
        raise FileNotFoundError(f"No generated service parquet found in {gen_run_dir} for city={city!r}")
    print(f"[TEST METRICS] services={services}", flush=True)
    tables_dir = Path(results_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    plot_paths: List[str] = []
    core_rows: List[Dict[str, Any]] = []
    rmse_rows: List[Dict[str, Any]] = []
    nemd_rows: List[Dict[str, Any]] = []
    image_rows: List[Dict[str, Any]] = []
    ts2vec_cell_rows: List[Dict[str, Any]] = []
    ts2vec_pooled_rows: List[Dict[str, Any]] = []
    autocorr_rows: List[Dict[str, Any]] = []
    autocorr_value_rows: List[Dict[str, Any]] = []
    tstr_rows: List[Dict[str, Any]] = []
    timesteps = [t for t in cfg.get("nemd_timesteps", ["t00", "t24", "t48", "t72"]) if t in T_COLS]

    def add_elapsed(key: str, label: str, started_at: float) -> float:
        elapsed = time.perf_counter() - started_at
        timings[key] = float(timings.get(key, 0.0) + elapsed)
        _log_timing(label, elapsed)
        return elapsed

    def add_nested_timings(service_timings: Dict[str, float]) -> None:
        for key, value in service_timings.items():
            timings[key] = float(timings.get(key, 0.0) + float(value))

    for service in services:
        print(f"[TEST METRICS] loading parquet frames city={city} service={service}", flush=True)
        load_started_at = time.perf_counter()
        frames = {
            service: {
                "real": _read_service_parquet(real_root, city, service),
                "generated": _read_service_parquet(gen_run_dir, city, service),
            }
        }
        add_elapsed("load_parquet_frames_sec", "test/load_parquet_frames", load_started_at)

        if plot_dir is not None:
            print(f"[TEST METRICS] plotting service={service} to {plot_dir}", flush=True)
            step_started_at = time.perf_counter()
            plot_root = Path(plot_dir)
            before_count = len(plot_paths)
            plot_paths.extend(_plot_final_timeseries(frames, plot_root / "timeseries", int(cfg.get("test_plot_n_cells", 10)), int(seed)))
            plot_paths.extend(_plot_final_heatmaps(frames, city, plot_root / "heatmaps", int(cfg.get("test_n_heatmaps_per_split", 10)), int(seed)))
            add_elapsed("plotting_sec", "test/plotting", step_started_at)
            print(f"[TEST METRICS] wrote {len(plot_paths) - before_count} plot files for service={service}", flush=True)

        print(f"[TEST METRICS] computing distribution metrics service={service}", flush=True)
        step_started_at = time.perf_counter()
        service_timings: Dict[str, float] = {}
        service_core_rows = _distribution_metric_rows(
            frames,
            seed=int(seed),
            max_cells=int(cfg.get("n_cells_eval", 10000)),
            dtw_window=int(cfg.get("dtw_window", 2)),
            psd_remove_dc=bool(cfg.get("psd_remove_dc", True)),
            group_by_weekend=bool(cfg.get("group_by_weekend", False)),
            timing_sink=service_timings,
        )
        core_rows.extend(service_core_rows)
        add_nested_timings(service_timings)
        add_elapsed("distribution_metrics_sec", "test/distribution_metrics", step_started_at)
        print(f"[TEST METRICS] distribution rows service={service} rows={len(service_core_rows)} total={len(core_rows)}", flush=True)

        if ts2vec_enabled:
            print(f"[TEST METRICS] computing Context-FID (TS2Vec) service={service}", flush=True)
            step_started_at = time.perf_counter()
            service_timings = {}
            service_cell_rows, service_pooled_rows = _ts2vec_metric_rows(
                frames,
                seed=int(seed),
                max_cells=int(cfg.get("n_cells_eval", 10000)),
                group_by_weekend=bool(cfg.get("group_by_weekend", False)),
                ts2vec_config=cfg,
                timing_sink=service_timings,
            )
            ts2vec_cell_rows.extend(service_cell_rows)
            ts2vec_pooled_rows.extend(service_pooled_rows)
            add_nested_timings(service_timings)
            add_elapsed("ts2vec_metrics_sec", "test/ts2vec_metrics", step_started_at)
            print(
                f"[TEST METRICS] Context-FID rows service={service} cells={len(service_cell_rows)} pooled={len(service_pooled_rows)}",
                flush=True,
            )

        print(f"[TEST METRICS] computing paired RMSE diagnostic service={service}", flush=True)
        step_started_at = time.perf_counter()
        service_rmse_rows = _paired_parquet_rmse_rows(frames)
        rmse_rows.extend(service_rmse_rows)
        add_elapsed("rmse_paired_sec", "test/rmse_paired", step_started_at)
        print(f"[TEST METRICS] paired RMSE rows service={service} rows={len(service_rmse_rows)} total={len(rmse_rows)}", flush=True)

        print(f"[TEST METRICS] computing spatial metrics service={service}", flush=True)
        step_started_at = time.perf_counter()
        service_timings = {}
        service_nemd_rows, service_image_rows = _spatial_metric_rows(
            frames,
            city=city,
            seed=int(seed),
            n_cells_nemd=int(cfg.get("n_cells_nemd", 200)),
            n_pairs=int(cfg.get("nemd_n_pairs", 20)),
            timesteps=timesteps,
            group_by_weekend=bool(cfg.get("group_by_weekend", False)),
            timing_sink=service_timings,
        )
        nemd_rows.extend(service_nemd_rows)
        image_rows.extend(service_image_rows)
        add_nested_timings(service_timings)
        add_elapsed("spatial_metrics_sec", "test/spatial_metrics", step_started_at)
        print(
            f"[TEST METRICS] NEMD rows service={service} rows={len(service_nemd_rows)} total={len(nemd_rows)} "
            f"SSIM/PSNR rows service={service} rows={len(service_image_rows)} total={len(image_rows)}",
            flush=True,
        )

        if bool(cfg.get("autocorr_enabled", True)):
            print(f"[TEST METRICS] computing autocorrelation metrics service={service}", flush=True)
            step_started_at = time.perf_counter()
            service_autocorr_rows, service_autocorr_value_rows = _autocorrelation_rows(
                frames,
                sample_seed=int(cfg.get("autocorr_sample_seed", 42)),
                n_samples=int(cfg.get("autocorr_n_samples", 10000)),
            )
            autocorr_rows.extend(service_autocorr_rows)
            autocorr_value_rows.extend(service_autocorr_value_rows)
            add_elapsed("autocorrelation_sec", "test/autocorrelation", step_started_at)
            print(f"[TEST METRICS] autocorr rows service={service} rows={len(service_autocorr_rows)} total={len(autocorr_rows)}", flush=True)

        if bool(cfg.get("tstr_enabled", True)):
            print(f"[TEST METRICS] computing TSTR service={service}", flush=True)
            step_started_at = time.perf_counter()
            pair = frames[service]
            real = pair["real"]
            generated = pair["generated"]
            common_cells = real[["row", "col"]].drop_duplicates().merge(
                generated[["row", "col"]].drop_duplicates(), on=["row", "col"], how="inner"
            )
            real = real.merge(common_cells, on=["row", "col"], how="inner")
            generated = generated.merge(common_cells, on=["row", "col"], how="inner")
            if bool(cfg.get("group_by_weekend", False)):
                tstr_splits = [
                    (real[real["is_weekend"] == is_weekend], generated[generated["is_weekend"] == is_weekend], label)
                    for is_weekend, label in ((False, "weekday"), (True, "weekend"))
                ]
            else:
                tstr_splits = [(real, generated, "all")]
            for real_part, gen_part, label in tstr_splits:
                if real_part.empty or gen_part.empty:
                    continue
                print(
                    f"[TEST METRICS] TSTR service={service} split={label} "
                    f"gen_rows={len(gen_part)} real_rows={len(real_part)}",
                    flush=True,
                )
                tcfg = TSTRConfig(
                    in_len=int(cfg.get("tstr_in_len", 12)),
                    out_len=int(cfg.get("tstr_out_len", 84)),
                    hidden_size=int(cfg.get("tstr_hidden_size", 64)),
                    num_layers=int(cfg.get("tstr_num_layers", 3)),
                    teacher_forcing_ratio=float(cfg.get("tstr_teacher_forcing_ratio", 0.5)),
                    lr=float(cfg.get("tstr_lr", 1e-3)),
                    batch_size=int(cfg.get("tstr_batch_size", 256)),
                    max_epochs=int(cfg.get("tstr_max_epochs", 20)),
                    patience=int(cfg.get("tstr_patience", 5)),
                    min_delta=float(cfg.get("tstr_min_delta", 0.0)),
                    train_samples=cfg.get("tstr_train_samples", None),
                    test_samples=cfg.get("tstr_test_samples", None),
                    val_fraction=float(cfg.get("tstr_val_fraction", 0.1)),
                )
                metrics = tstr_seq2seq_from_dataframes(
                    df_generated=gen_part,
                    df_real=real_part,
                    service=service,
                    config=tcfg,
                    random_state=int(seed),
                    device=None,
                    progress=True,
                )
                tstr_rows.append({"city": city, "service": service, "weekday_weekend": label, **metrics})
            add_elapsed("tstr_sec", "test/tstr", step_started_at)
            print(f"[TEST METRICS] TSTR rows total={len(tstr_rows)}", flush=True)

        del frames
        gc.collect()

    for key, label in (
        ("euclidean_profile_sec", "test/euclidean_profile_metrics"),
        ("crps_sec", "test/crps"),
        ("jsd_sec", "test/jsd"),
        ("dtw_sec", "test/dtw"),
        ("psd_sec", "test/psd"),
        ("ts2vec_fid_sec", "test/ts2vec_fid"),
        ("nemd_sec", "test/nemd"),
        ("ssim_psnr_sec", "test/ssim_psnr"),
    ):
        if key in timings:
            _log_timing(label, timings[key])
    print(f"[TEST METRICS] wrote {len(plot_paths)} plot files", flush=True)
    print(f"[TEST METRICS] distribution rows={len(core_rows)}", flush=True)
    print(f"[TEST METRICS] Context-FID cell rows={len(ts2vec_cell_rows)} pooled rows={len(ts2vec_pooled_rows)}", flush=True)
    print(f"[TEST METRICS] paired RMSE rows={len(rmse_rows)}", flush=True)
    print(f"[TEST METRICS] NEMD rows={len(nemd_rows)} SSIM/PSNR rows={len(image_rows)}", flush=True)
    print(f"[TEST METRICS] autocorr rows={len(autocorr_rows)}", flush=True)
    print(f"[TEST METRICS] autocorr value rows={len(autocorr_value_rows)}", flush=True)
    print(f"[TEST METRICS] TSTR rows={len(tstr_rows)}", flush=True)

    print(f"[TEST METRICS] writing tables to {tables_dir}", flush=True)
    _write_table(tables_dir / "distribution_metrics.csv", core_rows, ["service", "weekday_weekend", "city", "row", "col"])
    if ts2vec_enabled:
        _write_table(tables_dir / "ts2vec_fid_cells.csv", ts2vec_cell_rows, ["service", "weekday_weekend", "city", "row", "col"])
        _write_table(tables_dir / "ts2vec_fid_pooled.csv", ts2vec_pooled_rows, ["service", "weekday_weekend", "city"])
    _write_table(tables_dir / "rmse_paired.csv", rmse_rows, ["service", "city", "date", "row", "col"])
    _write_table(tables_dir / "nemd.csv", nemd_rows, ["service", "weekday_weekend", "timestep"])
    _write_table(tables_dir / "ssim_psnr.csv", image_rows, ["service", "weekday_weekend", "timestep"])
    _write_table(tables_dir / "autocorr_wd.csv", autocorr_rows, ["service"])
    _write_table(tables_dir / "autocorr_values.csv", autocorr_value_rows, ["service", "source", "hop", "date", "row", "col"])
    _write_table(tables_dir / "tstr.csv", tstr_rows, ["service", "weekday_weekend"])

    summary = {
        "rmse": _mean_of(core_rows, "rmse_pairwise_mean"),
        "rmse_pairwise_mean": _mean_of(core_rows, "rmse_pairwise_mean"),
        "rmse_min_gen_to_real": _mean_of(core_rows, "rmse_min_gen_to_real"),
        "rmse_min_real_to_gen": _mean_of(core_rows, "rmse_min_real_to_gen"),
        "rmse_wasserstein": _mean_of(core_rows, "rmse_wasserstein"),
        "rmse_paired": _mean_of(rmse_rows, "rmse"),
        "crps_forward": _mean_of(core_rows, "crps_forward"),
        "crps_reverse": _mean_of(core_rows, "crps_reverse"),
        "wasserstein_multivariate": _mean_of(core_rows, "wasserstein_multivariate"),
        "energy": _mean_of(core_rows, "energy"),
        "mmd_rbf_sigma1": _mean_of(core_rows, "mmd_rbf_sigma1"),
        "jsd_pairwise_mean": _mean_of(core_rows, "jsd_pairwise_mean"),
        "jsd_min_gen_to_real": _mean_of(core_rows, "jsd_min_gen_to_real"),
        "jsd_min_real_to_gen": _mean_of(core_rows, "jsd_min_real_to_gen"),
        "jsd_wasserstein": _mean_of(core_rows, "jsd_wasserstein"),
        "dtw_pairwise_mean": _mean_of(core_rows, "dtw_pairwise_mean"),
        "dtw_min_gen_to_real": _mean_of(core_rows, "dtw_min_gen_to_real"),
        "dtw_min_real_to_gen": _mean_of(core_rows, "dtw_min_real_to_gen"),
        "dtw_wasserstein": _mean_of(core_rows, "dtw_wasserstein"),
        "dtw_min_gen_to_real_q05": _mean_of(core_rows, "dtw_min_gen_to_real_q05"),
        "dtw_min_gen_to_real_q25": _mean_of(core_rows, "dtw_min_gen_to_real_q25"),
        "dtw_min_gen_to_real_q50": _mean_of(core_rows, "dtw_min_gen_to_real_q50"),
        "dtw_min_gen_to_real_q75": _mean_of(core_rows, "dtw_min_gen_to_real_q75"),
        "dtw_min_gen_to_real_q95": _mean_of(core_rows, "dtw_min_gen_to_real_q95"),
        "dtw_min_real_to_gen_q05": _mean_of(core_rows, "dtw_min_real_to_gen_q05"),
        "dtw_min_real_to_gen_q25": _mean_of(core_rows, "dtw_min_real_to_gen_q25"),
        "dtw_min_real_to_gen_q50": _mean_of(core_rows, "dtw_min_real_to_gen_q50"),
        "dtw_min_real_to_gen_q75": _mean_of(core_rows, "dtw_min_real_to_gen_q75"),
        "dtw_min_real_to_gen_q95": _mean_of(core_rows, "dtw_min_real_to_gen_q95"),
        "psd_pairwise_mean": _mean_of(core_rows, "psd_pairwise_mean"),
        "psd_wasserstein": _mean_of(core_rows, "psd_wasserstein"),
        **_ts2vec_summary(ts2vec_cell_rows, ts2vec_pooled_rows),
        "nemd_mean": _mean_of(nemd_rows, "nemd_mean"),
        "ssim_mean": _mean_of(image_rows, "ssim_mean"),
        "psnr_mean": _mean_of(image_rows, "psnr_mean"),
        "autocorr_wd_hop1": _mean_of(autocorr_rows, "autocorr_wd_hop1"),
        "autocorr_wd_hop2": _mean_of(autocorr_rows, "autocorr_wd_hop2"),
        "tstr_test_mse": _mean_of(tstr_rows, "test_mse"),
        "tstr_test_rmse": _mean_of(tstr_rows, "test_rmse"),
        "n_paired_rmse_series": int(len(rmse_rows)),
        "n_distribution_groups": int(len(core_rows)),
        "n_ts2vec_cell_groups": int(len(ts2vec_cell_rows)),
        "n_services": int(len(services)),
    }
    timings["total_sec"] = float(time.perf_counter() - total_started_at)
    _log_timing("test/total_metrics", timings["total_sec"])

    tables = {
        "rmse_paired": str(tables_dir / "rmse_paired.csv"),
        "distribution_metrics": str(tables_dir / "distribution_metrics.csv"),
        "nemd": str(tables_dir / "nemd.csv"),
        "ssim_psnr": str(tables_dir / "ssim_psnr.csv"),
        "autocorr_wd": str(tables_dir / "autocorr_wd.csv"),
        "autocorr_values": str(tables_dir / "autocorr_values.csv"),
        "tstr": str(tables_dir / "tstr.csv"),
    }
    if ts2vec_enabled:
        tables["ts2vec_fid_cells"] = str(tables_dir / "ts2vec_fid_cells.csv")
        tables["ts2vec_fid_pooled"] = str(tables_dir / "ts2vec_fid_pooled.csv")

    return {
        "summary": summary,
        "plot_paths": sorted(plot_paths),
        "timings": timings,
        "tables": tables,
    }


# ===== W&B reporting =====

def log_metrics_and_plots_to_wandb(
    *,
    wandb_module,
    stage: str,
    metrics_summary: Dict[str, Any],
    plot_paths: Optional[List[str]] = None,
    step: Optional[int] = None,
    max_images: int = 16,
) -> None:
    payload: Dict[str, Any] = {}
    for key, value in metrics_summary.items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            payload[f"{stage}_metrics/{key}"] = float(value)

    image_plot_paths = [
        Path(path_str)
        for path_str in sorted(plot_paths or [])
        if Path(path_str).suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    for path in image_plot_paths[: int(max_images)]:
        if path.exists():
            payload[f"{stage}_plots/{path.stem}"] = wandb_module.Image(str(path))

    if not payload:
        return
    if step is None:
        wandb_module.log(payload)
    else:
        wandb_module.log(payload, step=int(step))

    existing_plot_paths = [path for path in image_plot_paths if path.exists()]
    if existing_plot_paths:
        artifact = wandb_module.Artifact(f"{stage}_plots", type="image")
        for path in existing_plot_paths:
            artifact.add_file(str(path), name=f"{path.parent.name}/{path.name}")
        wandb_module.log_artifact(artifact)


def run_sampling_convergence_analysis(
    *,
    real_root: str | Path,
    gen_run_dir: str | Path,
    city: str,
    seed: int,
    out_dir: str | Path,
    metrics: Optional[str] = None,
    curve: str = "both",
    m_values: Optional[str] = None,
    n_values: Optional[str] = None,
    n_cells_for_m: Optional[int] = None,
    m_gen_for_n: Optional[int] = None,
    repeats_m: Optional[int] = None,
    repeats_n: Optional[int] = None,
    mmd_sigmas: Optional[str] = None,
    coverage_k: Optional[int] = None,
) -> Path:
    """Run the sampling-convergence script and return its output directory."""
    script = Path(__file__).resolve().parent / "scripts" / "analysis" / "metric_sampling_convergence.py"
    if not script.exists():
        raise FileNotFoundError(f"Sampling convergence script not found: {script}")

    out_dir = Path(out_dir)
    cmd = [
        sys.executable,
        str(script),
        "--real_root",
        str(real_root),
        "--gen_run_dir",
        str(gen_run_dir),
        "--city",
        str(city),
        "--seed",
        str(int(seed)),
        "--out_dir",
        str(out_dir),
        "--curve",
        str(curve),
    ]
    optional_args = {
        "--metrics": metrics,
        "--m_values": m_values,
        "--n_values": n_values,
        "--n_cells_for_m": n_cells_for_m,
        "--m_gen_for_n": m_gen_for_n,
        "--repeats_m": repeats_m,
        "--repeats_n": repeats_n,
        "--mmd_sigmas": mmd_sigmas,
        "--coverage_k": coverage_k,
    }
    for flag, value in optional_args.items():
        if value is not None and value != "":
            cmd.extend([flag, str(value)])

    print("[Sampling Convergence] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return out_dir


def log_sampling_convergence_to_wandb(
    *,
    wandb_module,
    out_dir: str | Path,
    stage: str = "sampling_convergence",
    max_images: int = 16,
) -> None:
    """Log sampling-convergence CSVs, plots, and per-metric mean curves to W&B."""
    out_dir = Path(out_dir)
    summary_path = out_dir / "sampling_convergence_summary.csv"
    raw_path = out_dir / "sampling_convergence_raw.csv"
    if not summary_path.exists():
        print(f"[Sampling Convergence] Summary CSV not found, skipping W&B log: {summary_path}", flush=True)
        return

    summary = pd.read_csv(summary_path)
    payload: Dict[str, Any] = {}
    payload[f"{stage}/summary"] = wandb_module.Table(dataframe=summary)
    if raw_path.exists():
        raw = pd.read_csv(raw_path)
        payload[f"{stage}/raw"] = wandb_module.Table(dataframe=raw)

    plot_paths = sorted((out_dir / "plots").glob("*.png"))
    for path in plot_paths[: int(max_images)]:
        payload[f"{stage}_plots/{path.stem}"] = wandb_module.Image(str(path))

    if hasattr(wandb_module, "define_metric"):
        for curve in ("m_gen", "n_cells"):
            step_metric = f"{stage}/{curve}/x"
            wandb_module.define_metric(step_metric)
            wandb_module.define_metric(f"{stage}/{curve}/*", step_metric=step_metric)

    for curve, x_col in (("m_gen", "m_gen"), ("n_cells", "n_cells")):
        curve_df = summary[summary["curve"].astype(str) == curve]
        if curve_df.empty:
            continue
        for metric in sorted(curve_df["metric"].dropna().astype(str).unique()):
            df = curve_df[curve_df["metric"].astype(str) == metric].sort_values(x_col)
            if df.empty:
                continue
            table = wandb_module.Table(
                dataframe=df[[x_col, "mean", "std", "ci_low", "ci_high", "n_repeats"]]
            )
            payload[f"{stage}_curves/{curve}/{metric}"] = wandb_module.plot.line(
                table,
                x_col,
                "mean",
                title=f"{curve}: {metric}",
            )

    if payload:
        wandb_module.log(payload)

    for curve, x_col in (("m_gen", "m_gen"), ("n_cells", "n_cells")):
        curve_df = summary[summary["curve"].astype(str) == curve]
        if curve_df.empty:
            continue
        for _, row in curve_df.sort_values(["metric", x_col]).iterrows():
            metric = str(row["metric"])
            wandb_module.log({
                f"{stage}/{curve}/x": int(row[x_col]),
                f"{stage}/{curve}/{metric}/mean": float(row["mean"]),
                f"{stage}/{curve}/{metric}/std": float(row["std"]),
                f"{stage}/{curve}/{metric}/ci_low": float(row["ci_low"]),
                f"{stage}/{curve}/{metric}/ci_high": float(row["ci_high"]),
            })

    artifact = wandb_module.Artifact(stage, type="sampling-convergence")
    for path in [summary_path, raw_path, out_dir / "sufficient_m_gen.csv", out_dir / "sufficient_n_cells.csv"]:
        if path.exists():
            artifact.add_file(str(path), name=path.name)
    for path in plot_paths:
        artifact.add_file(str(path), name=f"plots/{path.name}")
    wandb_module.log_artifact(artifact)
