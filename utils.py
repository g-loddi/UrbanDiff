import torch
import os
import json
import re
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import pickle
from collections import defaultdict
import logging
import math
from pathlib import Path
from skimage.measure import block_reduce
from torch.utils.data import DataLoader
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from tqdm import tqdm


#torchvision ema implementation
#https://github.com/pytorch/vision/blob/main/references/classification/utils.py#L159
class ExponentialMovingAverage(torch.optim.swa_utils.AveragedModel):
    """Maintains moving averages of model parameters using an exponential decay.
    ``ema_avg = decay * avg_model_param + (1 - decay) * model_param``
    `torch.optim.swa_utils.AveragedModel <https://pytorch.org/docs/stable/optim.html#custom-averaging-strategies>`_
    is used to compute the EMA.
    """

    def __init__(self, model, decay, device="cpu"):
        def ema_avg(avg_model_param, model_param, num_averaged):
            return decay * avg_model_param + (1 - decay) * model_param

        super().__init__(model, device, ema_avg, use_buffers=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def build_blend_mask(p: int, stride: int) -> np.ndarray:
    """
    Build the spatial weighting mask for overlapping patch aggregation.

    See Appendix B: Patch Blending Details.
    """
    p = int(p)
    stride = int(stride)
    if p <= 0:
        raise ValueError(f"p must be > 0, got {p}")
    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride}")

    o = int(p - stride)
    if o <= 0:
        w = np.ones(p, dtype=np.float32)
    elif o == 1:
        w = np.ones(p, dtype=np.float32)
        w[0] = 0.5
        w[-1] = 0.5
    else:
        w = np.ones(p, dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, o + 2, dtype=np.float32)[1:-1]
        w[:o] = ramp
        w[-o:] = ramp[::-1]

    return np.outer(w, w).astype(np.float32)


def init_generation_parquet_writers(output_dir, run_name, service_names, city_label, seed):
    """Prepare lazy parquet writers for generated service files."""
    full_output_dir = os.path.join(output_dir, run_name, "generated_data")
    os.makedirs(full_output_dir, exist_ok=True)

    writers = {}
    for service in service_names:
        filename = os.path.join(
            full_output_dir,
            f"{city_label}_{service}_seed{seed}_unmerged.parquet",
        )
        writers[service] = {"filename": filename, "writer": None}
    return full_output_dir, writers


def write_generated_batch_to_parquet(sample, metadata, service_names, shifted_dates, writers, base_mask, patch_size):
    """Append generated patches and keep their blending weights for later city-grid aggregation."""
    if isinstance(sample, torch.Tensor):
        sample = sample.detach().cpu()

    bsz, n_services, seq_len, height, width = sample.shape
    if height != int(patch_size) or width != int(patch_size):
        raise ValueError(
            f"Generated patch shape ({height},{width}) does not match patch_size={patch_size}."
        )

    mask_np = np.broadcast_to(base_mask, (bsz, height, width)).reshape(bsz * height * width)
    cities_list = metadata["city"]
    coords_tensor = metadata["coords"]

    for service_idx, service in enumerate(service_names):
        if service_idx >= n_services:
            raise ValueError(f"service index {service_idx} is out of bounds for generated sample with {n_services} services")

        this_service = sample[:, service_idx, :, :, :].permute(0, 2, 3, 1).reshape(bsz * height * width, seq_len)
        rows = []
        for i in range(this_service.shape[0]):
            parent_idx = i // (height * width)
            city = cities_list[parent_idx]
            date = shifted_dates[parent_idx]
            base_row = int(coords_tensor[parent_idx, 0])
            base_col = int(coords_tensor[parent_idx, 1])
            local_idx = i % (height * width)
            row_idx = local_idx // width
            col_idx = local_idx % width

            row = {
                "city": city,
                "date": date,
                "service": service,
                "row": base_row + row_idx,
                "col": base_col + col_idx,
                # Appendix B: mask stores the per-cell patch weight before normalization.
                "mask": float(mask_np[i]),
            }
            for t in range(seq_len):
                row[f"t{t:02d}"] = float(this_service[i, t])
            rows.append(row)

        df_batch = pd.DataFrame(rows)
        table = pa.Table.from_pandas(df_batch)
        entry = writers[service]
        if entry["writer"] is None:
            entry["writer"] = pq.ParquetWriter(entry["filename"], table.schema)
        entry["writer"].write_table(table)


def close_generation_parquet_writers(writers):
    """Close generated parquet writers and return the files they target."""
    for entry in writers.values():
        if entry["writer"] is not None:
            entry["writer"].close()
            print(f"Finished writing {entry['filename']}")
    return [entry["filename"] for entry in writers.values()]


def aggregate_parquets_by_service(output_dir: str, city_label: str, seed: int) -> list[str]:
    """Aggregate overlapping generated patches into one weighted city-grid parquet per service."""
    paths = sorted(
        p for p in Path(output_dir).glob("*.parquet") if "aggregated" not in p.name
    )
    if not paths:
        return []

    service_re = re.compile(
        rf"^{re.escape(city_label)}_(.+?)_seed{int(seed)}_unmerged\.parquet$"
    )
    by_service: dict[str, list[Path]] = {}
    for p in paths:
        m = service_re.match(p.name)
        if not m:
            continue
        svc = m.group(1)
        by_service.setdefault(svc, []).append(p)

    out_paths = []
    for service, svc_paths in by_service.items():
        schema_names = None
        dates = set()
        for p in svc_paths:
            try:
                pf = pq.ParquetFile(p)
            except Exception as exc:
                print(f"Skipping {p}: {exc}")
                continue
            if schema_names is None:
                schema_names = pf.schema.names
            if "date" not in pf.schema.names:
                print(f"No date column found in {p}; skipping aggregation.")
                dates = set()
                break
            for batch in pf.iter_batches(columns=["date"], batch_size=262144):
                dates.update(batch.column("date").to_pylist())

        if not dates or schema_names is None:
            continue

        if "mask" not in schema_names:
            print("No mask column found; skipping aggregation.")
            continue

        group_cols = ["city", "service", "date", "row", "col"]
        t_cols = sorted([c for c in schema_names if c.startswith("t")], key=lambda x: int(x[1:]))
        if not t_cols:
            print("No timestep columns found; skipping aggregation.")
            continue

        out_path = Path(output_dir) / f"{city_label}_{service}_seed{seed}.parquet"
        tmp_path = out_path.with_name(f"{out_path.stem}.tmp{out_path.suffix}")
        if tmp_path.exists():
            tmp_path.unlink()

        dataset = ds.dataset([str(p) for p in svc_paths], format="parquet")
        writer = None
        try:
            for date in tqdm(sorted(dates), desc=f"Aggregate {city_label}/{service}", ncols=100):
                table = dataset.to_table(
                    columns=group_cols + ["mask"] + t_cols,
                    filter=ds.field("date") == date,
                )
                if table.num_rows == 0:
                    continue

                df = table.to_pandas()
                # Appendix B: sum weighted predictions, then divide by accumulated weights.
                w = df["mask"].astype(float)
                df_w = df[t_cols].multiply(w, axis=0)
                sum_w = (
                    df.groupby(group_cols, as_index=False)["mask"]
                    .sum()
                    .rename(columns={"mask": "mask_sum"})
                )
                sum_ts = df[group_cols].join(df_w).groupby(group_cols, as_index=False)[t_cols].sum()
                df_agg = sum_ts.merge(sum_w, on=group_cols, how="left")
                for c in t_cols:
                    df_agg[c] = df_agg[c] / df_agg["mask_sum"].replace(0, np.nan)
                df_agg = df_agg.drop(columns=["mask_sum"])

                out_table = pa.Table.from_pandas(df_agg, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(tmp_path, out_table.schema)
                writer.write_table(out_table)

                del table, df, df_w, sum_w, sum_ts, df_agg, out_table
        finally:
            if writer is not None:
                writer.close()

        if writer is None:
            if tmp_path.exists():
                tmp_path.unlink()
            continue

        tmp_path.replace(out_path)
        out_paths.append(str(out_path))

        for p in svc_paths:
            try:
                p.unlink()
            except Exception as exc:
                print(f"Could not remove {p}: {exc}")

    return out_paths
