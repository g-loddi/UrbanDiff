"""NetMob multiservice Zarr dataset for OpenDiff training."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
try:
    import zarr
    from numcodecs import Blosc
except ImportError:  # pragma: no cover - exercised only in minimal help/import environments
    zarr = None
    Blosc = None
from torch.utils.data import BatchSampler, DataLoader, Dataset, get_worker_info
from tqdm import tqdm


T_COLS = [f"t{i:02d}" for i in range(96)]
EMB_COLS = [f"emb_{i:03d}" for i in range(128)]
SERVICES = ["Instagram", "WhatsApp", "Google_Maps", "YouTube"]
KEY_COLS = ["city", "date", "row", "col"]
CELL_KEY_COLS = ["city", "row", "col"]
DEFAULT_CHUNK_SIZE = 4096


def _require_zarr() -> None:
    if zarr is None or Blosc is None:
        raise RuntimeError("zarr and numcodecs are required to read or build OpenDiff dataset artifacts")


def open_zarr_v2_group(path: str | Path, *, mode: str):
    """Open a format-2 Zarr group with both Zarr 2.x and 3.x APIs."""
    _require_zarr()
    try:
        return zarr.open_group(str(path), mode=mode, zarr_format=2)
    except TypeError as exc:
        if "zarr_format" not in str(exc):
            raise
        return zarr.open_group(str(path), mode=mode, zarr_version=2)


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


def load_model_config(config_path: str | Path) -> dict[str, Any]:
    path = resolve_path(config_path, base=Path.cwd())
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def split_cities_from_config(config_path: str | Path, split_id: int) -> tuple[list[str], list[str], list[str]]:
    config = load_model_config(config_path)
    run_config = config["run_config"]
    split_cities = list(run_config["split_cities"])
    val_cities = list(run_config["val_cities"])
    if split_id < 0 or split_id >= len(split_cities):
        raise ValueError(f"split_id must be in [0, {len(split_cities) - 1}], got {split_id}")
    test_city = split_cities[split_id]
    train_cities = [city for city in split_cities if city != test_city]
    return train_cities, val_cities, [test_city]


def all_cities_from_config(config_path: str | Path) -> list[str]:
    config = load_model_config(config_path)
    run_config = config["run_config"]
    return list(dict.fromkeys(list(run_config["split_cities"]) + list(run_config["val_cities"])))


def _traffic_path(traffic_root: Path, city: str, service: str) -> Path:
    return traffic_root / f"{city}_{service}.parquet"


def _validate_parquet_columns(path: Path, *, service: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Traffic parquet not found: {path}")
    schema_cols = set(pq.ParquetFile(path).schema.names)
    required = set(KEY_COLS + ["service"] + T_COLS)
    missing = sorted(required.difference(schema_cols))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing[:8]}")
    service_values = pd.read_parquet(path, columns=["service"])["service"].dropna().astype(str).unique()
    if len(service_values) != 1 or service_values[0] != service:
        raise ValueError(f"{path} has service values {service_values.tolist()}, expected only {service!r}")


def _load_service_frame(traffic_root: Path, city: str, service: str) -> pd.DataFrame:
    path = _traffic_path(traffic_root, city, service)
    _validate_parquet_columns(path, service=service)
    frame = pd.read_parquet(path, columns=KEY_COLS + ["service"] + T_COLS)
    if frame.duplicated(KEY_COLS).any():
        dup = frame.loc[frame.duplicated(KEY_COLS), KEY_COLS].head(5)
        raise ValueError(f"Duplicate traffic keys in {path}: {dup.to_dict('records')}")
    frame = frame[KEY_COLS + T_COLS].copy()
    frame["city"] = frame["city"].astype(str)
    frame["date"] = frame["date"].astype(str)
    frame["row"] = frame["row"].astype(np.int64)
    frame["col"] = frame["col"].astype(np.int64)
    return frame.sort_values(KEY_COLS).reset_index(drop=True)


def _load_embeddings(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Embedding parquet not found: {path}")
    required_cols = CELL_KEY_COLS + EMB_COLS
    frame = pd.read_parquet(path, columns=required_cols)
    missing = sorted(set(required_cols).difference(frame.columns))
    if missing:
        raise ValueError(f"Embedding table is missing columns: {missing}")
    if frame.duplicated(CELL_KEY_COLS).any():
        dup = frame.loc[frame.duplicated(CELL_KEY_COLS), CELL_KEY_COLS].head(5)
        raise ValueError(f"Duplicate embedding keys: {dup.to_dict('records')}")
    frame = frame.copy()
    frame["city"] = frame["city"].astype(str)
    frame["row"] = frame["row"].astype(np.int64)
    frame["col"] = frame["col"].astype(np.int64)
    values = frame[EMB_COLS].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Embedding table contains NaN or inf values")
    frame[EMB_COLS] = values
    return frame


def _assert_same_keys(city: str, frames_by_service: dict[str, pd.DataFrame]) -> pd.DataFrame:
    base_service = SERVICES[0]
    base_keys = frames_by_service[base_service][KEY_COLS].reset_index(drop=True)
    base_index = pd.MultiIndex.from_frame(base_keys)
    for service in SERVICES[1:]:
        other_keys = frames_by_service[service][KEY_COLS].reset_index(drop=True)
        other_index = pd.MultiIndex.from_frame(other_keys)
        if not base_index.equals(other_index):
            missing_from_service = base_index.difference(other_index)
            extra_in_service = other_index.difference(base_index)
            detail = []
            if len(missing_from_service) > 0:
                detail.append(f"missing_from_{service}={list(missing_from_service[:3])}")
            if len(extra_in_service) > 0:
                detail.append(f"extra_in_{service}={list(extra_in_service[:3])}")
            raise ValueError(f"Traffic keys are not aligned for city={city}: " + "; ".join(detail))
    return base_keys


def _aligned_city_arrays(
    *,
    traffic_root: Path,
    embeddings: pd.DataFrame,
    city: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    frames_by_service = {service: _load_service_frame(traffic_root, city, service) for service in SERVICES}
    keys = _assert_same_keys(city, frames_by_service)
    n_rows = len(keys)
    traffic = np.empty((n_rows, len(SERVICES), len(T_COLS)), dtype=np.float32)
    for service_idx, service in enumerate(SERVICES):
        values = frames_by_service[service][T_COLS].to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(values).all():
            raise ValueError(f"Traffic contains NaN or inf values for city={city} service={service}")
        traffic[:, service_idx, :] = values

    emb_join = keys[CELL_KEY_COLS].merge(embeddings, on=CELL_KEY_COLS, how="left", validate="many_to_one")
    if emb_join[EMB_COLS].isna().any(axis=None):
        missing = emb_join.loc[emb_join[EMB_COLS].isna().any(axis=1), CELL_KEY_COLS].head(5)
        raise KeyError(f"Missing embeddings for city={city}; first={missing.to_dict('records')}")
    region_emb = emb_join[EMB_COLS].to_numpy(dtype=np.float32, copy=True)
    return keys, traffic, region_emb


def build_multiservice_zarr(
    *,
    traffic_root: str | Path,
    embedding_path: str | Path,
    model_config: str | Path,
    output: str | Path,
    seed: int = 1,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Path:
    """Build a strict, aligned multiservice OpenDiff Zarr store."""

    traffic_root = resolve_path(traffic_root, base=Path.cwd())
    embedding_path = resolve_path(embedding_path, base=Path.cwd())
    model_config = resolve_path(model_config, base=Path.cwd())
    output = Path(output)
    if not output.is_absolute():
        output = Path.cwd() / output
    chunk_size = int(chunk_size)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")

    cities = all_cities_from_config(model_config)
    embeddings = _load_embeddings(embedding_path)

    print(
        f"[build] validate cities={len(cities)} services={SERVICES} "
        f"traffic_root={traffic_root} embedding_path={embedding_path}",
        flush=True,
    )
    city_counts: dict[str, int] = {}
    for city in tqdm(cities, desc="Validate cities", ncols=100):
        frames_by_service = {service: _load_service_frame(traffic_root, city, service) for service in SERVICES}
        keys = _assert_same_keys(city, frames_by_service)
        emb_join = keys[CELL_KEY_COLS].merge(embeddings[CELL_KEY_COLS + EMB_COLS], on=CELL_KEY_COLS, how="left", validate="many_to_one")
        if emb_join[EMB_COLS].isna().any(axis=None):
            missing = emb_join.loc[emb_join[EMB_COLS].isna().any(axis=1), CELL_KEY_COLS].head(5)
            raise KeyError(f"Missing embeddings for city={city}; first={missing.to_dict('records')}")
        city_counts[city] = int(len(keys))
        tqdm.write(f"[validate] city={city} rows={city_counts[city]}")

    total_rows = int(sum(city_counts.values()))
    if total_rows <= 0:
        raise RuntimeError("No aligned traffic rows found.")

    print(f"[build] total_rows={total_rows} chunk_size={chunk_size} output={output}", flush=True)
    rng = np.random.default_rng(int(seed))
    output_positions = rng.permutation(total_rows)

    output.parent.mkdir(parents=True, exist_ok=True)
    root = open_zarr_v2_group(output, mode="w")
    compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    traffic_arr = root.create_dataset(
        "traffic",
        shape=(total_rows, len(SERVICES), len(T_COLS)),
        chunks=(chunk_size, len(SERVICES), len(T_COLS)),
        dtype="float32",
        compressor=compressor,
        overwrite=True,
    )
    emb_arr = root.create_dataset(
        "region_emb",
        shape=(total_rows, len(EMB_COLS)),
        chunks=(chunk_size, len(EMB_COLS)),
        dtype="float32",
        compressor=compressor,
        overwrite=True,
    )
    city_arr = root.create_dataset("city", shape=(total_rows,), chunks=(chunk_size,), dtype="U64", compressor=compressor, overwrite=True)
    date_arr = root.create_dataset("date", shape=(total_rows,), chunks=(chunk_size,), dtype="U16", compressor=compressor, overwrite=True)
    row_arr = root.create_dataset("row", shape=(total_rows,), chunks=(chunk_size,), dtype="int64", compressor=compressor, overwrite=True)
    col_arr = root.create_dataset("col", shape=(total_rows,), chunks=(chunk_size,), dtype="int64", compressor=compressor, overwrite=True)
    services_arr = root.create_dataset("services", shape=(len(SERVICES),), chunks=(len(SERVICES),), dtype="U32", overwrite=True)
    timepoints_arr = root.create_dataset("timepoints", shape=(len(T_COLS),), chunks=(len(T_COLS),), dtype="float32", overwrite=True)
    services_arr[:] = np.asarray(SERVICES, dtype="U32")
    timepoints_arr[:] = np.arange(len(T_COLS), dtype=np.float32)

    offset = 0
    for city in tqdm(cities, desc="Write cities", ncols=100):
        keys, traffic, region_emb = _aligned_city_arrays(traffic_root=traffic_root, embeddings=embeddings, city=city)
        n_rows = int(len(keys))
        tqdm.write(f"[write] city={city} rows={n_rows} offset={offset}")
        positions = output_positions[offset : offset + n_rows]
        order = np.argsort(positions)
        positions = positions[order]

        traffic_arr[positions] = traffic[order]
        emb_arr[positions] = region_emb[order]
        city_arr[positions] = keys["city"].to_numpy(dtype="U64", copy=True)[order]
        date_arr[positions] = keys["date"].to_numpy(dtype="U16", copy=True)[order]
        row_arr[positions] = keys["row"].to_numpy(dtype=np.int64, copy=True)[order]
        col_arr[positions] = keys["col"].to_numpy(dtype=np.int64, copy=True)[order]
        offset += n_rows

    print(f"[build] wrote arrays rows={total_rows}; finalizing attrs", flush=True)
    root.attrs.update(
        {
            "format_version": 1,
            "services": list(SERVICES),
            "alignment_key": "city,date,row,col",
            "chunk_size": int(chunk_size),
            "seed": int(seed),
            "source_traffic_root": str(traffic_root),
            "source_embedding_path": str(embedding_path),
            "source_model_config": str(model_config),
            "strict_missing_policy": "fail",
            "city_counts": city_counts,
            "total_rows": int(total_rows),
        }
    )
    return output


class NetMobZarrDataset(Dataset):
    """Read aligned multiservice OpenDiff samples from a canonical Zarr store."""

    def __init__(
        self,
        *,
        zarr_path: str | Path,
        cities: Iterable[str],
        max_rows_per_city: int | None = None,
    ) -> None:
        self.zarr_path = resolve_path(zarr_path, base=Path.cwd())
        if not self.zarr_path.exists():
            raise FileNotFoundError(f"Zarr store not found: {self.zarr_path}")

        _require_zarr()
        root = zarr.open_group(str(self.zarr_path), mode="r")
        self.services = [str(x) for x in np.asarray(root["services"][:]).tolist()]
        if self.services != SERVICES:
            raise ValueError(f"Expected services {SERVICES}, got {self.services}")
        self.timepoints = np.asarray(root["timepoints"][:], dtype=np.float32)
        self.chunk_size = int(root.attrs.get("chunk_size", root["traffic"].chunks[0]))
        self._shape = tuple(root["traffic"].shape)

        selected = set(str(city) for city in cities)
        city_values = np.asarray(root["city"][:]).astype(str)
        selected_indices: list[int] = []
        city_counts: dict[str, int] = {}
        for idx, city in enumerate(city_values):
            if city not in selected:
                continue
            if max_rows_per_city is not None and city_counts.get(city, 0) >= int(max_rows_per_city):
                continue
            selected_indices.append(int(idx))
            city_counts[city] = city_counts.get(city, 0) + 1
        if not selected_indices:
            raise RuntimeError(f"No Zarr rows found for cities={sorted(selected)}")

        self.cities = list(cities)
        self.city_counts = {str(city): int(count) for city, count in city_counts.items()}
        self.zarr_indices = np.asarray(selected_indices, dtype=np.int64)
        self._worker_state: dict[int, dict[str, Any]] = {}

    def __len__(self) -> int:
        return int(self.zarr_indices.shape[0])

    def _get_worker_id(self) -> int:
        info = get_worker_info()
        return -1 if info is None else int(info.id)

    def _get_worker_state(self) -> dict[str, Any]:
        worker_id = self._get_worker_id()
        state = self._worker_state.get(worker_id)
        if state is None:
            _require_zarr()
            root = zarr.open_group(str(self.zarr_path), mode="r")
            state = {
                "traffic": root["traffic"],
                "region_emb": root["region_emb"],
                "city": root["city"],
                "date": root["date"],
                "row": root["row"],
                "col": root["col"],
            }
            self._worker_state[worker_id] = state
        return state

    def chunk_id_for_dataset_pos(self, dataset_pos: int) -> int:
        zarr_idx = int(self.zarr_indices[int(dataset_pos)])
        return zarr_idx // self.chunk_size

    def _make_sample(
        self,
        *,
        dataset_pos: int,
        observed_data: np.ndarray,
        region_emb: np.ndarray,
        city: Any,
        date: Any,
        row: Any,
        col: Any,
    ) -> dict[str, Any]:
        return {
            "observed_data": np.asarray(observed_data, dtype=np.float32),
            "region_emb": np.asarray(region_emb, dtype=np.float32),
            "timepoints": self.timepoints,
            "idex_test": np.int64(dataset_pos),
            "metadata": {
                "city": str(city),
                "date": str(date),
                "row": np.int64(row),
                "col": np.int64(col),
                "services": tuple(self.services),
            },
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        idx = int(idx)
        zarr_idx = int(self.zarr_indices[idx])
        state = self._get_worker_state()
        return self._make_sample(
            dataset_pos=idx,
            observed_data=state["traffic"][zarr_idx],
            region_emb=state["region_emb"][zarr_idx],
            city=state["city"][zarr_idx],
            date=state["date"][zarr_idx],
            row=state["row"][zarr_idx],
            col=state["col"][zarr_idx],
        )

    def __getitems__(self, indices: Sequence[int]) -> list[dict[str, Any]]:
        dataset_positions = np.asarray(indices, dtype=np.int64)
        if dataset_positions.ndim != 1:
            raise ValueError("batched indices must be 1-D")
        if dataset_positions.size == 0:
            return []

        zarr_indices = self.zarr_indices[dataset_positions]
        order = np.argsort(zarr_indices, kind="stable")
        restore = np.empty_like(order)
        restore[order] = np.arange(order.shape[0])
        sorted_zarr_indices = zarr_indices[order]

        state = self._get_worker_state()
        traffic = np.asarray(state["traffic"].get_orthogonal_selection((sorted_zarr_indices, slice(None), slice(None))), dtype=np.float32)
        region_emb = np.asarray(state["region_emb"].get_orthogonal_selection((sorted_zarr_indices, slice(None))), dtype=np.float32)
        cities = np.asarray(state["city"].get_orthogonal_selection((sorted_zarr_indices,)))
        dates = np.asarray(state["date"].get_orthogonal_selection((sorted_zarr_indices,)))
        rows = np.asarray(state["row"].get_orthogonal_selection((sorted_zarr_indices,)))
        cols = np.asarray(state["col"].get_orthogonal_selection((sorted_zarr_indices,)))

        traffic = traffic[restore]
        region_emb = region_emb[restore]
        cities = cities[restore]
        dates = dates[restore]
        rows = rows[restore]
        cols = cols[restore]

        return [
            self._make_sample(
                dataset_pos=int(dataset_positions[i]),
                observed_data=traffic[i],
                region_emb=region_emb[i],
                city=cities[i],
                date=dates[i],
                row=rows[i],
                col=cols[i],
            )
            for i in range(dataset_positions.shape[0])
        ]


class ChunkAwareBatchSampler(BatchSampler):
    """Yield batches whose source Zarr rows belong to a single chunk."""

    def __init__(
        self,
        dataset: NetMobZarrDataset,
        *,
        batch_size: int,
        seed: int = 1,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        groups: dict[int, list[int]] = {}
        for dataset_pos, zarr_idx in enumerate(dataset.zarr_indices.tolist()):
            groups.setdefault(int(zarr_idx) // dataset.chunk_size, []).append(int(dataset_pos))
        self.groups = groups
        self.chunk_ids = sorted(groups)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        chunk_ids = list(self.chunk_ids)
        if self.shuffle:
            rng.shuffle(chunk_ids)
        for chunk_id in chunk_ids:
            indices = list(self.groups[chunk_id])
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch
        self.epoch += 1

    def __len__(self) -> int:
        total = 0
        for indices in self.groups.values():
            if self.drop_last:
                total += len(indices) // self.batch_size
            else:
                total += int(math.ceil(len(indices) / self.batch_size))
        return total


def get_dataloader(
    *,
    zarr_path: str | Path,
    split_id: int,
    config_path: str | Path = "../../configs/model_config.json",
    batch_size: int = 256,
    num_workers: int = 0,
    seed: int = 1,
    max_rows_per_city: int | None = None,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_cities, val_cities, test_cities = split_cities_from_config(config_path, int(split_id))

    def dataset(cities: Sequence[str]) -> NetMobZarrDataset:
        return NetMobZarrDataset(
            zarr_path=zarr_path,
            cities=cities,
            max_rows_per_city=max_rows_per_city,
        )

    train_dataset = dataset(train_cities)
    valid_dataset = dataset(val_cities)
    test_dataset = dataset(test_cities)
    train_sampler = ChunkAwareBatchSampler(train_dataset, batch_size=batch_size, seed=seed, shuffle=True, drop_last=True)
    valid_sampler = ChunkAwareBatchSampler(valid_dataset, batch_size=batch_size, seed=seed, shuffle=False, drop_last=False)
    test_sampler = ChunkAwareBatchSampler(test_dataset, batch_size=batch_size, seed=seed, shuffle=False, drop_last=False)
    train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, num_workers=num_workers, pin_memory=pin_memory)
    valid_loader = DataLoader(valid_dataset, batch_sampler=valid_sampler, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_sampler=test_sampler, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, valid_loader, test_loader
