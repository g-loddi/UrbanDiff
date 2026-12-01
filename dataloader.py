import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset_zarr import DatasetReaderZarr


def _validate_city_split_args(
    *,
    split_cities,
    split_id,
    train_val_ratio,
    train_val_cap_per_city,
    val_cities=None,
    val_cap_per_city=None,
):
    if split_cities is None:
        raise ValueError("split_cities must be provided when using city split mode")
    if len(split_cities) < 2:
        raise ValueError(f"split_cities must contain at least 2 cities, got {len(split_cities)}")
    if len(set(split_cities)) != len(split_cities):
        raise ValueError("split_cities contains duplicates")
    if val_cities is not None and len(set(val_cities)) != len(val_cities):
        raise ValueError("val_cities contains duplicates")
    if val_cities is not None and set(split_cities) & set(val_cities):
        overlap = sorted(set(split_cities) & set(val_cities))
        raise ValueError(f"split_cities and val_cities must be disjoint, overlap: {overlap}")
    if split_id is None or int(split_id) < 0 or int(split_id) >= len(split_cities):
        raise ValueError(f"split_id must be in [0, {len(split_cities) - 1}], got {split_id}")
    if val_cities:
        if not (0.0 < float(train_val_ratio) <= 1.0):
            raise ValueError(f"train_val_ratio must be in (0, 1] when val_cities are provided, got {train_val_ratio}")
    elif not (0.0 < float(train_val_ratio) < 1.0):
        raise ValueError(f"train_val_ratio must be in (0, 1) when validation is split from training cities, got {train_val_ratio}")
    if train_val_cap_per_city is not None and int(train_val_cap_per_city) <= 0:
        raise ValueError(
            f"train_val_cap_per_city must be > 0 when provided, got {train_val_cap_per_city}"
        )
    if val_cap_per_city is not None and int(val_cap_per_city) <= 0:
        raise ValueError(f"val_cap_per_city must be > 0 when provided, got {val_cap_per_city}")


def build_leave_one_city_split_datasets(
    *,
    split_cities,
    split_id,
    seed,
    data_root,
    test_data_root,
    train_val_ratio,
    train_val_cap_per_city,
    val_cities=None,
    val_cap_per_city=None,
    log_transform=False,
    scaling=None,
    graph_mode=None,
    graph_context_hops=2,
    return_graph=False,
    return_insee_patch=True,
    conditioning_source="insee",
):
    """
    Build leave-one-city-out datasets with sample-level train/val split.

    Rules:
    - test city = split_cities[split_id]
    - remaining split_cities contribute samples to train
    - if val_cities is provided, validation comes exclusively from val_cities
    - otherwise, validation is the held-out remainder from each non-test split city
    - train_val_cap_per_city applies to non-test split cities only
    - val_cap_per_city applies to val_cities only
    - test set is uncapped
    """
    val_cities = list(val_cities or [])
    _validate_city_split_args(
        split_cities=split_cities,
        split_id=split_id,
        train_val_ratio=train_val_ratio,
        train_val_cap_per_city=train_val_cap_per_city,
        val_cities=val_cities,
        val_cap_per_city=val_cap_per_city,
    )

    test_city = split_cities[int(split_id)]
    train_val_cities = [c for c in split_cities if c != test_city]
    base_cities = list(dict.fromkeys(list(split_cities) + val_cities))

    base_dataset = DatasetReaderZarr(
        cities=base_cities,
        data_root=data_root,
        log_transform=log_transform,
        scaling=scaling,
        graph_mode=graph_mode,
        graph_context_hops=graph_context_hops,
        return_graph=return_graph,
        return_insee_patch=return_insee_patch,
        conditioning_source=conditioning_source,
    )

    grouped = base_dataset.get_sample_indices_by_city(cities=base_cities)
    rng = np.random.default_rng(int(seed))

    train_indices = []
    val_indices = []
    train_counts = {}
    val_counts = {}

    for city in train_val_cities:
        city_indices = np.asarray(grouped.get(city, []), dtype=np.int64)
        if city_indices.size == 0:
            train_counts[city] = 0
            val_counts[city] = 0
            continue

        perm = city_indices[rng.permutation(city_indices.size)]
        if train_val_cap_per_city is not None:
            perm = perm[: int(train_val_cap_per_city)]

        n_train = int(np.floor(float(train_val_ratio) * float(perm.size)))
        city_train = perm[:n_train].tolist()
        city_val = [] if val_cities else perm[n_train:].tolist()

        train_indices.extend(city_train)
        val_indices.extend(city_val)
        train_counts[city] = len(city_train)
        val_counts[city] = len(city_val)

    for city in val_cities:
        city_indices = np.asarray(grouped.get(city, []), dtype=np.int64)
        if city_indices.size == 0:
            val_counts[city] = 0
            continue

        perm = city_indices[rng.permutation(city_indices.size)]
        if val_cap_per_city is not None:
            perm = perm[: int(val_cap_per_city)]

        city_val = perm.tolist()
        val_indices.extend(city_val)
        val_counts[city] = len(city_val)

    test_dataset = DatasetReaderZarr(
        cities=[test_city],
        data_root=test_data_root,
        log_transform=log_transform,
        scaling=scaling,
        graph_mode=graph_mode,
        graph_context_hops=graph_context_hops,
        return_graph=return_graph,
        return_insee_patch=return_insee_patch,
        conditioning_source=conditioning_source,
    )

    # Safety check: ensure test city does not leak to train/val splits.
    test_city_idx = base_dataset.city_to_idx[test_city]
    for idx in train_indices + val_indices:
        sample_city_idx = base_dataset.samples[int(idx)][0]
        if sample_city_idx == test_city_idx:
            raise RuntimeError("Test city leakage detected in train/val split")

    train_dataset = Subset(base_dataset, train_indices)
    val_dataset = Subset(base_dataset, val_indices)

    split_info = {
        "split_id": int(split_id),
        "split_cities": list(split_cities),
        "test_city": test_city,
        "train_val_cities": train_val_cities,
        "val_cities": list(val_cities),
        "train_val_ratio": float(train_val_ratio),
        "train_val_cap_per_city": int(train_val_cap_per_city)
        if train_val_cap_per_city is not None
        else None,
        "val_cap_per_city": int(val_cap_per_city) if val_cap_per_city is not None else None,
        "train_counts": train_counts,
        "val_counts": val_counts,
    }
    return train_dataset, val_dataset, test_dataset, split_info


def _resolve_base_dataset_and_indices(dataset):
    """Resolve nested Subset wrappers into (base_dataset, base_indices)."""
    if isinstance(dataset, Subset):
        parent_base, parent_indices = _resolve_base_dataset_and_indices(dataset.dataset)
        current_indices = np.asarray(dataset.indices, dtype=np.int64)
        if parent_indices is None:
            return parent_base, current_indices
        mapped = np.asarray(parent_indices, dtype=np.int64)[current_indices]
        return parent_base, mapped
    return dataset, None


def _counts_by_city(dataset):
    """Return {city: count} for DatasetReader or Subset[DatasetReader]."""
    base_dataset, base_indices = _resolve_base_dataset_and_indices(dataset)
    if not hasattr(base_dataset, "samples") or not hasattr(base_dataset, "city_names"):
        raise TypeError("Dataset summary supports DatasetReader (or Subset of DatasetReader) only")

    counts = {}
    if base_indices is None:
        indices = range(len(base_dataset.samples))
    else:
        indices = base_indices.tolist()

    for idx in indices:
        city_idx = int(base_dataset.samples[int(idx)][0])
        city = base_dataset.city_names[city_idx]
        counts[city] = counts.get(city, 0) + 1
    return counts


def summarize_datasets_by_city(train_dataset, val_dataset, test_dataset):
    """Build per-city split summary rows for train/val/test datasets."""
    train_counts = _counts_by_city(train_dataset)
    val_counts = _counts_by_city(val_dataset)
    test_counts = _counts_by_city(test_dataset)

    cities = sorted(set(train_counts) | set(val_counts) | set(test_counts))
    rows = []
    for city in cities:
        rows.append(
            {
                "city": city,
                "train_samples": int(train_counts.get(city, 0)),
                "val_samples": int(val_counts.get(city, 0)),
                "test_samples": int(test_counts.get(city, 0)),
            }
        )
    return rows


def format_split_summary_table(rows):
    """Format split summary rows as an ASCII table."""
    headers = ["City", "Train", "Val", "Test"]
    data = [
        [
            str(r["city"]),
            str(r["train_samples"]),
            str(r["val_samples"]),
            str(r["test_samples"]),
        ]
        for r in rows
    ]
    all_rows = [headers] + data
    widths = [max(len(row[i]) for row in all_rows) for i in range(len(headers))]

    def _fmt(row):
        return " | ".join(row[i].ljust(widths[i]) for i in range(len(headers)))

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt(headers), sep]
    lines.extend(_fmt(row) for row in data)
    return "\n".join(lines)


def collate_batch(batch):
    """Collate function shared across training and benchmarking for the new tensor dataset."""
    metadatas = [b["metadata"] for b in batch]
    patches = [b["x"] for b in batch]
    contexts = [b.get("context", b.get("insee")) for b in batch]
    insees = [b.get("insee") for b in batch]

    meta = {
        "city": [m["city"] for m in metadatas],
        "date": [m["date"] for m in metadatas],
        "coords": torch.tensor([m["coords"] for m in metadatas], dtype=torch.long),
        "services": metadatas[0].get("services", []),
    }

    out = {
        "metadata": meta,
        "x": torch.stack(patches),
    }

    has_context = [v is not None for v in contexts]
    if any(has_context):
        if not all(has_context):
            raise ValueError("Inconsistent batch: some samples contain conditioning context and others do not")
        context = torch.stack(contexts)
        out["context"] = context

        # Preserve the legacy key only when every sample exposes the INSEE alias.
        has_insee = [v is not None for v in insees]
        if all(has_insee):
            out["insee"] = context

    return out


def build_dataloader(
    dataset,
    *,
    batch_size,
    num_workers=0,
    shuffle=False,
    drop_last=False,
    pin_memory=False,
):
    """Build DataLoader for the new tensor dataset with the shared collate function."""
    dl_kwargs = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "collate_fn": collate_batch,
        "pin_memory": bool(pin_memory),
        "shuffle": bool(shuffle),
        "drop_last": bool(drop_last),
    }
    if int(num_workers) > 0:
        dl_kwargs["prefetch_factor"] = 4
    return DataLoader(dataset, **dl_kwargs)


def setup_urbandiff_dataloaders(args):
    """Build train/val/test datasets + dataloaders for UrbanDiff training."""
    train_val_root = args.data_root
    test_root = args.test_data_root

    use_city_split = bool(getattr(args, "use_city_split", False))
    train_cities = args.train_cities
    val_cities = args.val_cities
    test_cities = args.test_cities

    def _check_stride(dataset, *, name: str, first_sample=None):
        try:
            if first_sample is None:
                first_sample = dataset[0]
            meta = first_sample["metadata"]
        except Exception as exc:
            print(f"[WARN] Unable to read first sample to validate stride for {name}: {exc}")
            return
        if not isinstance(meta, dict):
            return
        stride = meta.get("stride")
        if stride is None:
            print(f"[WARN] {name} metadata has no stride. Expected stride={args.stride}.")
            return
        if int(stride) != int(args.stride):
            print(f"[WARN] {name} stride mismatch: dataset stride={stride}, expected={args.stride}.")

    split_info = None
    reader_kwargs = {
        "conditioning_source": getattr(args, "conditioning_source", "insee"),
    }
    if use_city_split:
        train_dataset, val_dataset, test_dataset, split_info = build_leave_one_city_split_datasets(
            split_cities=args.split_cities,
            split_id=args.split_id,
            seed=args.seed,
            data_root=train_val_root,
            test_data_root=test_root,
            train_val_ratio=args.train_val_ratio,
            train_val_cap_per_city=args.train_val_cap_per_city,
            val_cities=args.val_cities if args.val_cities != args.train_cities else None,
            val_cap_per_city=getattr(args, "val_cap_per_city", None),
            log_transform=args.log_transform,
            scaling=args.scaling,
            graph_context_hops=getattr(args, "graph_context_hops", 2),
            return_graph=False,
            return_insee_patch=True,
            **reader_kwargs,
        )
        test_cities = [split_info["test_city"]]
    else:
        train_dataset = DatasetReaderZarr(
            cities=train_cities,
            data_root=train_val_root,
            log_transform=args.log_transform,
            scaling=args.scaling,
            graph_context_hops=getattr(args, "graph_context_hops", 2),
            **reader_kwargs,
        )
        val_dataset = DatasetReaderZarr(
            cities=val_cities,
            data_root=train_val_root,
            log_transform=args.log_transform,
            scaling=args.scaling,
            graph_context_hops=getattr(args, "graph_context_hops", 2),
            **reader_kwargs,
        )

        test_dataset = DatasetReaderZarr(
            cities=test_cities,
            data_root=test_root,
            log_transform=args.log_transform,
            scaling=args.scaling,
            graph_context_hops=getattr(args, "graph_context_hops", 2),
            **reader_kwargs,
        )

    sample0 = train_dataset[0]
    _check_stride(train_dataset, name="train", first_sample=sample0)
    sample_context = sample0["context"]
    args.context_channels = int(sample_context.shape[0])
    args.insee_channels = args.context_channels

    def _maybe_subset(dataset, *, name: str, seed_offset: int):
        if args.debug_max_samples is None:
            return dataset
        n = int(args.debug_max_samples)
        if n <= 0:
            raise ValueError(f"--debug_max_samples must be > 0, got {args.debug_max_samples}")
        n = min(n, len(dataset))
        rng = np.random.default_rng(int(args.seed) + int(seed_offset))
        indices = rng.choice(len(dataset), size=n, replace=False).tolist()
        subset = Subset(dataset, indices)
        print(f"[DEBUG] Using subset for {name}: {len(subset)}/{len(dataset)} examples")
        return subset

    train_dataset = _maybe_subset(train_dataset, name="train", seed_offset=0)
    val_dataset = _maybe_subset(val_dataset, name="val", seed_offset=1)
    test_dataset = _maybe_subset(test_dataset, name="test", seed_offset=2)

    if split_info is not None:
        print(
            "[CitySplit] "
            f"split_id={split_info['split_id']} test_city={split_info['test_city']} "
            f"ratio={split_info['train_val_ratio']} cap={split_info['train_val_cap_per_city']} "
            f"val_cities={split_info['val_cities']} val_cap={split_info['val_cap_per_city']}"
        )
        print(f"[CitySplit] Train per-city counts: {split_info['train_counts']}")
        print(f"[CitySplit] Val per-city counts:   {split_info['val_counts']}")

    print(f"Training dataset size: {len(train_dataset)} (cities: {train_cities})")
    print(f"Validation dataset size: {len(val_dataset)} (cities: {val_cities})")
    print(f"Test dataset size:       {len(test_dataset)} (cities: {test_cities})")

    train_dataloader = build_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.n_workers,
        shuffle=True,
        drop_last=True,
        pin_memory=getattr(args, "pin_memory", False),
    )
    val_dataloader = build_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.n_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=getattr(args, "pin_memory", False),
    )
    test_dataloader = build_dataloader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.n_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=getattr(args, "pin_memory", False),
    )

    return train_dataloader, val_dataloader, test_dataloader
