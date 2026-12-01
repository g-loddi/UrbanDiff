#!/usr/bin/env python
"""Compute the metrics reported in the paper for one generated test city.

Input is a directory of generated parquet files for a single held-out city, as written by
train_urbandiff.py, train_appshot_gan.py, or opendiff/diffusion_model/exe_netmob_parquet.py
(``<run_dir>/generated_data``). The script computes:

    Energy distance, C-FID_cell, C-FID_city, PSD Wasserstein, spatial autocorrelation
    (Paper Evaluation Metrics) and the TSTR/TRTR utility ratio (Appendix E).

The utility metric uses a spatial support shared by all models of a split. It is built from
the UrbanDiff output, so run this script on the UrbanDiff run of a split before AppShot and
OpenDiff. The C-FID encoders must be trained first with scripts/metrics/train_ts2vec_encoder.py.

Example:

    python scripts/metrics/compute_paper_metrics.py \\
        --gen_run_dir run/<urbandiff_run>/generated_data --model_family urbandiff
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG
from metrics import (
    evaluate_test_from_parquets,
    evaluate_utility_metrics_from_parquets,
    infer_generated_run_metadata,
)

# Paper metric name -> key in the metric summaries.
PAPER_METRICS = {
    "energy": "energy",
    "c_fid_cell": "ts2vec_fid",
    "c_fid_city": "ts2vec_fid_pooled",
    "psd": "psd_wasserstein",
    "autocorr": "autocorr_wd_hop1",
    "utility": "utility_ratio",
}


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args() -> argparse.Namespace:
    metrics_cfg = dict(CONFIG.get("metrics_config", {}))
    parser = argparse.ArgumentParser(description="Compute the paper metrics for one generated test city.")
    parser.add_argument("--gen_run_dir", required=True, help="Directory with the generated <city>_<service>_seed<k>.parquet files.")
    parser.add_argument("--model_family", required=True, choices=["urbandiff", "appshot", "opendiff"])
    parser.add_argument(
        "--real_root",
        default=metrics_cfg.get("real_root", "data/real_data_by_service_20cities"),
        help="Directory with the real <city>_<service>.parquet files.",
    )
    parser.add_argument("--split_id", type=int, default=None, help="Leave-one-city-out split id. Defaults to the index of the city in run_config.split_cities.")
    parser.add_argument("--seed", type=int, default=None, help="Evaluation seed. Defaults to the seed in the generated file names (42 in the paper).")
    parser.add_argument("--results_dir", default=None, help="Output directory. Defaults to <gen_run_dir>/../paper_metrics.")
    parser.add_argument("--utility_cache_root", default=metrics_cfg.get("utility_cache_root", "results/utility_cache"))
    parser.add_argument("--ts2vec_cell_encoder_dir", default=None, help="Override metrics_config.ts2vec_cell_encoder_dir.")
    parser.add_argument("--ts2vec_pooled_encoder_dir", default=None, help="Override metrics_config.ts2vec_pooled_encoder_dir.")
    parser.add_argument("--skip_utility", action="store_true", help="Skip the TSTR/TRTR utility metric.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gen_run_dir = _resolve(args.gen_run_dir)
    real_root = _resolve(args.real_root)
    meta = infer_generated_run_metadata(gen_run_dir)
    city = meta.city
    seed = int(args.seed) if args.seed is not None else int(meta.seed)

    split_id = args.split_id
    if split_id is None:
        split_cities = list(CONFIG.get("run_config", {}).get("split_cities", []))
        if city not in split_cities:
            raise ValueError(f"City {city!r} is not in run_config.split_cities; pass --split_id explicitly.")
        split_id = split_cities.index(city)

    results_dir = _resolve(args.results_dir) if args.results_dir else gen_run_dir.parent / "paper_metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_config = dict(CONFIG.get("metrics_config", {}))
    metrics_config["real_root"] = str(real_root)
    metrics_config["group_by_weekend"] = False
    metrics_config["ts2vec_fid_enabled"] = True
    metrics_config["tstr_enabled"] = False  # The paper utility metric is computed below.
    for key in ("ts2vec_cell_encoder_dir", "ts2vec_pooled_encoder_dir"):
        if getattr(args, key):
            metrics_config[key] = str(_resolve(getattr(args, key)))

    print(f"[paper metrics] city={city} split_id={split_id} model_family={args.model_family} seed={seed}", flush=True)
    test_metrics = evaluate_test_from_parquets(
        real_root=real_root,
        gen_run_dir=gen_run_dir,
        city=city,
        seed=seed,
        metrics_config=metrics_config,
        results_dir=results_dir,
    )
    summary = dict(test_metrics["summary"])
    tables = dict(test_metrics["tables"])

    if not args.skip_utility:
        utility_metrics = evaluate_utility_metrics_from_parquets(
            real_root=real_root,
            gen_run_dir=gen_run_dir,
            city=city,
            seed=seed,
            split_id=int(split_id),
            model_family=args.model_family,
            utility_cache_root=_resolve(args.utility_cache_root),
            metrics_config=metrics_config,
            results_dir=results_dir,
        )
        summary.update(utility_metrics["summary"])
        tables.update(utility_metrics["tables"])

    paper = {name: summary.get(key) for name, key in PAPER_METRICS.items() if key in summary}
    payload = {
        "city": city,
        "split_id": int(split_id),
        "model_family": args.model_family,
        "seed": seed,
        "paper_metrics": paper,
        "summary": summary,
        "tables": tables,
    }
    out_path = results_dir / "paper_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    print("[paper metrics] " + " ".join(f"{name}={value:.6g}" for name, value in paper.items()), flush=True)
    print(f"[paper metrics] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
