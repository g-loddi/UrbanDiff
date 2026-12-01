#!/usr/bin/env python3
"""Build aligned multiservice NetMob Zarr data for OpenDiff."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dataset_netmob_zarr import DEFAULT_CHUNK_SIZE, SERVICES, build_multiservice_zarr


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build OpenDiff NetMob multiservice Zarr.")
    parser.add_argument("--traffic-root", default="../../data/real_data_by_service_20cities")
    parser.add_argument("--embedding-path", default="../../data/opendiff/embeddings/netmob_all_best/cell_embeddings.parquet")
    parser.add_argument("--model-config", default="../../configs/model_config.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = build_multiservice_zarr(
        traffic_root=args.traffic_root,
        embedding_path=args.embedding_path,
        model_config=args.model_config,
        output=args.output,
        seed=int(args.seed),
        chunk_size=int(args.chunk_size),
    )
    print(f"[write] {output}")
    print(f"services={SERVICES}")


if __name__ == "__main__":
    main()
