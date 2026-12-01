from __future__ import annotations
import os
import csv
import json
import pickle
import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
try:
    import zarr
    from numcodecs import Blosc
except ImportError:  # pragma: no cover - exercised only in minimal help/import environments
    zarr = None
    Blosc = None
from torch.utils.data import Dataset, get_worker_info
from tqdm import tqdm


def _require_zarr() -> None:
    if zarr is None or Blosc is None:
        raise RuntimeError("zarr and numcodecs are required to read or build dataset artifacts")


class DatasetBuilderZarr:
    """
    Zarr-backed equivalent of DatasetBuilder.

    It keeps the same preprocessing, graph, anchor, and manifest logic,
    but persists traffic/insee as per-city Zarr arrays (no global padding).
    """

    def __init__(
        self,
        root_dir: str,
        insee_dir: str,
        dataset_root: str,
        city_dims: dict,
        patch_size: int = 16,
        stride: int = 12,
        t_len: int = 96,
        insee_frame_offset: int = 4,
        auto_prepare_insee: bool = True,
        insee_raw_file: str = "./data/insee-plein.csv",
        insee_clean_file: str = "./data/insee-plein_clean.csv",
        netmob_grids_dir: str = "./data/geometries/netmob_grids",
        iris_shapefile_path: str = (
            "./data/geometries/CONTOURS-IRIS_2-1__SHP__FRA_2021-01-01/CONTOURS-IRIS/"
            "1_DONNEES_LIVRAISON_2021-06-00217/CONTOURS-IRIS_2-1_SHP_LAMB93_FXX-2021/"
            "CONTOURS-IRIS.shp"
        ),
        adjacency_mode: str = "intersects",
        traffic_zarr_dir: str = "traffic.zarr",
        insee_zarr_dir: str = "insee.zarr",
    ):
        self.root_dir = root_dir
        self.insee_dir = insee_dir
        self.dataset_root = dataset_root
        self.city_dims = city_dims
        self.patch_size = int(patch_size)
        self.stride = int(stride)
        self.t_len = int(t_len)
        self.insee_frame_offset = int(insee_frame_offset)
        self.auto_prepare_insee = auto_prepare_insee
        self.adjacency_mode = adjacency_mode

        self.insee_raw_file = insee_raw_file
        self.insee_clean_file = insee_clean_file
        self.netmob_grids_dir = netmob_grids_dir
        self.iris_shapefile_path = iris_shapefile_path

        if self.stride <= 0:
            raise ValueError("stride must be a positive integer")
        if self.patch_size <= 0:
            raise ValueError("patch_size must be a positive integer")
        if self.t_len <= 0:
            raise ValueError("t_len must be a positive integer")
        if self.adjacency_mode not in {"intersects", "complete"}:
            raise ValueError("adjacency_mode must be 'intersects' or 'complete'")

        self._insee_base_df = None
        self._iris_geometries = None

        # Canonical order: alphabetical services discovered in raw city folders.
        discovered = set()
        for city in self.city_dims.keys():
            city_dir = os.path.join(self.root_dir, city)
            if not os.path.isdir(city_dir):
                continue
            for name in os.listdir(city_dir):
                if os.path.isdir(os.path.join(city_dir, name)):
                    discovered.add(name)
        self.services_order = sorted(discovered)

        os.makedirs(self.dataset_root, exist_ok=True)
        os.makedirs(self.insee_dir, exist_ok=True)
        self.traffic_zarr_path = os.path.join(self.dataset_root, traffic_zarr_dir)
        self.insee_zarr_path = os.path.join(self.dataset_root, insee_zarr_dir)

    # ============= INSEE Preparation =============
    def _clean_insee_raw_file(self):
        if os.path.exists(self.insee_clean_file):
            return

        if not os.path.exists(self.insee_raw_file):
            raise FileNotFoundError(
                f"Raw INSEE file not found: {self.insee_raw_file}. "
                "Provide insee_raw_file or precomputed per-city CSVs in insee_dir."
            )

        with open(self.insee_raw_file, "r", encoding="latin1") as infile, open(
            self.insee_clean_file, "w", encoding="latin1", newline=""
        ) as outfile:
            reader = csv.reader(infile)
            writer = csv.writer(outfile)

            header = next(reader)
            try:
                url_idx = header.index("url")
            except ValueError as exc:
                raise ValueError("No 'url' column found in INSEE header") from exc

            clean_header = header[:url_idx] + header[url_idx + 1 :]
            writer.writerow(clean_header)

            for row in reader:
                if len(row) > url_idx:
                    row.pop(url_idx)
                while len(row) > len(clean_header) and len(row) > url_idx:
                    row.pop(url_idx)
                if len(row) < len(clean_header):
                    row = row + [""] * (len(clean_header) - len(row))
                writer.writerow(row[: len(clean_header)])

    def _load_insee_base_table(self):
        if self._insee_base_df is not None:
            return self._insee_base_df

        self._clean_insee_raw_file()
        insee = pd.read_csv(
            self.insee_clean_file,
            encoding="latin1",
            index_col=False,
            sep=",",
            dtype={"CODE_IRIS": str},
        ).fillna(0)

        if "Superficie" not in insee.columns or "ELEC_SECT_PDL_ENT_X" not in insee.columns:
            raise ValueError(
                "INSEE cleaned table is missing required columns 'Superficie' or 'ELEC_SECT_PDL_ENT_X'"
            )

        start_idx = insee.columns.get_loc("Superficie")
        end_idx = insee.columns.get_loc("ELEC_SECT_PDL_ENT_X")
        cols_to_check = insee.columns[start_idx + 1 : end_idx + 1]

        numeric_cols = [
            c
            for c in cols_to_check
            if pd.to_numeric(insee[c], errors="coerce").notnull().all()
        ]
        self._insee_base_df = insee[["CODE_IRIS"] + numeric_cols]
        return self._insee_base_df

    def _load_iris_geometries(self):
        if self._iris_geometries is None:
            import geopandas as gpd

            self._iris_geometries = gpd.read_file(self.iris_shapefile_path)
        return self._iris_geometries

    def _build_city_insee_csv(self, city: str):
        """Align R2C-IRIS features to NetMob grid cells by largest spatial overlap."""
        import geopandas as gpd
        from shapely.ops import unary_union

        insee = self._load_insee_base_table()
        iris_geometries = self._load_iris_geometries()

        netmob_path = os.path.join(self.netmob_grids_dir, f"{city}.geojson")
        if not os.path.exists(netmob_path):
            raise FileNotFoundError(f"NetMob grid not found for city {city}: {netmob_path}")

        netmob_grid = gpd.read_file(netmob_path, dtype={"CODE_IRIS": str})
        if netmob_grid.crs != iris_geometries.crs:
            netmob_grid = netmob_grid.to_crs(iris_geometries.crs)

        netmob_union = unary_union(netmob_grid.geometry)
        city_iris_geometries = iris_geometries[iris_geometries.geometry.intersects(netmob_union)].copy()
        city_iris_geometries["geom_area"] = city_iris_geometries.geometry.area

        overlay = gpd.overlay(netmob_grid, city_iris_geometries, how="intersection")
        if overlay.empty:
            raise ValueError(f"No NetMob/IRIS intersections found for city {city}")

        # Paper Experimental Settings: each grid cell inherits the IRIS unit with largest overlap.
        overlay["intersection_area"] = overlay.geometry.area
        largest = overlay.loc[overlay.groupby("tile_id")["intersection_area"].idxmax()].copy()

        netmob_grid = netmob_grid.set_index("tile_id")
        largest = largest.set_index("tile_id")
        netmob_grid_with_iris = netmob_grid.join(
            largest[city_iris_geometries.columns.difference(["geometry"])],
            how="inner",
        ).reset_index()

        netmob_grid_with_insee_data = netmob_grid_with_iris.merge(
            insee,
            left_on="CODE_IRIS",
            right_on="CODE_IRIS",
            how="inner",
        )

        city_out = os.path.join(self.insee_dir, f"{city}.csv")
        netmob_grid_with_insee_data.to_csv(city_out, index=False)

    def _ensure_city_insee_data(self, city: str) -> str:
        city_csv = os.path.join(self.insee_dir, f"{city}.csv")
        if os.path.exists(city_csv):
            return city_csv

        if not self.auto_prepare_insee:
            raise FileNotFoundError(
                f"City INSEE CSV not found: {city_csv}. "
                "Enable auto_prepare_insee or provide precomputed files."
            )

        logging.info(f"Preparing INSEE data for city {city}")
        self._build_city_insee_csv(city)
        return city_csv

    def _load_city_insee_data(self, city: str) -> Tuple[pd.DataFrame, List[str]]:
        """Load the per-cell contextual table used as UrbanDiff conditioning."""
        insee_path = self._ensure_city_insee_data(city)
        df = pd.read_csv(insee_path, dtype={"CODE_IRIS": str})
        if "tile_id" not in df.columns:
            raise ValueError(f"Missing 'tile_id' column in {insee_path}")
        if "CODE_IRIS" not in df.columns:
            raise ValueError(f"Missing 'CODE_IRIS' column in {insee_path}")

        # Paper Experimental Settings: geom_area is kept as an explicit contextual feature.
        col_start = list(df.columns).index("geom_area")
        col_end = list(df.columns).index("ELEC_SECT_PDL_ENT_X")
        insee_cols = df.columns[col_start : col_end + 1].to_list()

        keep_cols = ["tile_id", "CODE_IRIS"] + insee_cols
        df = df[keep_cols].copy()
        df = df.drop_duplicates(subset=["tile_id"]).reset_index(drop=True)
        return df, insee_cols

    def _normalize_insee_df(
        self,
        df_insee: pd.DataFrame,
        insee_cols: List[str],
        insee_stats: Dict[str, Dict[str, Any]],
    ) -> pd.DataFrame:
        """Apply the shared feature scaling used for open socio-demographic conditioning."""
        out = df_insee.copy()
        for col in insee_cols:
            raw = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(float).values
            st = insee_stats[col]
            if st["type"] == "binary":
                out[col] = raw
            else:
                x = (raw - st["min"]) / (st["max"] - st["min"])
                out[col] = np.clip(x, 0.0, 1.0)
        return out

    # ============= Traffic Utilities =============
    def _load_traffic_matrix(self, city: str, traffic_file: str) -> np.ndarray:
        n_rows, n_cols = self.city_dims[city]
        day_str = traffic_file.split("_")[-2]
        day = datetime.strptime(day_str, "%Y%m%d")
        times = [day + timedelta(minutes=15 * i) for i in range(self.t_len)]
        cols = ["tile_id"] + [t.strftime("%H:%M") for t in times]

        df = pd.read_csv(traffic_file, sep=" ", names=cols)
        traffic = np.zeros((self.t_len, n_rows, n_cols), dtype=np.float32)
        for _, row in df.iterrows():
            tile_id = int(row["tile_id"])
            r = tile_id // n_cols
            c = tile_id % n_cols
            if r < n_rows and c < n_cols:
                traffic[:, r, c] = row[1:].values
        return traffic

    def _list_dates(self, service_dir: str) -> List[str]:
        dates: List[str] = []
        if not os.path.isdir(service_dir):
            return dates
        for date_dir in os.listdir(service_dir):
            date_path = os.path.join(service_dir, date_dir)
            if os.path.isdir(date_path):
                txt_files = [f for f in os.listdir(date_path) if f.endswith(".txt")]
                if txt_files:
                    dates.append(date_dir)
        return sorted(dates)

    def _list_city_dates_union(self, city_dir: str, services: List[str]) -> List[str]:
        discovered = set()
        for service in services:
            service_dir = os.path.join(city_dir, service)
            for d in self._list_dates(service_dir):
                discovered.add(d)
        return sorted(discovered)

    # ============= Graph Construction =============
    def _build_intersects_edge_index(self, n_nodes: int, geometries) -> torch.Tensor:
        import geopandas as gpd

        if n_nodes <= 1:
            return torch.zeros((2, 0), dtype=torch.long)

        gdf = gpd.GeoDataFrame({"node_id": np.arange(n_nodes)}, geometry=geometries)
        joined = gdf.sjoin(gdf, how="inner", predicate="intersects", lsuffix="src", rsuffix="dst")
        src = joined["node_id_src"].to_numpy(dtype=np.int64)
        dst = joined["node_id_dst"].to_numpy(dtype=np.int64)

        keep = src != dst
        src = src[keep]
        dst = dst[keep]

        if src.size == 0:
            return torch.zeros((2, 0), dtype=torch.long)

        edges = np.stack([src, dst], axis=1)
        edges = np.unique(edges, axis=0)
        return torch.tensor(edges.T, dtype=torch.long)

    def _build_complete_edge_index(self, n_nodes: int) -> torch.Tensor:
        if n_nodes <= 1:
            return torch.zeros((2, 0), dtype=torch.long)

        src = np.repeat(np.arange(n_nodes), n_nodes)
        dst = np.tile(np.arange(n_nodes), n_nodes)
        keep = src != dst
        src = src[keep]
        dst = dst[keep]
        return torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)

    def build_all(self):
        """Build the NetMob traffic tensor, INSEE context raster, graph metadata, and patch anchors."""
        offset = max(0, int(self.insee_frame_offset))
        H = self.patch_size
        W = self.patch_size

        city_infos: List[Dict[str, Any]] = []
        global_min = float("inf")
        global_max = float("-inf")

        # First pass: gather city metadata used by the global build.
        for city in self.city_dims.keys():
            city_dir = os.path.join(self.root_dir, city)
            if not os.path.isdir(city_dir):
                continue

            n_rows, n_cols = self.city_dims[city]
            city_services = [s for s in self.services_order if os.path.isdir(os.path.join(city_dir, s))]
            if not city_services:
                continue

            city_dates = self._list_city_dates_union(city_dir, city_services)
            if not city_dates:
                continue

            _, insee_cols = self._load_city_insee_data(city)

            city_infos.append(
                {
                    "city": city,
                    "n_rows": n_rows,
                    "n_cols": n_cols,
                    "dates": city_dates,
                    "insee_cols": insee_cols,
                }
            )

        if not city_infos:
            raise RuntimeError("No valid city found for build.")

        # Shared INSEE feature ordering across cities.
        insee_cols_ref = city_infos[0]["insee_cols"]
        for ci in city_infos[1:]:
            if ci["insee_cols"] != insee_cols_ref:
                raise ValueError(
                    "INSEE feature mismatch across cities. "
                    "Ensure per-city CSVs share the same feature columns/order."
                )

        # Global robust INSEE stats, aggregated city by city.
        agg: Dict[str, Dict[str, Any]] = {
            c: {"all_binary": True, "min": float("inf"), "max": float("-inf")}
            for c in insee_cols_ref
        }
        for ci in city_infos:
            df_city, _ = self._load_city_insee_data(ci["city"])
            for col in insee_cols_ref:
                vals = pd.to_numeric(df_city[col], errors="coerce").fillna(0).values.astype(float)
                unique_vals = np.unique(vals)
                city_binary = (
                    np.array_equal(unique_vals, np.array([0]))
                    or np.array_equal(unique_vals, np.array([0, 1]))
                )
                if city_binary:
                    continue

                lo = float(np.percentile(vals, 1))
                hi = float(np.percentile(vals, 99))
                if hi <= lo:
                    hi = lo + 1e-6

                agg[col]["all_binary"] = False
                agg[col]["min"] = min(agg[col]["min"], lo)
                agg[col]["max"] = max(agg[col]["max"], hi)

        global_insee_stats: Dict[str, Dict[str, Any]] = {}
        for col in insee_cols_ref:
            if agg[col]["all_binary"]:
                global_insee_stats[col] = {"type": "binary"}
            else:
                lo = float(agg[col]["min"])
                hi = float(agg[col]["max"])
                if hi <= lo:
                    hi = lo + 1e-6
                global_insee_stats[col] = {"type": "scaled", "min": lo, "max": hi}

        # Force Zarr v2 layout for numcodecs.Blosc compatibility.
        _require_zarr()
        compressor = Blosc(cname="zstd", clevel=3, shuffle=2)
        traffic_root = zarr.open_group(self.traffic_zarr_path, mode="w", zarr_format=2)
        insee_root = zarr.open_group(self.insee_zarr_path, mode="w", zarr_format=2)

        n_features = len(insee_cols_ref)
        n_services = len(self.services_order)
        sample_anchors: List[Tuple[int, int, int, int]] = []
        graph_store: Dict[str, Any] = {}

        for city_idx, ci in enumerate(city_infos):
            city = ci["city"]
            n_rows = ci["n_rows"]
            n_cols = ci["n_cols"]
            dates = ci["dates"]
            city_dir = os.path.join(self.root_dir, city)

            df_insee_raw, _ = self._load_city_insee_data(city)
            df_insee = self._normalize_insee_df(df_insee_raw, insee_cols_ref, global_insee_stats)

            # Paper Methodology: the INSEE raster includes a context margin around each traffic patch.
            insee_city = np.zeros((n_features, n_rows + 2 * offset, n_cols + 2 * offset), dtype=np.float32)
            valid_tile_mask = np.zeros((n_rows, n_cols), dtype=bool)

            iris_features_df = df_insee[["CODE_IRIS"] + insee_cols_ref].drop_duplicates(
                subset=["CODE_IRIS"]
            )
            iris_codes = iris_features_df["CODE_IRIS"].astype(str).tolist()
            iris_code_to_node = {code: idx for idx, code in enumerate(iris_codes)}
            node_static_x = torch.tensor(
                iris_features_df[insee_cols_ref].values.astype(np.float32), dtype=torch.float32
            )

            tile_to_node_id = np.full((n_rows * n_cols,), -1, dtype=np.int64)
            for _, row in df_insee.iterrows():
                tile_id = int(row["tile_id"])
                r = tile_id // n_cols
                c = tile_id % n_cols
                if r >= n_rows or c >= n_cols:
                    continue

                vals = row[insee_cols_ref].astype(np.float32).values
                insee_city[:, r + offset, c + offset] = vals
                valid_tile_mask[r, c] = True

                code = str(row["CODE_IRIS"])
                node_id = iris_code_to_node.get(code, -1)
                tile_to_node_id[tile_id] = node_id

            iris_geometries = self._load_iris_geometries()
            iris_city = iris_geometries[iris_geometries["CODE_IRIS"].astype(str).isin(iris_codes)].copy()
            iris_city["CODE_IRIS"] = iris_city["CODE_IRIS"].astype(str)
            iris_city = iris_city.set_index("CODE_IRIS").loc[iris_codes].reset_index()

            edge_index_intersects = self._build_intersects_edge_index(len(iris_codes), iris_city.geometry)
            edge_index_complete = self._build_complete_edge_index(len(iris_codes))

            city_key = f"city_{city_idx}"
            city_traffic_group = traffic_root.require_group(city_key)
            city_insee_group = insee_root.require_group(city_key)

            traffic_arr = city_traffic_group.create_dataset(
                "data",
                shape=(len(dates), self.t_len, n_services, n_rows, n_cols),
                chunks=(1, self.t_len, n_services, min(32, n_rows), min(32, n_cols)),
                dtype="float32",
                compressor=compressor,
                overwrite=True,
            )
            insee_arr = city_insee_group.create_dataset(
                "data",
                shape=(n_features, n_rows + 2 * offset, n_cols + 2 * offset),
                chunks=(n_features, min(32, n_rows + 2 * offset), min(32, n_cols + 2 * offset)),
                dtype="float32",
                compressor=compressor,
                overwrite=True,
            )

            insee_arr[:, :, :] = insee_city

            for date_idx, date in enumerate(tqdm(dates, desc=f"{city}")):
                for service_idx, service in enumerate(self.services_order):
                    traffic_path = os.path.join(city_dir, service, date, f"{city}_{service}_{date}_DL.txt")
                    if os.path.isfile(traffic_path):
                        matrix = self._load_traffic_matrix(city, traffic_path)
                        traffic_arr[date_idx, :, service_idx, :, :] = matrix
                        global_min = min(global_min, float(matrix.min()))
                        global_max = max(global_max, float(matrix.max()))
                    else:
                        raise TypeError(f"Missing traffic file for city {city}, service {service}, date {date}: {traffic_path}")

            # Paper Methodology: retain only fully observed traffic patches instead of padding city borders.
            for d_idx in range(len(dates)):
                for i in range(0, n_rows - H + 1, self.stride):
                    for j in range(0, n_cols - W + 1, self.stride):
                        if np.all(valid_tile_mask[i : i + H, j : j + W]):
                            sample_anchors.append((city_idx, d_idx, i, j))

            graph_store[str(city_idx)] = {
                "city": city,
                "n_rows": n_rows,
                "n_cols": n_cols,
                "tile_to_node_id": torch.tensor(tile_to_node_id, dtype=torch.long),
                "edge_index_intersects": edge_index_intersects,
                "edge_index_complete": edge_index_complete,
                "node_static_x": node_static_x,
                "iris_codes": iris_codes,
            }

        if not np.isfinite(global_min) or not np.isfinite(global_max):
            raise RuntimeError("No valid traffic values found. Global min/max cannot be computed.")

        with open(os.path.join(self.dataset_root, "sample_anchors.pkl"), "wb") as f:
            pickle.dump(sample_anchors, f)

        with open(os.path.join(self.dataset_root, "graph_store.pkl"), "wb") as f:
            pickle.dump(graph_store, f)

        manifest = {
            "format_version": 1,
            "cities": [c["city"] for c in city_infos],
            "city_dims": {c["city"]: (c["n_rows"], c["n_cols"]) for c in city_infos},
            "city_dates": {c["city"]: c["dates"] for c in city_infos},
            "services_order": self.services_order,
            "patch_size": self.patch_size,
            "stride": self.stride,
            "t_len": self.t_len,
            "insee_frame_offset": offset,
            "insee_cols": insee_cols_ref,
            "global_min": float(global_min),
            "global_max": float(global_max),
            "log_min": float(np.log1p(global_min)),
            "log_max": float(np.log1p(global_max)),
            "adjacency_mode_default": self.adjacency_mode,
            "num_anchors": len(sample_anchors),
        }
        with open(os.path.join(self.dataset_root, "dataset_manifest.pkl"), "wb") as f:
            pickle.dump(manifest, f)

        return float(global_min), float(global_max)


class DatasetReaderZarr(Dataset):
    """
    Reads samples from prebuilt Zarr tensors and pickle metadata.

    Expected layout under data_root:
    - traffic.zarr/<city_key>/data: [n_days, t_len, n_services, H, W]
    - insee.zarr/<city_key>/data: [n_features, H+2*offset, W+2*offset]
    - sample_anchors.pkl
    - graph_store.pkl
    - dataset_manifest.pkl
    """

    def __init__(
        self,
        city_anchor_map: dict | None = None,
        data_root: str = "",
        traffic_zarr_dir: str = "traffic.zarr",
        insee_zarr_dir: str = "insee.zarr",
        conditioning_source: str = "insee",
        log_transform: bool = True,
        scaling: str | None = "minmax",
        cities: list | None = None,
        graph_mode: str | None = None,
        graph_context_hops: int = 2,
        return_graph: bool = True,
        return_insee_patch: bool = True,
    ):
        self.data_root = data_root
        self.log_transform = bool(log_transform)
        self.scaling = scaling
        self.return_graph = bool(return_graph)
        self.return_insee_patch = bool(return_insee_patch)
        self.conditioning_source = str(conditioning_source)
        if self.conditioning_source != "insee":
            raise ValueError("conditioning_source must be 'insee'")
        self.graph_context_hops = int(graph_context_hops)
        if self.graph_context_hops < 0:
            raise ValueError("graph_context_hops must be >= 0")

        if city_anchor_map is None and cities is None:
            raise ValueError("Provide city_anchor_map or cities.")

        manifest_path = os.path.join(self.data_root, "dataset_manifest.pkl")
        anchors_path = os.path.join(self.data_root, "sample_anchors.pkl")
        graph_store_path = os.path.join(self.data_root, "graph_store.pkl")

        with open(manifest_path, "rb") as f:
            self.manifest = pickle.load(f)
        with open(anchors_path, "rb") as f:
            anchors = pickle.load(f)
        self.graph_store = {}
        if self.return_graph:
            with open(graph_store_path, "rb") as f:
                self.graph_store = pickle.load(f)

        self.city_names = self.manifest["cities"]
        self.city_to_idx = {c: i for i, c in enumerate(self.city_names)}
        self.city_dates = self.manifest["city_dates"]
        self.services_order = self.manifest["services_order"]
        self.patch_size = int(self.manifest["patch_size"])
        self.stride = int(self.manifest["stride"])
        self.insee_frame_offset = int(self.manifest["insee_frame_offset"])

        self.global_min = float(self.manifest["global_min"])
        self.global_max = float(self.manifest["global_max"])
        self.log_min = float(self.manifest["log_min"])
        self.log_max = float(self.manifest["log_max"])

        self.graph_mode = graph_mode or self.manifest.get("adjacency_mode_default", "intersects")
        if self.graph_mode not in {"intersects", "complete"}:
            raise ValueError("graph_mode must be 'intersects' or 'complete'")

        if city_anchor_map is None and cities is not None:
            city_anchor_map = {c: None for c in cities}
        if city_anchor_map is None:
            city_anchor_map = {}

        selected_cities = set(city_anchor_map.keys())
        for c in selected_cities:
            if c not in self.city_to_idx:
                raise ValueError(f"Requested city {c} is not available in dataset artifacts")

        # Normalize anchor filter map to set[(i,j)] or None.
        norm_anchor_map: Dict[str, set | None] = {}
        for city, coords in city_anchor_map.items():
            if coords is None:
                norm_anchor_map[city] = None
            else:
                norm_anchor_map[city] = {tuple(v) for v in coords}

        self.samples: List[Tuple[int, int, int, int]] = []
        for city_idx, date_idx, i, j in anchors:
            city = self.city_names[city_idx]
            if city not in selected_cities:
                continue
            allowed = norm_anchor_map.get(city)
            if allowed is not None and (i, j) not in allowed:
                continue
            self.samples.append((city_idx, date_idx, i, j))

        if not self.samples:
            raise RuntimeError("No samples available after city/anchor filtering.")

        self.traffic_zarr_path = os.path.join(self.data_root, traffic_zarr_dir)
        self.insee_zarr_path = os.path.join(self.data_root, insee_zarr_dir)
        self.context_channels = list(self.manifest.get("insee_cols", []))
        self.context_manifest = None

        if not os.path.isdir(self.traffic_zarr_path):
            raise FileNotFoundError(f"Traffic Zarr store not found: {self.traffic_zarr_path}")
        if not os.path.isdir(self.insee_zarr_path):
            raise FileNotFoundError(f"Conditioning Zarr store not found: {self.insee_zarr_path}")

        manifest_city_keys = self.manifest.get("city_zarr_keys")
        if isinstance(manifest_city_keys, dict):
            self.city_zarr_keys = {
                idx: str(manifest_city_keys.get(city, f"city_{idx}"))
                for idx, city in enumerate(self.city_names)
            }
        else:
            # Backward compatibility for artifacts built with city_{idx} keys.
            self.city_zarr_keys = {
                idx: f"city_{idx}" for idx in range(len(self.city_names))
            }

        # Per-worker lazy cache; each worker opens independent Zarr handles.
        self._worker_state: Dict[int, Dict[str, Any]] = {}

    def __len__(self):
        return len(self.samples)

    def get_sample_indices_by_city(self, cities: list | None = None) -> Dict[str, List[int]]:
        """Return dataset sample indices grouped by city name."""
        allowed = set(cities) if cities is not None else None
        grouped: Dict[str, List[int]] = {}
        for sample_idx, (city_idx, _date_idx, _i, _j) in enumerate(self.samples):
            city = self.city_names[city_idx]
            if allowed is not None and city not in allowed:
                continue
            grouped.setdefault(city, []).append(sample_idx)
        return grouped

    def _get_worker_id(self) -> int:
        info = get_worker_info()
        return -1 if info is None else int(info.id)

    def _get_worker_state(self) -> Dict[str, Any]:
        worker_id = self._get_worker_id()
        state = self._worker_state.get(worker_id)
        if state is not None:
            return state

        _require_zarr()
        traffic_root = zarr.open_group(self.traffic_zarr_path, mode="r")
        insee_root = zarr.open_group(self.insee_zarr_path, mode="r")
        state = {
            "traffic_root": traffic_root,
            "insee_root": insee_root,
            "city_arrays": {},
        }
        self._worker_state[worker_id] = state
        return state

    def _get_city_arrays(self, city_idx: int):
        state = self._get_worker_state()
        city_arrays = state["city_arrays"]
        if city_idx in city_arrays:
            return city_arrays[city_idx]

        city_key = self.city_zarr_keys[city_idx]
        traffic_root = state["traffic_root"]
        insee_root = state["insee_root"]

        if city_key not in traffic_root:
            raise KeyError(f"Missing city group '{city_key}' in traffic store")
        if city_key not in insee_root:
            raise KeyError(f"Missing city group '{city_key}' in insee store")

        traffic_group = traffic_root[city_key]
        insee_group = insee_root[city_key]

        if "data" not in traffic_group:
            raise KeyError(f"Missing dataset 'data' in traffic/{city_key}")
        if "data" not in insee_group:
            raise KeyError(f"Missing dataset 'data' in insee/{city_key}")

        traffic_arr = traffic_group["data"]
        insee_arr = insee_group["data"]

        city_arrays[city_idx] = (traffic_arr, insee_arr)
        return city_arrays[city_idx]

    def _apply_normalization(
        self,
        patch: torch.Tensor,
        use_log: bool = False,
        scale_type: str | None = None,
    ) -> torch.Tensor:
        if use_log:
            patch = torch.log1p(patch)
            if scale_type == "minmax":
                denom = self.log_max - self.log_min
                if np.isclose(denom, 0.0):
                    patch = torch.zeros_like(patch)
                else:
                    patch = 2.0 * (patch - self.log_min) / denom - 1.0
        else:
            if scale_type == "minmax":
                denom = self.global_max - self.global_min
                if np.isclose(denom, 0.0):
                    patch = torch.zeros_like(patch)
                else:
                    patch = 2.0 * (patch - self.global_min) / denom - 1.0
        return patch

    def _filter_city_edges(self, edge_index: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
        if node_ids.numel() <= 1 or edge_index.numel() == 0:
            return torch.zeros((2, 0), dtype=torch.long)

        node_set = {int(x) for x in node_ids.tolist()}
        local_map = {int(gid): lid for lid, gid in enumerate(node_ids.tolist())}

        src = edge_index[0].tolist()
        dst = edge_index[1].tolist()
        kept_src = []
        kept_dst = []
        for s, d in zip(src, dst):
            if s in node_set and d in node_set:
                kept_src.append(local_map[s])
                kept_dst.append(local_map[d])

        if not kept_src:
            return torch.zeros((2, 0), dtype=torch.long)
        return torch.tensor([kept_src, kept_dst], dtype=torch.long)

    def _expand_node_ids_by_hops(
        self,
        edge_index: torch.Tensor,
        core_node_ids: torch.Tensor,
        hops: int,
    ) -> torch.Tensor:
        hops = int(hops)
        if hops <= 0 or core_node_ids.numel() == 0 or edge_index.numel() == 0:
            return core_node_ids

        selected = {int(x) for x in core_node_ids.tolist()}
        frontier = set(selected)
        src = edge_index[0].tolist()
        dst = edge_index[1].tolist()

        for _ in range(hops):
            if not frontier:
                break
            next_frontier = set()
            for s, d in zip(src, dst):
                s = int(s)
                d = int(d)
                if s in frontier and d not in selected:
                    next_frontier.add(d)
                if d in frontier and s not in selected:
                    next_frontier.add(s)
            selected.update(next_frontier)
            frontier = next_frontier

        return torch.tensor(sorted(selected), dtype=torch.long)

    def _edge_index_for_node_ids(self, city_graph: Dict[str, Any], node_ids: torch.Tensor) -> torch.Tensor:
        if self.graph_mode == "complete":
            n = int(node_ids.numel())
            if n <= 1:
                return torch.zeros((2, 0), dtype=torch.long)
            src = torch.arange(n).repeat_interleave(n)
            dst = torch.arange(n).repeat(n)
            keep = src != dst
            return torch.stack([src[keep], dst[keep]], dim=0)

        edge_index_city = city_graph["edge_index_intersects"]
        return self._filter_city_edges(edge_index_city, node_ids)

    def _build_graph_from_node_ids(
        self,
        *,
        city_graph: Dict[str, Any],
        node_ids: torch.Tensor,
        patch_iris: torch.Tensor,
        static_dim: int,
        city_idx: int,
        date_idx: int,
        i: int,
        j: int,
    ):
        from tsl.data import Data
        patch_node_idx = torch.full(
            (self.patch_size * self.patch_size,),
            -1,
            dtype=torch.long,
        )

        if node_ids.numel() == 0:
            static_x = torch.zeros((0, static_dim), dtype=torch.float32)
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        else:
            static_city_x = city_graph["node_static_x"]
            static_x = static_city_x[node_ids].float()
            valid_mask = patch_iris >= 0
            if valid_mask.any():
                positions = torch.searchsorted(node_ids, patch_iris[valid_mask])
                patch_node_idx[valid_mask] = positions.long()
            edge_index = self._edge_index_for_node_ids(city_graph, node_ids)

        return Data(
            x=static_x,
            edge_index=edge_index,
            node_ids=node_ids,
            patch_node_idx=patch_node_idx.view(self.patch_size, self.patch_size),
            num_nodes=int(node_ids.numel()),
            city_idx=int(city_idx),
            date_idx=int(date_idx),
            anchor_i=int(i),
            anchor_j=int(j),
        )

    def _build_sample_graphs(self, city_idx: int, date_idx: int, i: int, j: int) -> Tuple[Data, Data]:
        city_graph = self.graph_store[str(city_idx)]
        n_cols = int(city_graph["n_cols"])
        static_city_x = city_graph["node_static_x"]
        static_dim = int(static_city_x.shape[1]) if static_city_x.dim() == 2 else 0

        tile_to_node_id = city_graph["tile_to_node_id"].reshape(int(city_graph["n_rows"]), n_cols)
        patch_iris = tile_to_node_id[i : i + self.patch_size, j : j + self.patch_size].reshape(-1)
        valid = patch_iris[patch_iris >= 0]

        core_node_ids = torch.unique(valid, sorted=True) if valid.numel() > 0 else torch.zeros((0,), dtype=torch.long)
        context_node_ids = self._expand_node_ids_by_hops(
            city_graph["edge_index_intersects"],
            core_node_ids,
            self.graph_context_hops,
        )
        dynamic_graph = self._build_graph_from_node_ids(
            city_graph=city_graph,
            node_ids=core_node_ids,
            patch_iris=patch_iris,
            static_dim=static_dim,
            city_idx=city_idx,
            date_idx=date_idx,
            i=i,
            j=j,
        )
        condition_graph = self._build_graph_from_node_ids(
            city_graph=city_graph,
            node_ids=context_node_ids,
            patch_iris=patch_iris,
            static_dim=static_dim,
            city_idx=city_idx,
            date_idx=date_idx,
            i=i,
            j=j,
        )
        return dynamic_graph, condition_graph

    def __getitem__(self, idx: int):
        city_idx, date_idx, i, j = self.samples[idx]
        city = self.city_names[city_idx]
        date = self.city_dates[city][date_idx]

        traffic_arr, insee_arr = self._get_city_arrays(city_idx)

        # Direct Zarr slicing: [n_days, t_len, n_services, H, W] -> [t_len, n_services, H, W]
        traffic_patch_np = np.asarray(
            traffic_arr[
                date_idx,
                :,
                :,
                i : i + self.patch_size,
                j : j + self.patch_size,
            ],
            dtype=np.float32,
        )
        traffic_patch = torch.as_tensor(traffic_patch_np, dtype=torch.float32)
        traffic_patch = self._apply_normalization(
            traffic_patch,
            use_log=self.log_transform,
            scale_type=self.scaling,
        )

        insee_h = self.patch_size + 2 * self.insee_frame_offset
        insee_w = self.patch_size + 2 * self.insee_frame_offset
        insee_patch_np = np.asarray(
            insee_arr[
                :,
                i : i + insee_h,
                j : j + insee_w,
            ],
            dtype=np.float32,
        )
        insee_patch = torch.as_tensor(insee_patch_np, dtype=torch.float32)

        metadata = {
            "city": city,
            "date": date,
            "coords": (int(i), int(j)),
            "services": self.services_order,
            "insee_frame_offset": self.insee_frame_offset,
            "conditioning_source": self.conditioning_source,
            "context_channels": self.context_channels,
            "context_mapping_version": None,
            "stride": self.stride,
        }

        out = {
            "metadata": metadata,
            "x": traffic_patch.float(),
        }

        if self.return_insee_patch:
            out["context"] = insee_patch.float()
            out["insee"] = insee_patch.float()

        if self.return_graph:
            dynamic_graph, condition_graph = self._build_sample_graphs(city_idx, date_idx, i, j)
            out["dynamic_graph"] = dynamic_graph
            out["condition_graph"] = condition_graph

        return out
