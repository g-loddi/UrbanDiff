# Data Layout

Place the NetMob traffic files, NetMob grid geometries, and INSEE/R2C-IRIS inputs under `data/` using the layout below. The repository includes the code used to align NetMob cells with INSEE context and to build the derived Zarr and parquet artifacts consumed by the training and evaluation scripts.

## Source Inputs

NetMob traffic files are expected under one directory per city, service, and date:

```text
data/netmob_raw/<City>/<Service>/<YYYYMMDD>/<City>_<Service>_<YYYYMMDD>_DL.txt
```

Each traffic file is read as one row per NetMob tile, followed by the 96 quarter-hour measurements for that day.

Context and geometry inputs use these default paths:

```text
data/insee-plein.csv
data/geometries/netmob_grids/<City>.geojson
data/geometries/CONTOURS-IRIS_2-1__SHP__FRA_2021-01-01/CONTOURS-IRIS/...
```

The NetMob grid GeoJSON files must contain `tile_id`, and the IRIS shapefile must contain `CODE_IRIS`.

## UrbanDiff and AppShot Zarr

Default root: `data/zarr_data_28days_20cities/`

Expected files:

```text
dataset_manifest.pkl
sample_anchors.pkl
traffic.zarr/
insee.zarr/
```

`traffic.zarr/<city_key>/data` has shape `[n_days, 96, 4, H, W]`. `insee.zarr/<city_key>/data` stores the static raster context used by UrbanDiff and AppShot. The manifest defines city order, service order, normalization statistics, patch size, stride, and city Zarr keys.

`data/insee_data/` should contain one `<City>.csv` file per city listed in `configs/model_config.json`; the trainers use these filenames to validate split city names before training.

To rebuild these artifacts from the source inputs, instantiate `DatasetBuilderZarr` with the paths above and call `build_all()`:

```python
from config import DATASET_CONFIG
from dataset_zarr import DatasetBuilderZarr

builder = DatasetBuilderZarr(
    root_dir="data/netmob_raw",
    insee_dir=DATASET_CONFIG["insee_root"],
    dataset_root=DATASET_CONFIG["data_root"],
    city_dims=DATASET_CONFIG["city_dims"],
    patch_size=DATASET_CONFIG["patch_size"],
    stride=DATASET_CONFIG["stride"],
)
builder.build_all()
```

## Real Parquet Metrics

Default root: `data/real_data_by_service_20cities/`

Expected files use one parquet per city/service. Each file must contain:

```text
city, service, date, row, col, t00, t01, ..., t95
```

These files are used only for test metrics and plots.

## OpenDiff

Default root: `data/opendiff/zarr/netmob_multiservice.zarr`

The OpenDiff Zarr is built from aligned service parquet files and a cell embedding parquet with columns:

```text
city, row, col, emb_000, emb_001, ..., emb_127
```

Use `opendiff/diffusion_model/build_netmob_multiservice_zarr.py` when the OpenDiff Zarr needs to be rebuilt from the aligned parquet inputs.
