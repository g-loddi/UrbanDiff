# OpenDiff NetMob Baseline

This directory contains the OpenDiff baseline adapted to the NetMob setting used in the paper.

Use:

```bash
python opendiff/diffusion_model/exe_netmob_parquet.py \
  --zarr-path data/opendiff/zarr/netmob_multiservice.zarr \
  --split-id 0 \
  --wandb-disabled
```

For all splits:

```bash
ZARR_PATH=data/opendiff/zarr/netmob_multiservice.zarr bash scripts/train/run_opendiff_all.sh
```
