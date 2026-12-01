# UrbanDiff Paper Reproducibility Code

This repository contains the code needed to reproduce the paper experiments for UrbanDiff, the AppShot baseline, and the OpenDiff baseline, including dataset preparation, training, generation, and evaluation.

## Repository Layout

- `train_urbandiff.py`: UrbanDiff training, checkpointing, generation, and optional local metrics.
- `train_appshot_gan.py`: AppShot baseline training, generation, and optional local metrics.
- `opendiff/diffusion_model/exe_netmob_parquet.py`: OpenDiff baseline adapted to the multiservice NetMob parquet/Zarr layout.
- `configs/model_config.json`: paper hyperparameters, split definition, dataset paths, and metric settings.
- `dataset_zarr.py`, `dataloader.py`: NetMob/INSEE preparation utilities and raster-context Zarr dataset reader used by UrbanDiff and AppShot.
- `metrics.py`, `compute_tstr.py`: metrics used for the paper tables.
- `scripts/train/`: optional multi-split launch scripts.
- `scripts/metrics/`: paper metric computation (`compute_paper_metrics.py`) and C-FID encoder training (`train_ts2vec_encoder.py`).

## Setup

Create an environment with either file below.

```bash
conda env create -f configs/environment.yml
conda activate urbandiff-paper
```

Or install into an existing environment.

```bash
pip install -r configs/requirements.txt
```

W&B is optional and disabled unless a project is passed explicitly. All default outputs are local under `run/`.

## Data

Place the required NetMob and INSEE inputs under `data/`; see `DATA.md` for the expected layout of source and derived artifacts. `dataset_zarr.py` contains the NetMob/INSEE preparation code used to build the Zarr tensors consumed by UrbanDiff and AppShot. The default derived paths are:

```text
data/zarr_data_28days_20cities/
data/real_data_by_service_20cities/
data/opendiff/zarr/netmob_multiservice.zarr
```

## UrbanDiff

Single split:

```bash
python train_urbandiff.py \
  --model urbandiff_3d1d \
  --split_id 0 \
  --wandb_disabled
```

All paper splits:

```bash
bash scripts/train/run_urbandiff_all.sh
```

Set `WANDB_PROJECT=<project>` to enable W&B logging.

## AppShot

Single split:

```bash
python train_appshot_gan.py \
  --split_id 0
```

All paper splits:

```bash
bash scripts/train/run_appshot_all.sh
```

Set `WANDB_PROJECT=<project>` to enable W&B logging.

## OpenDiff

Build the aligned multiservice OpenDiff Zarr from generated/real service parquet inputs when needed:

```bash
python opendiff/diffusion_model/build_netmob_multiservice_zarr.py \
  --traffic-root data/real_data_by_service_20cities \
  --embedding-path data/opendiff/embeddings/netmob_embeddings.parquet \
  --output data/opendiff/zarr/netmob_multiservice.zarr
```

Run one split:

```bash
python opendiff/diffusion_model/exe_netmob_parquet.py \
  --zarr-path data/opendiff/zarr/netmob_multiservice.zarr \
  --split-id 0 \
  --wandb-disabled
```

Run all paper splits:

```bash
ZARR_PATH=data/opendiff/zarr/netmob_multiservice.zarr bash scripts/train/run_opendiff_all.sh
```

## Metrics

To compute all the metrics reported in the paper for one generated test city, run:

```bash
python scripts/metrics/compute_paper_metrics.py \
  --gen_run_dir run/<run_name>/generated_data \
  --model_family urbandiff   # or appshot / opendiff
```

The city, seed, and split are inferred from the generated parquet files, and results are written to `run/<run_name>/paper_metrics/` (`paper_metrics.json` plus per-cell tables). The utility metric uses a train/test cell split shared by all models of a split, which is built from the UrbanDiff output: run the script on the UrbanDiff run of a split before AppShot and OpenDiff. The C-FID encoders must be trained first (see below).

Alternatively, pass `--compute_metrics` to the training/generation entrypoints to compute the test metrics right after parquet generation (all paper metrics except utility). The metric code reads real parquet files from `metrics_config.real_root` or from `--metrics_real_root`.

The metrics reported in the paper correspond to the following keys of the metric summary:

| Paper metric | Summary key |
| --- | --- |
| Energy distance | `energy` |
| C-FID<sub>cell</sub> | `ts2vec_fid` |
| C-FID<sub>city</sub> | `ts2vec_fid_pooled` |
| Spectral fidelity (PSD) | `psd_wasserstein` |
| Spatial autocorrelation | `autocorr_wd_hop1` |
| Utility ratio (TSTR/TRTR) | `utility_ratio` |

The code also reports additional diagnostics (e.g. RMSE, CRPS, DTW, JSD, MMD, NEMD, SSIM/PSNR) that are not used in the paper.

### Context-FID encoders

C-FID compares real and generated series in the embedding space of frozen TS2Vec encoders (Yue et al., 2022; installed as the `ts2vec` package from `configs/requirements.txt`). The encoder weights are not distributed; train them once on the real series of the ten evaluation cities, with the held-out `run_config.val_cities` used only for the validation loss (Appendix E, Table 5):

```bash
python scripts/metrics/train_ts2vec_encoder.py --name cell_d16 --output_dims 16 --n_epochs 20 --save_every_epochs 1
python scripts/metrics/train_ts2vec_encoder.py --name pooled_d320 --output_dims 320 --n_epochs 20 --save_every_epochs 1
```

The paper uses epoch 14 of the cell encoder and epoch 20 of the pooled encoder, i.e. `checkpoints/ts2vec/cell_d16/epochs/epoch_14` and `checkpoints/ts2vec/pooled_d320/epochs/epoch_20`, as set in `metrics_config.ts2vec_cell_encoder_dir` and `metrics_config.ts2vec_pooled_encoder_dir`. Metric computation stops with an error if these directories are missing; set `metrics_config.ts2vec_fid_enabled` to `false` to skip C-FID.

## Reproducibility Notes

The main experimental settings are centralized in `configs/model_config.json`, including model hyperparameters, leave-one-city-out splits, metric sampling sizes, and random seeds. The software environment is specified in `configs/environment.yml` and `configs/requirements.txt`.

The provided scripts in `scripts/train/` run the paper splits for UrbanDiff, AppShot, and OpenDiff. Generated outputs, checkpoints, tables, and plots are written under `run/` by default.

## Sanity Check

After creating one of the environments above, check that the entrypoints compile:

```bash
python -m py_compile train_urbandiff.py train_appshot_gan.py model.py metrics.py dataset_zarr.py dataloader.py \
  scripts/metrics/compute_paper_metrics.py scripts/metrics/train_ts2vec_encoder.py
```

## License

The code is released under the Creative Commons Attribution 4.0 International license; see `LICENSE`.
