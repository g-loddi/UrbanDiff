#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_FILE="${CONFIG_FILE:-$ROOT_DIR/configs/model_config.json}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/run}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT/logs/run_opendiff_all}"
mkdir -p "$LOG_DIR" "$RUN_ROOT"

: "${ZARR_PATH:?ZARR_PATH is required, e.g. data/opendiff/zarr/netmob_multiservice.zarr}"

readarray -t _RUN_CFG < <(python - "$CONFIG_FILE" <<'PYCFG'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    cfg = json.load(f)
print(",".join(cfg["run_config"]["split_cities"]))
PYCFG
)

SPLIT_CITIES="${SPLIT_CITIES:-${_RUN_CFG[0]}}"
SEED="${SEED:-42}"
START_SPLIT="${START_SPLIT:-0}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-256}"
NUM_WORKERS="${NUM_WORKERS:-0}"
NSAMPLE="${NSAMPLE:-1}"
N_DATE_SHIFTS="${N_DATE_SHIFTS:-8}"
COMPUTE_METRICS="${COMPUTE_METRICS:-0}"
METRICS_REAL_ROOT="${METRICS_REAL_ROOT:-$ROOT_DIR/data/real_data_by_service_20cities}"

IFS=',' read -r -a split_city_array <<< "$SPLIT_CITIES"
END_SPLIT="${END_SPLIT:-$((${#split_city_array[@]} - 1))}"
WANDB_ARGS=(--wandb-disabled)
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  WANDB_ARGS=(--wandb-project "$WANDB_PROJECT")
  [[ -n "${WANDB_ENTITY:-}" ]] && WANDB_ARGS+=(--wandb-entity "$WANDB_ENTITY")
fi
METRIC_ARGS=()
[[ "$COMPUTE_METRICS" == "1" ]] && METRIC_ARGS+=(--compute-metrics)

for split_id in $(seq "$START_SPLIT" "$END_SPLIT"); do
  run_name="opendiff_netmob_multiservice_split_${split_id}_seed${SEED}"
  echo "[run_opendiff_all] $run_name"
  python "$ROOT_DIR/opendiff/diffusion_model/exe_netmob_parquet.py" \
    --zarr-path "$ZARR_PATH" \
    --split-id "$split_id" \
    --model-config "$CONFIG_FILE" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --nsample "$NSAMPLE" \
    --n-date-shifts "$N_DATE_SHIFTS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --run-root "$RUN_ROOT" \
    --metrics-real-root "$METRICS_REAL_ROOT" \
    --run-name "$run_name" \
    --wandb-run-name "$run_name" \
    "${METRIC_ARGS[@]}" \
    "${WANDB_ARGS[@]}" 2>&1 | tee "$LOG_DIR/$run_name.log"
done
