#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_FILE="${CONFIG_FILE:-$ROOT_DIR/configs/model_config.json}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/run}"
LOG_DIR="${LOG_DIR:-$RUN_ROOT/logs/run_urbandiff_all}"
mkdir -p "$LOG_DIR" "$RUN_ROOT"

readarray -t _RUN_CFG < <(python - "$CONFIG_FILE" <<'PYCFG'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    cfg = json.load(f)
rc = cfg["run_config"]
print(",".join(rc["split_cities"]))
print(str(rc.get("train_val_ratio", 1.0)))
print(str(rc.get("train_val_cap_per_city", 2100)))
print(",".join(rc.get("val_cities", [])))
val_cap = rc.get("val_cap_per_city", "")
print("" if val_cap is None else str(val_cap))
PYCFG
)

SPLIT_CITIES="${SPLIT_CITIES:-${_RUN_CFG[0]}}"
TRAIN_VAL_RATIO="${TRAIN_VAL_RATIO:-${_RUN_CFG[1]}}"
TRAIN_VAL_CAP_PER_CITY="${TRAIN_VAL_CAP_PER_CITY:-${_RUN_CFG[2]}}"
VAL_CITIES="${VAL_CITIES:-${_RUN_CFG[3]}}"
VAL_CAP_PER_CITY="${VAL_CAP_PER_CITY:-${_RUN_CFG[4]}}"
SEED="${SEED:-42}"
START_SPLIT="${START_SPLIT:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"

IFS=',' read -r -a split_city_array <<< "$SPLIT_CITIES"
END_SPLIT="${END_SPLIT:-$((${#split_city_array[@]} - 1))}"
VAL_ARGS=()
[[ -n "$VAL_CITIES" ]] && VAL_ARGS+=(--val_cities "$VAL_CITIES")
[[ -n "$VAL_CAP_PER_CITY" ]] && VAL_ARGS+=(--val_cap_per_city "$VAL_CAP_PER_CITY")
WANDB_ARGS=(--wandb_disabled)
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  WANDB_ARGS=(--wandb_project "$WANDB_PROJECT")
  [[ -n "${WANDB_ENTITY:-}" ]] && WANDB_ARGS+=(--wandb_entity "$WANDB_ENTITY")
fi

run_cmd() {
  local run_name="$1"
  local log_file="$2"
  shift 2
  echo "[run_urbandiff_all] $run_name"
  if [[ "$CONTINUE_ON_ERROR" == "1" ]]; then
    set +e
    "$@" 2>&1 | tee "$log_file"
    local status=${PIPESTATUS[0]}
    set -e
    [[ "$status" -eq 0 ]] || echo "[run_urbandiff_all] FAILED $run_name status=$status"
  else
    "$@" 2>&1 | tee "$log_file"
  fi
}

for split_id in $(seq "$START_SPLIT" "$END_SPLIT"); do
  run_name="urbandiff_3d1d_split_${split_id}_seed${SEED}"
  run_cmd "$run_name" "$LOG_DIR/$run_name.log" \
    python "$ROOT_DIR/train_urbandiff.py" \
      --model urbandiff_3d1d \
      --split_cities "$SPLIT_CITIES" \
      --split_id "$split_id" \
      --train_val_ratio "$TRAIN_VAL_RATIO" \
      --train_val_cap_per_city "$TRAIN_VAL_CAP_PER_CITY" \
      "${VAL_ARGS[@]}" \
      --seed "$SEED" \
      --run_root "$RUN_ROOT" \
      --wandb_run_name "$run_name" \
      "${WANDB_ARGS[@]}"
done
