#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-configs/ofl_trim.yaml}
LOG_ROOT=${2:-logs/ofl_trim_run}
REPORT=${3:-reports/tmp/ofl_trim_results.json}

variants=(ofl ofl_reach_only coverage_ose)
phases=(pretrain finetune)

mkdir -p "$LOG_ROOT" "$(dirname "$REPORT")"

echo "[run_ofl_trim_suite] training variants: ${variants[*]}" >&2
python3 train_ofl.py --config-path "$CONFIG" --output-dir "$LOG_ROOT"

for variant in "${variants[@]}"; do
  for phase in "${phases[@]}"; do
    mapfile -t models < <(find "$LOG_ROOT" -type f -name "ppo_${variant}_${phase}.zip" | sort)
    for model_path in "${models[@]}"; do
      if [[ -f "$model_path" ]]; then
        echo "[run_ofl_trim_suite] eval ${variant} ${phase} -> $model_path" >&2
        python3 eval_zero_shot.py \
          --model-path "$model_path" \
          --config-path "$CONFIG" \
          --variant "$variant" \
          --phase "$phase"
      fi
    done
  done
done

variant_args=()
for variant in "${variants[@]}"; do
  variant_args+=(--variants "$variant")
done

python3 scripts/aggregate_ofl_xs.py \
  --log-dir "$LOG_ROOT" \
  --output-path "$REPORT" \
  "${variant_args[@]}"

echo "[run_ofl_trim_suite] complete." >&2
echo "  logs    : $LOG_ROOT"
echo "  report  : $REPORT"
