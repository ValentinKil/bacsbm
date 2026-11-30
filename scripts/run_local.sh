#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
experiment="${1:-main}"
case "$experiment" in
  main) ;;
  truncation|kappa|cellwise|up_prior)
    : "${REFERENCE_RUN_DIR:?Set REFERENCE_RUN_DIR to the completed main synthetic run}"
    ;;
  *) echo "Unknown synthetic experiment: $experiment" >&2; exit 2 ;;
esac
REPS="${REPS:-1}"
if (( REPS < 1 )); then
  echo "REPS must be positive." >&2
  exit 2
fi

RUN_DIR="${RUN_DIR:-results/${experiment}_$(date +%Y%m%d_%H%M%S)}"
RUN_ID="${RUN_ID:-$(basename "$RUN_DIR")}"
GLOBAL_SEED="${GLOBAL_SEED:-12345}"
CSBM_PYTHON="${CSBM_PYTHON:-$(command -v python)}"
SLURM_SUBMIT_DIR="$PWD"
export RUN_DIR RUN_ID REPS GLOBAL_SEED CSBM_PYTHON SLURM_SUBMIT_DIR

manifest_args=(--out "${RUN_DIR}/run_manifest.json" --run-id "$RUN_ID"
  --replicates "$REPS" --global-seed "$GLOBAL_SEED")
if [[ "$experiment" == main ]]; then
  "$CSBM_PYTHON" -m benchmarks.write_run_manifest "${manifest_args[@]}"
  for scenario in 0 1 2 3 4 5; do
    for ((replicate=0; replicate<REPS; replicate++)); do
      SCENARIO_IDX="$scenario" REPLICATE="$replicate" bash scripts/run_slurm_worker.sh
    done
  done
  bash scripts/finalize_slurm.sh
else
  export EXPERIMENT_ID="$experiment"
  "$CSBM_PYTHON" -m benchmarks.write_extension_manifest "${manifest_args[@]}" \
    --experiment-id "$experiment" --reference-run-dir "$REFERENCE_RUN_DIR"
  tasks="$("$CSBM_PYTHON" -m benchmarks.extension_specs --experiment-id "$experiment" --list-tasks)"
  while read -r family scenario setting; do
    for ((replicate=0; replicate<REPS; replicate++)); do
      FAMILY_ID="$family" SCENARIO_IDX="$scenario" SETTING_ID="$setting" REPLICATE="$replicate" \
        bash scripts/run_slurm_extension_worker.sh
    done
  done <<< "$tasks"
  bash scripts/finalize_extension.sh
fi
