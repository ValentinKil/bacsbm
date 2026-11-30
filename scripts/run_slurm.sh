#!/usr/bin/env bash
#SBATCH --job-name=csbm_submit
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

REPS="${REPS:-1000}"
GLOBAL_SEED="${GLOBAL_SEED:-12345}"
MAX_CONCURRENT="${MAX_CONCURRENT:-100}"
RUN_ID="${RUN_ID:-synthetic_${SLURM_JOB_ID}}"
RUN_DIR="${RUN_DIR:-results/${RUN_ID}}"
CSBM_PYTHON="${CSBM_PYTHON:-$(command -v python)}"
export CSBM_PYTHON RUN_ID RUN_DIR REPS GLOBAL_SEED

if (( REPS < 1 || MAX_CONCURRENT < 1 )); then
  echo "REPS and MAX_CONCURRENT must be positive integers." >&2
  exit 2
fi

mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/raw" logs
"${CSBM_PYTHON}" -m benchmarks.write_run_manifest \
  --out "${RUN_DIR}/run_manifest.json" \
  --run-id "${RUN_ID}" \
  --replicates "${REPS}" \
  --global-seed "${GLOBAL_SEED}"

job_ids=()
for scenario_idx in 0 1 2 3 4 5; do
  mkdir -p "${RUN_DIR}/raw/scenario_${scenario_idx}"
  job_id="$(SCENARIO_IDX="${scenario_idx}" sbatch --parsable \
    --array="0-$((REPS - 1))%${MAX_CONCURRENT}" \
    --output="${RUN_DIR}/logs/%x_%A_%a.out" \
    --error="${RUN_DIR}/logs/%x_%A_%a.err" \
    scripts/run_slurm_worker.sh)"
  job_id="${job_id%%;*}"
  job_ids+=("${job_id}")
  echo "Submitted scenario ${scenario_idx}: ${job_id}"
done

dependency="$(IFS=:; echo "${job_ids[*]}")"
final_job="$(sbatch --parsable \
  --dependency="afterany:${dependency}" \
  --output="${RUN_DIR}/logs/%x_%j.out" \
  --error="${RUN_DIR}/logs/%x_%j.err" \
  scripts/finalize_slurm.sh)"

echo "Run directory: ${RUN_DIR}"
echo "Validation job: ${final_job}"
