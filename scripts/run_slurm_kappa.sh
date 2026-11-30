#!/usr/bin/env bash
#SBATCH --job-name=csbm_kappa_submit
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

REPS="${REPS:-100}"
GLOBAL_SEED="${GLOBAL_SEED:-12345}"
RUN_ID="${RUN_ID:-kappa_${SLURM_JOB_ID}}"
RUN_DIR="${RUN_DIR:-results/${RUN_ID}}"
REFERENCE_RUN_DIR="${REFERENCE_RUN_DIR:?Set REFERENCE_RUN_DIR to the completed main synthetic run}"
CSBM_PYTHON="${CSBM_PYTHON:-$(command -v python)}"
export CSBM_PYTHON RUN_ID RUN_DIR REPS GLOBAL_SEED

if (( REPS < 1 )); then
  echo "REPS must be a positive integer."
  exit 2
fi

mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/raw" logs
"${CSBM_PYTHON}" -m benchmarks.write_extension_manifest \
  --out "${RUN_DIR}/run_manifest.json" \
  --run-id "${RUN_ID}" \
  --experiment-id kappa \
  --replicates "${REPS}" \
  --global-seed "${GLOBAL_SEED}" \
  --reference-run-dir "${REFERENCE_RUN_DIR}"

task_list="$("${CSBM_PYTHON}" -m benchmarks.extension_specs --experiment-id kappa --list-tasks)"
tasks=()
while IFS= read -r task; do
  tasks+=("${task}")
done <<< "${task_list}"
task_count="${#tasks[@]}"
if (( task_count != 9 )); then
  echo "Expected exactly nine kappa worker arrays, found ${task_count}."
  exit 2
fi
per_array=66

job_ids=()
for task in "${tasks[@]}"; do
  read -r family_id scenario_idx setting_id <<< "${task}"
  task_dir="${RUN_DIR}/raw/${family_id}/scenario_${scenario_idx}/${setting_id}"
  mkdir -p "${task_dir}"
  job_id="$(EXPERIMENT_ID=kappa FAMILY_ID="${family_id}" \
    SCENARIO_IDX="${scenario_idx}" SETTING_ID="${setting_id}" sbatch --parsable \
    --array="0-$((REPS - 1))%${per_array}" \
    --output="${RUN_DIR}/logs/%x_%A_%a.out" \
    --error="${RUN_DIR}/logs/%x_%A_%a.err" \
    scripts/run_slurm_extension_worker.sh)"
  job_id="${job_id%%;*}"
  job_ids+=("${job_id}")
  echo "Submitted ${family_id}, scenario ${scenario_idx}, ${setting_id}: ${job_id}"
done

dependency="$(IFS=:; echo "${job_ids[*]}")"
final_job="$(EXPERIMENT_ID=kappa sbatch --parsable \
  --dependency="afterany:${dependency}" \
  --output="${RUN_DIR}/logs/%x_%j.out" \
  --error="${RUN_DIR}/logs/%x_%j.err" \
  scripts/finalize_extension.sh)"

echo "Run directory: ${RUN_DIR}"
echo "Worker arrays: ${task_count}; per-array cap: ${per_array}; aggregate cap <= $((task_count * per_array))"
echo "Validation/postprocessing job: ${final_job}"
