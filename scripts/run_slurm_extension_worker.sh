#!/usr/bin/env bash
#SBATCH --job-name=csbm_extension
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G

set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"
CSBM_PYTHON="${CSBM_PYTHON:-$(command -v python)}"

replicate="${REPLICATE:-${SLURM_ARRAY_TASK_ID:?Set the replicate index}}"
out="${RUN_DIR}/raw/${FAMILY_ID}/scenario_${SCENARIO_IDX}/${SETTING_ID}/replicate_${replicate}.parquet"
"${CSBM_PYTHON}" -u -m benchmarks.run_benchmark \
  --out "${out}" \
  --scenario-idx "${SCENARIO_IDX}" \
  --shards "${REPS}" \
  --shard-idx "${replicate}" \
  --replicates 1 \
  --global-seed "${GLOBAL_SEED}" \
  --experiment-id "${EXPERIMENT_ID}" \
  --family-id "${FAMILY_ID}" \
  --setting-id "${SETTING_ID}" \
