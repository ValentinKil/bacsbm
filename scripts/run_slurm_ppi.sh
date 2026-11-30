#!/usr/bin/env bash
#SBATCH --job-name=csbm_ppi
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --array=0-499%100
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR}"
CSBM_PYTHON="${CSBM_PYTHON:-$(command -v python)}"
REPS="${REPS:-100}"
replicate=$((SLURM_ARRAY_TASK_ID % REPS))
case $((SLURM_ARRAY_TASK_ID / REPS)) in
  0) args=(--dataset galaxies --prior-regime accurate --methods baselines) ;;
  1) args=(--dataset attributedqa --prior-regime accurate --methods baselines) ;;
  2) args=(--dataset galaxies --prior-regime accurate --methods bayes) ;;
  3) args=(--dataset attributedqa --prior-regime accurate --methods bayes) ;;
  4) args=(--dataset attributedqa --prior-regime bad --methods bayes --bad-prior-mean 0.45) ;;
  *) echo "Invalid PPI task: ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac

run_dir="${RUN_DIR:-results/ppi_${SLURM_ARRAY_JOB_ID}}"
"${CSBM_PYTHON}" -u -m applications.ppi.run_experiments "${args[@]}" \
  --repetitions "${REPS}" --global-seed "${GLOBAL_SEED:-1}" \
  --jobs 1 --shards "${REPS}" --shard-index "${replicate}" \
  --output-dir "${run_dir}/shards"
