#!/usr/bin/env bash
#SBATCH --job-name=csbm_finalize
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
CSBM_PYTHON="${CSBM_PYTHON:-$(command -v python)}"

"${CSBM_PYTHON}" -u -m benchmarks.postprocess_synthetic "${RUN_DIR}" --replicates "${REPS}"
