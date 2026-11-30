#!/usr/bin/env bash
#SBATCH --job-name=csbm_ext_finalize
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
CSBM_PYTHON="${CSBM_PYTHON:-$(command -v python)}"

case "${EXPERIMENT_ID}" in
  truncation)
    "${CSBM_PYTHON}" -u -m benchmarks.postprocess_truncation "${RUN_DIR}"
    ;;
  cellwise)
    "${CSBM_PYTHON}" -u -m benchmarks.postprocess_cellwise "${RUN_DIR}"
    ;;
  kappa)
    "${CSBM_PYTHON}" -u -m benchmarks.postprocess_kappa "${RUN_DIR}"
    ;;
  up_prior)
    "${CSBM_PYTHON}" -u -m benchmarks.postprocess_up_prior "${RUN_DIR}"
    ;;
  *)
    echo "Unknown extension experiment: ${EXPERIMENT_ID}"
    exit 2
    ;;
esac
