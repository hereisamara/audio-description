#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=khayab-eval
#SBATCH --output=khayab-eval.%j.out
#SBATCH --error=khayab-eval.%j.err
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo 'Usage: sbatch -A ACCOUNT -p compute scripts/submit_lanta_khayab_eval.sh DATASET [OUTPUT_DIR]' >&2
  exit 2
fi
module load Mamba/23.11.0-0
repo_dir=${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$repo_dir"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
conda run --no-capture-output -n "${CONDA_ENV:-thai-audio}" \
  python scripts/run_khayab_eval.py --dataset "$1" \
  --output-dir "${2:-$repo_dir/outputs/khayab-eval-12}" \
  --models-dir "${MODELS_DIR:-$repo_dir/models}" --threads "${SLURM_CPUS_PER_TASK:-4}"
