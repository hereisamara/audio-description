#!/usr/bin/env bash
# Set account/partition with sbatch -A ACCOUNT -p PARTITION for your allocation.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=thai-audio
#SBATCH --output=thai-audio.%j.out
#SBATCH --error=thai-audio.%j.err
set -euo pipefail
if [[ $# -ne 1 ]]; then
  echo "Usage: sbatch -A ACCOUNT -p compute $0 /absolute/path/to/manifest.json" >&2
  exit 2
fi
module load Mamba/23.11.0-0
repo_dir=${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
conda_env=${CONDA_ENV:-thai-audio}
cd "$repo_dir"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
conda run --no-capture-output -n "$conda_env" python scripts/youtube_thai_pipeline.py \
  --manifest "$1" --stage analyze --models-dir "${MODELS_DIR:-$repo_dir/models}" \
  --threads "${SLURM_CPUS_PER_TASK:-4}"
