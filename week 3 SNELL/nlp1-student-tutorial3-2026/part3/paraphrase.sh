#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

set -euo pipefail
# Slurm runs a copy of this script from its spool folder, so ask Slurm for the original path.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  SCRIPT_PATH="$(scontrol show job "${SLURM_JOB_ID}" | awk -F= '/ Command=/ {print $2; exit}')"
else
  SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
source "$(dirname -- "${SCRIPT_PATH}")/slurm_env.sh"

date '+[%H:%M:%S-%d/%m/%y]'
FOLD=0  
PARAPHRASE_MODEL="DipperParaphraser"
INPUT_PATH="${PART3_DIR}/data/cross_validation_sets.pkl"
OUTPUT_PATH="${PART3_DIR}/data/paraphrases"
NUM_SAMPLES_PER_CLASS=100

# paraphrase.py uses nltk's sent_tokenize, which needs the punkt_tab data
python3 -c "import nltk; nltk.download('punkt_tab', download_dir='${NLTK_DATA}', quiet=True)"

echo "Starting paraphrasing"
python3 "${PART3_DIR}/utils/paraphrase.py" \
  --paraphrase_model "${PARAPHRASE_MODEL}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_path "${OUTPUT_PATH}" \
  --num_samples_per_class "${NUM_SAMPLES_PER_CLASS}"

date '+[%H:%M:%S-%d/%m/%y]'
