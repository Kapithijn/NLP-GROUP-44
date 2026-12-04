#!/bin/bash
#SBATCH --time=00:30:00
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
INSTRUCTION_TYPE="0-shot"
MODEL_NAME="${BASE_MODEL}"
FOLD=0
INPUT_PARAPHRASED_PATH="${PART3_DIR}/data/paraphrases/DipperParaphraser/${FOLD}/paraphrases_for_generation.pkl"
OUTPUT_PARAPHRASED_PATH="${PART3_DIR}/predictions/paraphrases"

echo "Executing python script"
# Generating the in-distribution paraphrased predictions
python3 "${PART3_DIR}/utils/generate.py" \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PARAPHRASED_PATH}" \
  --output_path "${OUTPUT_PARAPHRASED_PATH}"

date '+[%H:%M:%S-%d/%m/%y]'
