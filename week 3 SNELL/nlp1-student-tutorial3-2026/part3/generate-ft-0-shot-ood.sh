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
INSTRUCTION_TYPE="0-shot"
MODEL_NAME="${BASE_MODEL}-ft-lora"
INPUT_OOD_PATH="${PART3_DIR}/data/ood_set.pkl"
OUTPUT_OOD_PATH="${PART3_DIR}/predictions/ood"
ADAPTER_PATH="${LORA_OUTPUT_DIR}"

echo "Executing python script"

# In order to generate the out-of-distribution predictions
if [[ ! -f "${INPUT_OOD_PATH}" ]]; then
  echo "OOD input not found: ${INPUT_OOD_PATH}" >&2
  exit 1
fi
python3 "${PART3_DIR}/utils/generate.py" \
  --fold "${FOLD}" \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_OOD_PATH}" \
  --output_path "${OUTPUT_OOD_PATH}" \
  --adapter_path "${ADAPTER_PATH}"

date '+[%H:%M:%S-%d/%m/%y]'
