#!/bin/bash
#SBATCH --time=02:00:00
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
MODEL_NAME="${BASE_MODEL}"
INPUT_PATH="${PART3_DIR}/data/cross_validation_sets.pkl"
OUTPUT_DIR="${LORA_OUTPUT_DIR}"

echo "Starting fine-tuning"
python3 "${PART3_DIR}/utils/fine_tuning.py" \
  --model_name "${MODEL_NAME}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --per_device_train_batch_size 64 \
  --per_device_eval_batch_size 64 \
  --logging_steps 50 \
  --eval_steps 100

date '+[%H:%M:%S-%d/%m/%y]'
