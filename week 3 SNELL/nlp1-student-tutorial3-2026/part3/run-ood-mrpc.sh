#!/bin/bash
#SBATCH --job-name=ood-mrpc-qwen3
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  SCRIPT_PATH="$(scontrol show job "${SLURM_JOB_ID}" | awk -F= '/ Command=/ {print $2; exit}')"
else
  SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
source "$(dirname -- "${SCRIPT_PATH}")/slurm_env.sh"

date '+[%H:%M:%S-%d/%m/%y]'
python3 "${PART3_DIR}/run_ood_mrpc.py" \
  --device cuda \
  --batch-size 8
date '+[%H:%M:%S-%d/%m/%y]'
