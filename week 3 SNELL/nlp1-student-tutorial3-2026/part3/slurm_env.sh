#!/bin/bash
set -euo pipefail

PART3_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_HOME="$(cd -- "${PART3_DIR}/.." && pwd)"
VENV_PATH="${VENV_PATH:-${PROJECT_HOME}/.venv}"
LORA_OUTPUT_DIR="${LORA_OUTPUT_DIR:-${PART3_DIR}/lora-models}"
HF_HOME="${HF_HOME:-${PROJECT_HOME}/.cache/huggingface}"
NLTK_DATA="${NLTK_DATA:-${PROJECT_HOME}/.cache/nltk_data}"
# Model for every job; override per job, e.g. BASE_MODEL=qwen-0.5b-instruct sbatch part3/generate-0-shot.sh
BASE_MODEL="${BASE_MODEL:-qwen3-0.6b}"

if [[ ! -f "${VENV_PATH}/bin/activate" ]]; then
  echo "Virtual environment not found at ${VENV_PATH}; set VENV_PATH or create it there." >&2
  exit 1
fi

export PROJECT_HOME PART3_DIR VENV_PATH LORA_OUTPUT_DIR HF_HOME NLTK_DATA BASE_MODEL
source "${VENV_PATH}/bin/activate"
cd "${PROJECT_HOME}"
