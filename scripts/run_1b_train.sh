#!/usr/bin/env bash
#SBATCH --job-name=fw1b_train
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=fw1b_%x_%j.log

# Portable 1B-token FineWeb-Edu pretraining launcher.
# Usage:
#   LR=1.5e-3 bash scripts/run_1b_train.sh pr_swiglu_gdn
#   LR=1.5e-3 sbatch --job-name=1b_gdn scripts/run_1b_train.sh gated_deltanet

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
elif [ -f "../.venv-cuda/bin/activate" ]; then
  if command -v module >/dev/null 2>&1; then
    module load PyTorch/2.9.1-foss-2024a-CUDA-12.8.0 2>/dev/null || true
  fi
  source ../.venv-cuda/bin/activate
fi
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

ARCH="${1:?Must specify architecture (e.g. pr_swiglu_gdn, pr_gdn, pr_swiglu_gdn_no_whitening, gated_deltanet, transformer_pp, muon_lact, mesanet)}"
TOTAL_TOKENS="${2:-1000000000}"
SEED="${3:-42}"
LR="${LR:-1.5e-3}"
BETA2="${BETA2:-0.95}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
CHUNK_SIZE="${CHUNK_SIZE:-64}"
DATA_DIR="${DATA_DIR:-data_cache}"
CKPT_DIR="${CKPT_DIR:-ckpts_unified_1b}"
OUT_DIR="${OUT_DIR:-results/1b_suite}"

mkdir -p "${DATA_DIR}" "${CKPT_DIR}" "${OUT_DIR}"

python -u train.py \
  --arch "${ARCH}" \
  --run_name "fw1b_${ARCH}" \
  --total_tokens "${TOTAL_TOKENS}" \
  --batch_size "${BATCH_SIZE}" \
  --grad_accum "${GRAD_ACCUM}" \
  --seq_len 2048 \
  --chunk_size "${CHUNK_SIZE}" \
  --lr "${LR}" \
  --beta2 "${BETA2}" \
  --weight_decay 0.1 \
  --log_every 250 \
  --eval_every 2500 \
  --save_every 2500 \
  --eval_batches 16 \
  --final_eval_batches 16 \
  --eval_lengths 2048 4096 8192 16384 \
  --val_cache_path "${DATA_DIR}/fineweb_val_2m_gpt2.pt" \
  --train_cache_path "${DATA_DIR}/fineweb_train_1b_gpt2.bin" \
  --save_ckpt_dir "${CKPT_DIR}" \
  --resume \
  --seed "${SEED}" \
  --out_json "${OUT_DIR}/fineweb_1b_${ARCH}_seed${SEED}.json"
