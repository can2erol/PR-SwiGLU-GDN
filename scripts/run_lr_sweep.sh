#!/usr/bin/env bash
#SBATCH --job-name=lr_sweep
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=lr_sweep_%j.log

# Symmetric 1,200-step (78.6M-token) learning-rate calibration sweep for PR-SwiGLU-GDN and Gated DeltaNet.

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

DATA_DIR="${DATA_DIR:-data_cache}"
SWEEP_DIR="${SWEEP_DIR:-results/lr_sweep}"
mkdir -p "${DATA_DIR}" "${SWEEP_DIR}"

for ARCH in ours_8b_full_v3 gated_deltanet_swa; do
  for LR in 6e-4 1.0e-3 1.5e-3 2.2e-3 3.0e-3; do
    TAG="s1_${ARCH}_lr${LR}"
    OUT="${SWEEP_DIR}/${TAG}.json"
    if [ -f "${OUT}" ]; then
      echo "[skip] ${OUT} already exists."
      continue
    fi
    python -u train.py \
      --arch "${ARCH}" \
      --run_name "${TAG}" \
      --steps 1200 \
      --warmup 150 \
      --batch_size 16 \
      --grad_accum 2 \
      --seq_len 2048 \
      --lr "${LR}" \
      --weight_decay 0.1 \
      --log_every 200 \
      --eval_every 400 \
      --save_every 0 \
      --eval_batches 16 \
      --final_eval_batches 16 \
      --eval_lengths 2048 16384 \
      --val_cache_path "${DATA_DIR}/fineweb_val_2m_gpt2.pt" \
      --no_save_ckpt \
      --seed 42 \
      --out_json "${OUT}"
  done
done
