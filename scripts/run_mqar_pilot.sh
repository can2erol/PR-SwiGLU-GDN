#!/usr/bin/env bash
#SBATCH --job-name=mqar_pilot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=mqar_pilot_%j.log

# 5-row Zoology MQAR component-isolation pilot isolating the deterministic-decay confound (T=256 -> 4096 16x OOD).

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

mkdir -p results/pilots

for LR_TAG in "1e-3:1e3" "3e-3:3e3"; do
  LR_VAL="${LR_TAG%%:*}"
  SUFFIX="${LR_TAG##*:}"
  python -u pilots/train_mqar.py \
    --modes abl_r0_gdn_rand abl_r1_det_decay abl_r2_w1_prior abl_r3_swiglu_basis abl_r4_diag_foof abl_r5_full_v3 \
    --steps 3000 --warmup 150 --lr "${LR_VAL}" \
    --num_kv_pairs 6 --vocab_size 32 --seq_len 256 \
    --attn_layer 3 \
    --seed 42 \
    --out_json "results/pilots/ablation_mqar_lr${SUFFIX}_seed42.json"
done
