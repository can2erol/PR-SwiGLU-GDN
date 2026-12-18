#!/usr/bin/env bash
#SBATCH --job-name=eval_1b
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=eval_1b_%j.log

# Evaluate all completed 1B-token checkpoints on WikiText-103, Single-Doc PG-19,
# FineWeb-Edu 16K position loss, 8-task EleutherAI lm-eval Zero-Shot, and RULER.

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

CKPT_DIR="${CKPT_DIR:-ckpts_unified_1b}"
OUT_JSON="${OUT_JSON:-results/1b_suite/fineweb_1b_benchmarks_seed42.json}"

if [ "$#" -gt 0 ]; then
  MODES=("$@")
else
  MODES=()
  for M in fw1b_ours_8b_full_v3 fw1b_ours_8b_no_foof fw1b_ours_8a_prior_rls fw1b_gated_deltanet_swa fw1b_transformer_pp fw1b_lact_vanilla fw1b_pr_swiglu_gdn fw1b_pr_swiglu_gdn_no_whitening fw1b_pr_gdn fw1b_prior_only_gdn fw1b_gated_deltanet fw1b_muon_lact fw1b_lact_muon; do
    if [ -f "${CKPT_DIR}/${M}_seed42.pt" ]; then
      MODES+=("${M}")
    fi
  done
fi

if [ "${#MODES[@]}" -eq 0 ]; then
  echo "No checkpoints found in ${CKPT_DIR}. Pass model run names explicitly or set CKPT_DIR." >&2
  exit 1
fi

python -u evaluate.py \
  --modes "${MODES[@]}" \
  --ckpt_dir "${CKPT_DIR}" \
  --window_size 256 \
  --zs_batch_size 64 \
  --pg19_docs 32 \
  --fineweb_pos_batches 32 \
  --ruler_trials_per_depth 10 \
  --skip_existing \
  --seed 42 \
  --out_json "${OUT_JSON}"
