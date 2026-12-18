#!/usr/bin/env bash
#SBATCH --job-name=hw_bench
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=hw_bench_%j.log

# Isolated single-GPU training throughput, peak VRAM, and pure forward (labels=None) prefill benchmark.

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

BATCH_SIZE="${BATCH_SIZE:-16}"
OUT_JSON="${OUT_JSON:-results/hardware/hardware_benchmark_unified_clean.json}"
mkdir -p "$(dirname "${OUT_JSON}")"

python -u bench_hardware.py \
  --batch_size "${BATCH_SIZE}" \
  --out_json "${OUT_JSON}"
