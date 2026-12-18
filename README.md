# Prior-Reverting SwiGLU-GDN (`PR-SwiGLU-GDN` & `PR-GDN`)

Official PyTorch/Triton implementation for **Prior Reversion and Frozen Nonlinear Features for Gated DeltaNet** (Yale CPSC 7770 Final Project, Can Erol).

## Overview

Fast-weight and Test-Time Training (TTT) layers face a trade-off between online learner capacity and GPU kernel efficiency: Gated DeltaNet (GDN) runs at high chunkwise parallel throughput using linear keys while decaying its state toward zero, whereas online-MLP layers (such as LaCT) and second-order layers (such as MesaNet) sacrifice convexity, fine-grained parallelism, or solver simplicity.

Treating the unmodified Gated DeltaNet (`chunk_gated_delta_rule`) kernel as fixed hardware, we introduce **Prior-Reverting SwiGLU-GDN (`PR-SwiGLU-GDN`)** and its linear-key variant **`PR-GDN`** via three mechanisms outside the inner recurrence:

1. **Prior Reversion (`PR-GDN`):** Anchoring the per-token proximal objective to both $W_{t-1}$ and a learned prior $W_{1,0}$ relaxes memory toward $W_{1,0}$ instead of zero as past context decays. Decomposing $W_t = W_{1,0} + \Delta W_t$ compiles this update onto the unmodified zero-initialized GDN kernel via prior-centered value residuals $v_{\mathrm{res},t} = v_t - W_{1,0}\bar{\phi}_{k,t}$ and a prior readout skip $o_t = d_h^{-1/2}W_{1,0}\bar{\phi}_{q,t} + o_{\Delta,t}$.
2. **Frozen Residual SwiGLU Features:** Meta-learning a gated, cross-head-shared residual SwiGLU feature map ($U_0, U_2$) offline and freezing it at test time introduces nonlinear query/key features while keeping every token's online loss strictly quadratic in $W_t$.
3. **Chunk-Boundary Diagonal Whitening:** Causal lower-triangular accumulation of detached chunk key variance rescales per-coordinate variance at chunk boundaries ($C=64$) before $\ell_2$-renormalization onto $\mathbb{S}^{d_h - 1}$, equalizing coordinate scale while preserving the unit-norm key condition required by the unmodified GDN kernel.

---

## Repository Structure

```text
pr-swiglu-gdn/
├── src/
│   ├── pr_swiglu_gdn.py      # PR-SwiGLU-GDN, PR-SwiGLU-GDN w/o Whitening, and PR-GDN layers & LM
│   ├── models.py             # Unified ~166M iso-parameter model factory (ours + official fla/LaCT baselines)
│   ├── data.py               # Deterministic FineWeb-Edu 2M val cache & 1B uint16 training memmap pipeline
│   └── optim.py              # Canonical 2-group AdamW (_no_weight_decay respected) & cosine LR schedule
├── lact_llm/                 # Official Muon LaCT baseline package (Zhang et al., 2025)
├── train.py                  # Unified apples-to-apples FineWeb-Edu pretraining harness
├── evaluate.py               # Peer-reviewed benchmark suite (WT-103, single-doc PG-19, 8-task lm-eval ZS, RULER)
├── bench_hardware.py         # Isolated single-GPU training throughput, peak VRAM, and prefill latency benchmark
├── pilots/
│   └── train_mqar.py         # Synthetic Zoology MQAR 16x extrapolation & decay-init confound pilot
├── tests/
│   ├── test_pr_swiglu_gdn.py # Strict causality (0.0 leak), autograd, BF16 Prop. 1 equivalence, & 16K stability
│   └── test_suite_smoke.py   # End-to-end iso-parameter, RNG-parity, BF16 step, & 16K forward smoke test
├── scripts/                  # Portable bash / Slurm launchers for training, LR sweeps, eval, and hardware bench
└── results/                  # Verified JSON outputs & experiment ledger reproducing all paper tables
    ├── EXPERIMENTS.md
    ├── 1b_suite/             # 1B-token training metrics & audited benchmark suite outputs
    ├── hardware/             # Isolated single-H200 throughput, VRAM, and 2K-16K prefill latencies
    ├── lr_sweep/             # Single-H100 1,200-step (78.6M-token) learning-rate calibration sweep
    └── pilots/               # 1,000-step FineWeb-Edu & MQAR deterministic-decay confound isolation JSONs
```

---

## Installation

Requires Python $\ge 3.10$ and an NVIDIA GPU with CUDA $\ge 12.1$:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Quick Verification (Unit & Smoke Tests)

```bash
# 1. Verify strict chunk-boundary causality (leak == 0.0), autograd on all 12 TTT params,
#    BF16 Proposition-1 equivalence (<= 3.05e-4 vs. sequential FP32), and 16K forward stability:
python tests/test_pr_swiglu_gdn.py

# 2. Run 1-minute unified iso-parameter (~166M) & 16K extrapolation smoke test across all models:
python tests/test_suite_smoke.py
```

---

## Reproducing the 166M / 1B-Token Suite

Supported `--arch` identifiers (paper aliases and internal checkpoint IDs work interchangeably):
- `pr_swiglu_gdn` (`ours_8b_full_v3`) — **PR-SwiGLU-GDN** (`165.62M`, $d_{\mathrm{ff}}=1376$, $\mathrm{LR}=1.5\times 10^{-3}$)
- `pr_swiglu_gdn_no_whitening` (`ours_8b_no_foof`) — **PR-SwiGLU-GDN w/o Whitening** (`165.62M`, $d_{\mathrm{ff}}=1376$, $\mathrm{LR}=1.5\times 10^{-3}$)
- `pr_gdn` (`ours_8a_prior_rls`) — **PR-GDN** (`165.76M`, $d_{\mathrm{ff}}=1392$, $\mathrm{LR}=1.5\times 10^{-3}$)
- `gated_deltanet` (`gated_deltanet_swa`) — Official `fla` **Gated DeltaNet** (`165.88M`, $d_{\mathrm{ff}}=1408$, $\mathrm{LR}=1.5\times 10^{-3}$)
- `transformer_pp` — Official `fla` **Transformer++** (`165.69M`, $d_{\mathrm{ff}}=2176$, $\mathrm{LR}=1.2\times 10^{-3}$)
- `muon_lact` (`lact_vanilla`) — Official `lact_llm` **Muon LaCT** (`166.00M`, $d_{\mathrm{ff}}=2048$, $\mathrm{LR}=1.0\times 10^{-3}$)
- `mesanet` (`mesa_net_swa`) — Official `fla` **MesaNet** ($d_h=128$, `165.83M`, $d_{\mathrm{ff}}=2176$, $\mathrm{LR}=6.0\times 10^{-4}, \beta_2=0.98$)

### 1. Pretraining (1B FineWeb-Edu Tokens)
```bash
LR=1.5e-3 bash scripts/run_1b_train.sh pr_swiglu_gdn
LR=1.5e-3 bash scripts/run_1b_train.sh pr_gdn
LR=1.5e-3 bash scripts/run_1b_train.sh pr_swiglu_gdn_no_whitening
LR=1.5e-3 bash scripts/run_1b_train.sh gated_deltanet
LR=1.2e-3 bash scripts/run_1b_train.sh transformer_pp
LR=1.0e-3 bash scripts/run_1b_train.sh muon_lact
```

### 2. Full Evaluation Suite (WT-103, Single-Doc PG-19, 8-Task Zero-Shot, RULER 2K–16K)
```bash
bash scripts/run_1b_eval.sh
```

### 3. Isolated Single-GPU Hardware Benchmark (Throughput, VRAM, `labels=None` Prefill)
```bash
bash scripts/run_hardware_bench.sh
```

---

## Summary of 1B-Token Results (`seed=42`, ~166M Iso-Parameter Suite)

| Model | Params | FineWeb-Edu `2K / 8K / 16K` $\downarrow$ | WT-103 `2K` $\downarrow$ | PG-19 `2K / 16K` $\downarrow$ | ZS `Avg-8` $\uparrow$ | RULER `S-NIAH-1` EM (`2K/4K/8K/16K`) | RULER `S-NIAH-2` NLL (`2K/4K/8K/16K`) | H200 `Tok/s` $\uparrow$ |
|---|---:|---|---:|---|---:|---|---|---:|
| Transformer++ | 165.69M | 25.96 / 108.95 / 214.36 | 46.92 | 41.22 / 237.73 | 40.47% | 18% / 0% / 0% / 0% | **5.42** / 9.21 / 9.31 / 9.29 | **215.2k** |
| Muon LaCT | 166.00M | 26.69 / 26.76 / 27.88 | 51.89 | 40.75 / 47.49 | 40.31% | 6% / 0% / 0% / 0% | 6.53 / 8.26 / 8.15 / 8.05 | 72.1k |
| Gated DeltaNet | 165.88M | 24.57 / 24.40 / 24.75 | 46.41 | 37.89 / 41.72 | 40.75% | 10% / 4% / 0% / 2% | 6.52 / 7.23 / 8.08 / 8.37 | 183.2k |
| **PR-GDN** | 165.76M | 24.98 / 24.56 / 24.88 | 45.83 | **36.34 / 40.54** | 40.26% | **20% / 20% / 12% / 8%** | 6.47 / 7.07 / 7.86 / 8.43 | 159.9k |
| **PR-SwiGLU-GDN w/o Whitening** | 165.62M | 24.84 / 24.48 / 24.91 | 45.32 | 37.50 / 42.75 | 40.44% | 10% / 4% / 0% / 0% | 6.27 / 7.10 / 7.67 / 7.88 | 146.0k |
| **PR-SwiGLU-GDN** | **165.62M** | **24.55 / 24.28 / 24.67** | **44.84** | 37.34 / 41.93 | **40.92%** | 8% / 2% / 0% / 0% | 5.94 / **6.49 / 7.27 / 7.77** | 138.0k |

## Acknowledgments

Built upon [Flash Linear Attention (`fla`)](https://github.com/fla-org/flash-linear-attention) (Yang & Zhang) and the official [LaCT](https://arxiv.org/abs/2505.23884) codebase (`lact_llm`, Zhang et al., 2025).
