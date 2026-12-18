# -*- coding: utf-8 -*-
"""
Prior-Reverting SwiGLU-GDN (PR-SwiGLU-GDN) and Linear-Key PR-GDN Causal Language Models.

Implements the sequence mixers and 9:3 hybrid causal LM evaluated in:
  "Prior Reversion and Frozen Nonlinear Features for Gated DeltaNet"

Paper-to-code mapping (see `FusedSwiGLURLSMixerV3`, enabled by `fused_rls_v3=True`):
  - Prior-reverting online update & residual compilation (Section 2.1, Eqs. 1-3, Proposition 1):
      `_batched_apply_w1_prior` (`w1_shared`, `w1_out_scale` u_h, `w1_in_scale` r_h) +
      unmodified `fla.ops.gated_delta_rule.chunk_gated_delta_rule` on `v_res = v - W_{1,0} bar_phi_k`
      with readout skip `o = d_h^{-1/2} W_{1,0} bar_phi_q + o_delta`.
  - Frozen residual SwiGLU feature map (Section 2.2, Eq. 4):
      `_batched_residual_swiglu_basis` (`w0` -> U_0, `w2` -> U_2, `s0`, `s2`, `swiglu_alpha` -> alpha_h).
  - Chunk-boundary diagonal whitening & parallel lower-triangular scan (Section 2.2, Eqs. 5-6;
    Appendix B.2, Eq. 7 & Algorithm 1):
      `_causal_precision_scale` (`log_rls_lambda` -> lambda_h, `p_power_raw` -> p_h).
  - 9:3 Hybrid backbone (~166M iso-parameter suite, Appendix C.1, Table 4):
      9 recurrent layers interleaved with 3 sliding-window attention layers at indices [3, 7, 11]
      (W=256), with `d_ff=1376` (`PR-SwiGLU-GDN` & `w/o Whitening`, 165.62M) and `d_ff=1392` (`PR-GDN`, 165.76M).

Earlier experimental prototypes (`SwiGLURLSMixer`, `FusedSwiGLURLSMixer`, `FusedSwiGLURLSMixerV2`) are
retained in this module for reproducibility of the Phase-1 pilot checkpoints documented in `results/EXPERIMENTS.md`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers.modeling_outputs import CausalLMOutputWithPast

from fla.layers.attn import Attention
from fla.modules.convolution import causal_conv1d
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.modules.activations import swiglu as fla_swiglu
from fla.modules.norm.l2norm import l2_norm as fla_l2_norm
from fla.modules import (
    FusedCrossEntropyLoss,
    FusedLinearCrossEntropyLoss,
    FusedRMSNormGated,
    GatedMLP,
    RMSNorm,
    ShortConvolution,
)

from lact_llm.lact_model.ttt_operation import (
    block_causal_lact_swiglu_rls,
    l2_norm,
)


def inv_softplus(x: float) -> float:
    return x + math.log(-math.expm1(-x))


@dataclass
class HybridSwiGLURLSConfig:
    vocab_size: int = 50257
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_heads: int = 6
    head_dim: int = 128
    expand_v: float = 2.0
    inter_multi: float = 1.0
    chunk_size: int = 64
    conv_size: int = 4
    rls_init_lambda: float = 0.1
    base_lr: float = 0.001
    safe_diag: bool = True
    primal_dual: bool = False    # [Change #4] Scale-matched Primal-Dual C=64 Kalman-WY + RMS Q/K
    use_log_decay: bool = False  # [Change #5A] Multi-timescale per-token log-decay g_t <= 0
    fused_rls: bool = False      # [Change #5B] Prior-centered Residual Nonlinear SwiGLU-RLS + Causal Precision on fused Triton WY
    fused_rls_v2: bool = False   # [Change #6] Low-rank SwiGLU+Prior + Smooth Scalar RLS Gain + Householder beta in (0,2) + Fused QKV Conv
    fused_rls_v3: bool = False   # [Change #7] Cross-head shared full-rank SwiGLU+Prior + stop-grad Diagonal-FOOF + beta in (0,1) + fused QKV conv
    use_det_decay: bool = True   # Component-isolation toggle: deterministic multi-timescale A_log/dt_bias (False => random GDN init)
    use_swiglu_basis: bool = True  # Component-isolation toggle: frozen residual SwiGLU map Eq. 4 (False => linear l2 features, PR-GDN)
    use_w1_prior: bool = True    # Component-isolation toggle: prior reversion W_{1,0} Prop. 1 (False => zero-decaying W_{1,0}=0)
    use_diag_foof: bool = True   # Component-isolation toggle: chunk-boundary diagonal whitening Eqs. 5-7 (False => w/o Whitening)
    decay_seed: int = 42         # Isolated RNG seed for random A_log/dt_bias init so ablations share identical decay draws
    swiglu_alpha_init: float = 0.1  # Initial gate alpha_h on residual SwiGLU map Eq. 4
    w1_prior_init_std: float = 0.01 # Initial std multiplier on 1/sqrt(d_h) for Proposition 1 prior W_{1,shared}
    ttt_rank: int = 32           # Bottleneck rank for Change #6 factorized SwiGLU basis & Bayesian prior
    allow_neg_eigval: bool = True  # Over-relaxed Householder Bayesian RLS beta in (0, 2) for Change #6
    intermediate_size: int = 1280
    attn_layers: List[int] = field(default_factory=lambda: [3, 7, 11])
    num_attn_heads: int = 12
    window_size: int = 256
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2048
    norm_eps: float = 1e-6
    initializer_range: float = 0.02
    fuse_cross_entropy: bool = True


class SwiGLURLSMixer(nn.Module):
    """Dedicated Nonlinear SwiGLU Fast-Weight MLP trained online via Bayesian Leaky-RLS."""

    def __init__(self, config: HybridSwiGLURLSConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_k_dim = config.head_dim
        self.head_v_dim = int(config.head_dim * config.expand_v)
        self.d_h = int(self.head_k_dim * config.inter_multi)
        self.key_dim = self.num_heads * self.head_k_dim
        self.value_dim = self.num_heads * self.head_v_dim
        self.chunk_size = config.chunk_size
        self.safe_diag = config.safe_diag
        self.primal_dual = config.primal_dual
        self.use_log_decay = config.use_log_decay
        self.conv_size = config.conv_size
        self.layer_idx = layer_idx

        # Dedicated projections (no QKV sharing with SWA)
        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self.q_conv = ShortConvolution(
            hidden_size=self.key_dim,
            kernel_size=config.conv_size,
            bias=False,
            activation="silu",
        )
        self.k_conv = ShortConvolution(
            hidden_size=self.key_dim,
            kernel_size=config.conv_size,
            bias=False,
            activation="silu",
        )
        self.v_conv = ShortConvolution(
            hidden_size=self.value_dim,
            kernel_size=config.conv_size,
            bias=False,
            activation="silu",
        )

        # Full-rank meta-learned Nonlinear SwiGLU fast-weight basis & readout prior
        self.w0 = nn.Parameter(
            torch.randn(self.num_heads, self.d_h, self.head_k_dim) / math.sqrt(self.head_k_dim)
        )
        self.w2 = nn.Parameter(
            torch.randn(self.num_heads, self.d_h, self.head_k_dim) / math.sqrt(self.head_k_dim)
        )
        self.w1 = nn.Parameter(
            torch.randn(self.num_heads, self.head_v_dim, self.d_h) / math.sqrt(self.d_h)
        )

        # Per-token RLS learning rate (only lr1 used for frozen-basis readout RLS)
        self.lr_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
        self.base_lr_inv = inv_softplus(config.base_lr)

        # Forgetting gate: either multi-timescale per-token log-decay (Change #5A) or sigmoid gamma
        if self.use_log_decay:
            self.a_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
            # Geometrically spaced A across heads: half-lives from ~3,465 tokens (H0) down to ~7 tokens (H5)
            A_init = torch.logspace(math.log10(0.02), math.log10(10.0), self.num_heads, dtype=torch.float32)
            self.A_log = nn.Parameter(torch.log(A_init))
            self.dt_bias = nn.Parameter(torch.full((self.num_heads,), inv_softplus(0.01), dtype=torch.float32))
            self.gamma_bias_init = None
        else:
            gamma_256 = 1.0 / (1.0 + math.exp(-3.0))  # sigmoid(3.0) ~= 0.95257
            gamma_chunk = gamma_256 ** (config.chunk_size / 256.0)
            self.gamma_bias_init = math.log(gamma_chunk / (1.0 - gamma_chunk))
            self.gamma_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
            nn.init.constant_(self.gamma_proj.bias, self.gamma_bias_init)

        # Bayesian prior precision lambda > 0
        self.log_rls_lambda = nn.Parameter(
            torch.full((self.num_heads, 1, 1), inv_softplus(config.rls_init_lambda))
        )

        self.o_norm = FusedRMSNormGated(
            hidden_size=self.head_v_dim,
            eps=config.norm_eps,
            activation="swish",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, None, None]:
        B, T, _ = hidden_states.shape

        q, _ = self.q_conv(x=self.q_proj(hidden_states), cache=None, output_final_state=False)
        k, _ = self.k_conv(x=self.k_proj(hidden_states), cache=None, output_final_state=False)
        v, _ = self.v_conv(x=self.v_proj(hidden_states), cache=None, output_final_state=False)

        q = rearrange(q, "b t (h d) -> (b h) t d", h=self.num_heads)
        k = rearrange(k, "b t (h d) -> (b h) t d", h=self.num_heads)
        v = rearrange(v, "b t (h d) -> (b h) t d", h=self.num_heads)

        q = l2_norm(q)
        k = l2_norm(k)
        if self.primal_dual:
            qk_rms_scale = math.sqrt(self.head_k_dim)
            q = q * qk_rms_scale
            k = k * qk_rms_scale

        fw_w0 = self.w0.repeat(B, 1, 1).to(torch.float32)
        fw_w1 = self.w1.repeat(B, 1, 1).to(torch.float32)
        fw_w2 = self.w2.repeat(B, 1, 1).to(torch.float32)

        lr1 = F.softplus(self.lr_proj(hidden_states).float() + self.base_lr_inv)
        lr1 = rearrange(lr1, "b t h -> (b h) t 1")

        if self.use_log_decay:
            a_val = F.softplus(self.a_proj(hidden_states).float() + self.dt_bias.float().view(1, 1, -1))
            g_tok = -torch.exp(self.A_log.float()).view(1, 1, -1) * a_val  # [B, T, H] <= 0
            log_decay = rearrange(g_tok, "b t h -> (b h) t 1")
            gamma = None
        else:
            gamma = torch.sigmoid(self.gamma_proj(hidden_states).float())
            gamma = rearrange(gamma, "b t h -> (b h) t 1")
            log_decay = None

        rls_lam = F.softplus(self.log_rls_lambda.float()).repeat(B, 1, 1)

        o = block_causal_lact_swiglu_rls(
            fw_w0,
            fw_w1,
            fw_w2,
            q,
            k,
            v,
            lr1,
            lr1,
            lr1,
            gamma=gamma,
            rls_lambda=rls_lam,
            chunk_size=self.chunk_size,
            use_muon=False,
            momentum=None,
            diag_precision=True,
            basis_mode="frozen",
            normalize_phi=False,
            safe_diag=self.safe_diag,
            intra_chunk_wy=self.primal_dual,
            log_decay=log_decay,
        )

        o = rearrange(o, "(b h) t d -> b t h d", b=B, h=self.num_heads)
        g = rearrange(self.g_proj(hidden_states), "b t (h d) -> b t h d", h=self.num_heads)
        o = self.o_norm(o, g)
        o = rearrange(o, "b t h d -> b t (h d)")
        o = self.o_proj(o)
        return o, None, None


class FusedSwiGLURLSMixer(nn.Module):
    """
    [Change #5B] Prior-Centered Residual Nonlinear SwiGLU Bayesian Leaky-RLS on Fused Triton WY.

    Algebraic exactness via prior-centered decomposition W_t = W_{1,0} + Delta_W_t:
      1. Residual Nonlinear SwiGLU feature basis:
           phi(x) = x_unit + alpha * (SiLU(W0 @ x_rms) * (W2 @ x_rms)) / sqrt(d_h)
         (starts at inf:1 SNR while learning nonlinear quadratic key warping beyond rank d_k).
      2. Strictly causal Bayesian precision preconditioning P_{c-1}^{-p}:
           tracks chunk-EMA SwiGLU activation curvature across the sequence so novel/rare
           directions receive higher Kalman gain than saturated directions.
      3. Exact prior-anchored residual & readout:
           v_res = v - W_{1,0} @ bar_phi_k
           o = (W_{1,0} @ bar_phi_q) * scale + chunk_gated_delta_rule(bar_phi_q, bar_phi_k, v_res, ...)
         Decays fast weights back to meta-learned SwiGLU prior W_{1,0} (not zero!) with
         exact token-by-token WY propagation across all chunk boundaries at Triton speed.
    """

    def __init__(self, config: HybridSwiGLURLSConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_k_dim = config.head_dim
        self.head_v_dim = int(config.head_dim * config.expand_v)
        self.d_h = int(self.head_k_dim * config.inter_multi)
        assert self.d_h == self.head_k_dim, (
            f"FusedSwiGLURLSMixer requires inter_multi=1.0 (d_h == head_k_dim), got d_h={self.d_h}, head_k_dim={self.head_k_dim}"
        )
        assert self.d_h == self.head_k_dim, "Residual SwiGLU basis requires inter_multi=1.0 (d_h == head_k_dim)."
        self.key_dim = self.num_heads * self.head_k_dim
        self.value_dim = self.num_heads * self.head_v_dim
        self.chunk_size = config.chunk_size
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self.q_conv = ShortConvolution(
            hidden_size=self.key_dim,
            kernel_size=config.conv_size,
            bias=False,
            activation="silu",
        )
        self.k_conv = ShortConvolution(
            hidden_size=self.key_dim,
            kernel_size=config.conv_size,
            bias=False,
            activation="silu",
        )
        self.v_conv = ShortConvolution(
            hidden_size=self.value_dim,
            kernel_size=config.conv_size,
            bias=False,
            activation="silu",
        )

        # Multi-timescale log-decay & per-token Kalman gain beta_t in (0, 1)
        self.a_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        A_init = torch.logspace(math.log10(0.05), math.log10(12.0), self.num_heads, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.A_log._no_weight_decay = True
        self.dt_bias = nn.Parameter(torch.full((self.num_heads,), inv_softplus(0.02), dtype=torch.float32))
        self.dt_bias._no_weight_decay = True

        # 1. Meta-learned Nonlinear SwiGLU basis (W0, W2) + learnable nonlinearity gate alpha
        self.w0 = nn.Parameter(
            torch.randn(self.num_heads, self.d_h, self.head_k_dim) / math.sqrt(self.head_k_dim)
        )
        self.w2 = nn.Parameter(
            torch.randn(self.num_heads, self.d_h, self.head_k_dim) / math.sqrt(self.head_k_dim)
        )
        self.swiglu_alpha = nn.Parameter(torch.full((self.num_heads,), 0.1, dtype=torch.float32))
        self.swiglu_alpha._no_weight_decay = True

        # 2. Meta-learned Bayesian Readout Prior W_{1,0} (initialized small to match v_conv scale)
        self.w1 = nn.Parameter(
            torch.randn(self.num_heads, self.head_v_dim, self.d_h) * (0.01 / math.sqrt(self.d_h))
        )

        # 3. Causal Bayesian Precision Preconditioning parameters
        self.log_rls_lambda = nn.Parameter(
            torch.full((self.num_heads,), inv_softplus(config.rls_init_lambda), dtype=torch.float32)
        )
        self.log_rls_lambda._no_weight_decay = True
        # p_power = 0.5 * sigmoid(p_power_raw) in (0, 0.5); init 0.0 -> 0.25
        self.p_power_raw = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.p_power_raw._no_weight_decay = True

        self.o_norm = FusedRMSNormGated(
            hidden_size=self.head_v_dim,
            eps=config.norm_eps,
            activation="swish",
        )

    def _residual_swiglu_basis(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, H, dk] -> phi: [B, T, H, dh]
        Batched cuBLAS GEMM across all B*T tokens in parallel (zero loop over T).
        """
        B, T, H, D = x.shape
        x_unit = fla_l2_norm(x)                                        # [B, T, H, D]
        x_rms = (x_unit * math.sqrt(D)).permute(2, 0, 1, 3).reshape(H, B * T, D)
        w0_t = self.w0.type_as(x_rms).transpose(1, 2)                  # [H, D, dh]
        w2_t = self.w2.type_as(x_rms).transpose(1, 2)                  # [H, D, dh]
        nl = F.silu(torch.bmm(x_rms, w0_t)) * torch.bmm(x_rms, w2_t)   # [H, B*T, dh]
        nl = nl.reshape(H, B, T, self.d_h).permute(1, 2, 0, 3)         # [B, T, H, dh]
        alpha = self.swiglu_alpha.view(1, 1, H, 1).type_as(x_unit)
        return x_unit + alpha * (nl * (1.0 / math.sqrt(self.d_h)))

    def _causal_precision_scale(
        self,
        phi_k: torch.Tensor,
        a_raw: torch.Tensor,
    ) -> torch.Tensor:
        """
        Strictly causal chunk-EMA Bayesian precision preconditioning scale [B, T, H, dh].
        Chunk c uses ONLY feature energy from chunks 0 .. c-1 (Chunk 0 sees uniform prior 1.0).
        """
        B, T, H, D = phi_k.shape
        C = self.chunk_size
        pad = (-T) % C
        with torch.amp.autocast("cuda", enabled=False):
            e_tok = phi_k.float().pow(2)                                # [B, T, H, D]
            g_tok = -torch.exp(self.A_log.float()).view(1, 1, H) * F.softplus(
                a_raw.float() + self.dt_bias.float().view(1, 1, H)
            )                                                           # [B, T, H] <= 0
            if pad > 0:
                e_tok = F.pad(e_tok, (0, 0, 0, 0, 0, pad))
                g_tok = F.pad(g_tok, (0, 0, 0, pad))
            n_chunks = e_tok.shape[1] // C
            e_chunk = e_tok.view(B, n_chunks, C, H, D).mean(dim=2)      # [B, n_c, H, D]
            gamma_chunk = torch.exp(
                g_tok.view(B, n_chunks, C, H).sum(dim=2).clamp(max=0.0)
            ).unsqueeze(-1)                                             # [B, n_c, H, 1]

            lam = F.softplus(self.log_rls_lambda.float()).view(1, H, 1) # [1, H, 1]
            p_cur = lam.expand(B, H, D)
            p_prev_list = []
            for c in range(n_chunks):
                p_prev_list.append(p_cur)
                gc = gamma_chunk[:, c]                                  # [B, H, 1]
                p_cur = gc * p_cur + (1.0 - gc) * lam + e_chunk[:, c]
            p_prev = torch.stack(p_prev_list, dim=1)                    # [B, n_c, H, D]
            p_rel = p_prev / (p_prev.mean(dim=-1, keepdim=True) + 1e-6) # [B, n_c, H, D]
            p_pow = (0.5 * torch.sigmoid(self.p_power_raw.float())).view(1, 1, H, 1)
            scale_c = (p_rel + 1e-4).pow(-p_pow)                        # [B, n_c, H, D]
            scale_t = scale_c.unsqueeze(2).expand(B, n_chunks, C, H, D).reshape(B, n_chunks * C, H, D)
            if pad > 0:
                scale_t = scale_t[:, :T]
        return scale_t.type_as(phi_k)

    def _apply_w1_prior(self, phi: torch.Tensor) -> torch.Tensor:
        """phi: [B, T, H, dh] -> W_{1,0} @ phi: [B, T, H, dv]."""
        B, T, H, dh = phi.shape
        phi_h = phi.permute(2, 0, 1, 3).reshape(H, B * T, dh)
        w1_t = self.w1.type_as(phi_h).transpose(1, 2)                   # [H, dh, dv]
        out = torch.bmm(phi_h, w1_t)                                    # [H, B*T, dv]
        return out.reshape(H, B, T, self.head_v_dim).permute(1, 2, 0, 3)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, None, None]:
        B, T, _ = hidden_states.shape

        q, _ = self.q_conv(x=self.q_proj(hidden_states), cache=None, output_final_state=False)
        k, _ = self.k_conv(x=self.k_proj(hidden_states), cache=None, output_final_state=False)
        v, _ = self.v_conv(x=self.v_proj(hidden_states), cache=None, output_final_state=False)

        q = rearrange(q, "b t (h d) -> b t h d", h=self.num_heads)
        k = rearrange(k, "b t (h d) -> b t h d", h=self.num_heads)
        v = rearrange(v, "b t (h d) -> b t h d", h=self.num_heads)

        # 1. Residual Nonlinear SwiGLU feature basis
        phi_q = self._residual_swiglu_basis(q)
        phi_k = self._residual_swiglu_basis(k)

        # 2. Strictly causal Bayesian precision preconditioning + unit-sphere normalization
        a_raw = self.a_proj(hidden_states)
        p_scale = self._causal_precision_scale(phi_k, a_raw)
        bar_phi_q = fla_l2_norm(phi_q * p_scale, output_dtype=q.dtype).contiguous()
        bar_phi_k = fla_l2_norm(phi_k * p_scale, output_dtype=k.dtype).contiguous()

        # 3. Exact prior-centered Bayesian Leaky-RLS via fused Triton WY kernel
        v_res = (v - self._apply_w1_prior(bar_phi_k)).to(v.dtype).contiguous()
        beta = self.b_proj(hidden_states)
        scale = self.d_h ** -0.5

        o_delta, _ = chunk_gated_delta_rule(
            q=bar_phi_q,
            k=bar_phi_k,
            v=v_res,
            g=a_raw,
            beta=beta,
            scale=scale,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False,
            state_v_first=True,
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            chunk_size=self.chunk_size,
        )
        o_prior = self._apply_w1_prior(bar_phi_q) * scale
        o = o_prior + o_delta

        g = rearrange(self.g_proj(hidden_states), "b t (h d) -> b t h d", h=self.num_heads)
        o = self.o_norm(o, g)
        o = rearrange(o, "b t h d -> b t (h d)")
        o = self.o_proj(o)
        return o, None, None


class FusedSwiGLURLSMixerV2(nn.Module):
    """
    [Change #6] Iso-Parameter High-Efficiency Nonlinear SwiGLU-RLS Mixer on Fused Triton WY:
      1. Factorized Residual Nonlinear SwiGLU Basis (rank r=32, batched Q+K in 3 cuBLAS calls):
         phi(x) = l2(x) + alpha * W_up(SiLU(W_0 x_rms) * (W_2 x_rms)) / sqrt(d_h)
      2. Smooth Strictly-Causal Scalar Bayesian Precision Novelty Gain (zero chunk jump, 128x less VRAM):
         beta_raw = b_proj(x) + eta_rls * log((||phi_k||^2 + lam) / (P_t + lam))
      3. Exact Prior-Centered Over-Relaxed Householder Bayesian Leaky-RLS (W_{1,0} = U_1 V_1^T, beta in (0,2)):
         W_tilde_t = gamma_t W_{t-1} + (1 - gamma_t) W_{1,0}
         W_t       = W_tilde_t + beta_t (v_t - W_tilde_t bar_phi_k_t) bar_phi_k_t^T
         o_t       = (1 / sqrt(d_h)) W_t bar_phi_q_t
      4. Fused QKV causal_conv1d (1 CUDA kernel per layer instead of 3).
    """

    def __init__(self, config: HybridSwiGLURLSConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_k_dim = config.head_dim
        self.head_v_dim = int(config.head_dim * config.expand_v)
        self.d_h = int(config.head_dim * config.inter_multi)
        assert self.d_h == self.head_k_dim, (
            f"FusedSwiGLURLSMixerV2 requires inter_multi=1.0, got d_h={self.d_h}, head_k_dim={self.head_k_dim}"
        )
        self.ttt_rank = config.ttt_rank
        self.allow_neg_eigval = config.allow_neg_eigval
        self.key_dim = self.num_heads * self.head_k_dim
        self.value_dim = self.num_heads * self.head_v_dim
        self.chunk_size = config.chunk_size
        self.conv_size = config.conv_size
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self.q_conv = ShortConvolution(
            hidden_size=self.key_dim, kernel_size=config.conv_size, bias=False, activation="silu"
        )
        self.k_conv = ShortConvolution(
            hidden_size=self.key_dim, kernel_size=config.conv_size, bias=False, activation="silu"
        )
        self.v_conv = ShortConvolution(
            hidden_size=self.value_dim, kernel_size=config.conv_size, bias=False, activation="silu"
        )

        # Multi-timescale log-decay & Kalman gain projections
        self.a_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        A_init = torch.logspace(math.log10(0.05), math.log10(12.0), self.num_heads, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.dt_bias = nn.Parameter(torch.full((self.num_heads,), inv_softplus(0.02), dtype=torch.float32))

        # 1. Factorized Residual Nonlinear SwiGLU basis (W0, W2, W_up) + per-head alpha
        r = self.ttt_rank
        self.w0 = nn.Parameter(torch.randn(self.num_heads, r, self.head_k_dim) / math.sqrt(self.head_k_dim))
        self.w2 = nn.Parameter(torch.randn(self.num_heads, r, self.head_k_dim) / math.sqrt(self.head_k_dim))
        self.w_up = nn.Parameter(torch.randn(self.num_heads, self.d_h, r) / math.sqrt(r))
        self.swiglu_alpha = nn.Parameter(torch.full((self.num_heads,), 0.15, dtype=torch.float32))

        # 2. Factorized Meta-Learned Bayesian Readout Prior W_{1,0} = U_1 @ V_1
        self.w1_v = nn.Parameter(torch.randn(self.num_heads, r, self.d_h) / math.sqrt(self.d_h))
        self.w1_u = nn.Parameter(torch.randn(self.num_heads, self.head_v_dim, r) * (0.05 / math.sqrt(r)))

        # 3. Smooth Strictly-Causal Scalar Bayesian Precision Novelty Gain
        self.log_rls_lambda = nn.Parameter(
            torch.full((self.num_heads,), inv_softplus(config.rls_init_lambda), dtype=torch.float32)
        )
        self.rls_novelty_scale = nn.Parameter(torch.full((self.num_heads,), 0.25, dtype=torch.float32))

        self.o_norm = FusedRMSNormGated(
            hidden_size=self.head_v_dim, eps=config.norm_eps, activation="swish"
        )

    def _batched_residual_swiglu_basis(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        q, k: [B, T, H, D] -> phi_qk: [B, 2*T, H, D]
        Batches q and k together into 3 tiny rank-r cuBLAS GEMMs + 1 fused Triton L2-norm.
        """
        B, T, H, D = q.shape
        qk = torch.cat([q, k], dim=1)                                  # [B, 2*T, H, D]
        qk_unit = fla_l2_norm(qk)                                      # [B, 2*T, H, D]
        qk_rms = (qk_unit * math.sqrt(D)).permute(2, 0, 1, 3).reshape(H, 2 * B * T, D)
        h0 = torch.bmm(qk_rms, self.w0.type_as(qk_rms).transpose(1, 2))   # [H, 2*B*T, r]
        h2 = torch.bmm(qk_rms, self.w2.type_as(qk_rms).transpose(1, 2))   # [H, 2*B*T, r]
        nl = torch.bmm(F.silu(h0) * h2, self.w_up.type_as(qk_rms).transpose(1, 2))  # [H, 2*B*T, D]
        nl = nl.reshape(H, B, 2 * T, D).permute(1, 2, 0, 3)            # [B, 2*T, H, D]
        alpha = self.swiglu_alpha.view(1, 1, H, 1).type_as(qk_unit)
        return qk_unit + alpha * (nl * (1.0 / math.sqrt(D)))

    def _smooth_causal_rls_novelty(self, phi_k: torch.Tensor, a_raw: torch.Tensor) -> torch.Tensor:
        """
        Strictly causal smooth scalar Bayesian precision novelty log((e_t + lam) / (P_t + lam)),
        where e_t = ||phi_{k,t}||^2 and P_t depends ONLY on tokens < t.
        Shape: [B, T, H] (128x smaller than 4D precision tensor; zero chunk-boundary jump).
        """
        B, T, H, _ = phi_k.shape
        C = self.chunk_size
        pad = (-T) % C
        with torch.amp.autocast("cuda", enabled=False):
            e_tok = phi_k.float().pow(2).sum(dim=-1)                   # [B, T, H]
            g_tok = -torch.exp(self.A_log.float()).view(1, 1, H) * F.softplus(
                a_raw.float() + self.dt_bias.float().view(1, 1, H)
            )                                                          # [B, T, H] <= 0
            e_pad = F.pad(e_tok, (0, 0, 0, pad)) if pad > 0 else e_tok
            g_pad = F.pad(g_tok, (0, 0, 0, pad)) if pad > 0 else g_tok

            n_chunks = e_pad.shape[1] // C
            e_c = e_pad.view(B, n_chunks, C, H)
            g_c = g_pad.view(B, n_chunks, C, H)
            e_chunk = e_c.mean(dim=2)                                  # [B, n_c, H]
            gamma_chunk = torch.exp(g_c.sum(dim=2).clamp(max=0.0))     # [B, n_c, H]

            p_cur = torch.ones((B, H), device=e_tok.device, dtype=torch.float32)
            p_prev_list = []
            for c in range(n_chunks):
                p_prev_list.append(p_cur)
                gc = gamma_chunk[:, c]
                p_cur = gc * p_cur + (1.0 - gc) * e_chunk[:, c]
            p_prev = torch.stack(p_prev_list, dim=1)                   # [B, n_c, H]

            # Strictly causal intra-chunk smooth interpolation (uses ONLY tokens < j)
            e_intra_sum = torch.cumsum(e_c, dim=2) - e_c
            g_intra_sum = torch.cumsum(g_c, dim=2) - g_c
            j_idx = torch.arange(C, device=e_tok.device, dtype=torch.float32).view(1, 1, C, 1)
            e_prefix_mean = e_intra_sum / j_idx.clamp(min=1.0)
            gamma_intra = torch.exp(g_intra_sum.clamp(max=0.0))
            p_t = gamma_intra * p_prev.unsqueeze(2) + (1.0 - gamma_intra) * e_prefix_mean
            p_t = p_t.reshape(B, n_chunks * C, H)
            if pad > 0:
                p_t = p_t[:, :T]

            lam = F.softplus(self.log_rls_lambda.float()).view(1, 1, H)
            novelty = torch.log((e_tok + lam) / (p_t + lam))           # [B, T, H]
        return novelty

    def _batched_apply_w1_prior(self, bar_phi_qk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """bar_phi_qk: [B, 2*T, H, dh] -> (W_{1,0}@bar_phi_q, W_{1,0}@bar_phi_k) each [B, T, H, dv]."""
        B, T2, H, dh = bar_phi_qk.shape
        T = T2 // 2
        bp_h = bar_phi_qk.permute(2, 0, 1, 3).reshape(H, B * T2, dh)
        z = torch.bmm(bp_h, self.w1_v.type_as(bp_h).transpose(1, 2))   # [H, B*2T, r]
        out = torch.bmm(z, self.w1_u.type_as(bp_h).transpose(1, 2))    # [H, B*2T, dv]
        out = out.reshape(H, B, T2, self.head_v_dim).permute(1, 2, 0, 3)
        return out[:, :T], out[:, T:]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, None, None]:
        # Fused QKV causal_conv1d (1 CUDA kernel instead of 3)
        qkv = torch.cat(
            [self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)],
            dim=-1,
        )
        qkv_weight = torch.cat(
            [
                self.q_conv.weight.squeeze(1),
                self.k_conv.weight.squeeze(1),
                self.v_conv.weight.squeeze(1),
            ],
            dim=0,
        )
        qkv, _ = causal_conv1d(
            x=qkv,
            weight=qkv_weight,
            bias=None,
            activation=self.q_conv.activation,
            backend=self.q_conv.backend,
        )
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)

        q = rearrange(q, "b t (h d) -> b t h d", h=self.num_heads)
        k = rearrange(k, "b t (h d) -> b t h d", h=self.num_heads)
        v = rearrange(v, "b t (h d) -> b t h d", h=self.num_heads)
        T = q.shape[1]

        # 1. Batched Factorized Residual Nonlinear SwiGLU feature basis
        phi_qk = self._batched_residual_swiglu_basis(q, k)             # [B, 2*T, H, D]
        phi_k = phi_qk[:, T:]

        # 2. Smooth strictly-causal Bayesian precision novelty gain
        a_raw = self.a_proj(hidden_states)
        novelty = self._smooth_causal_rls_novelty(phi_k, a_raw)        # [B, T, H] fp32
        beta_raw = self.b_proj(hidden_states) + (
            self.rls_novelty_scale.view(1, 1, self.num_heads) * novelty
        ).to(hidden_states.dtype)

        # 3. Single fused Triton L2-norm + batched low-rank Bayesian prior readout
        bar_phi_qk = fla_l2_norm(phi_qk, output_dtype=q.dtype)         # [B, 2*T, H, D]
        prior_q, prior_k = self._batched_apply_w1_prior(bar_phi_qk)
        bar_phi_q = bar_phi_qk[:, :T].contiguous()
        bar_phi_k = bar_phi_qk[:, T:].contiguous()

        # 4. Exact prior-centered Over-Relaxed Householder Bayesian Leaky-RLS via fused Triton WY
        v_res = (v - prior_k).to(v.dtype).contiguous()
        scale = self.d_h ** -0.5

        o_delta, _ = chunk_gated_delta_rule(
            q=bar_phi_q,
            k=bar_phi_k,
            v=v_res,
            g=a_raw,
            beta=beta_raw,
            scale=scale,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=self.allow_neg_eigval,
            state_v_first=True,
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            chunk_size=self.chunk_size,
        )
        o = prior_q * scale + o_delta

        g = rearrange(self.g_proj(hidden_states), "b t (h d) -> b t h d", h=self.num_heads)
        o = self.o_norm(o, g)
        o = rearrange(o, "b t h d -> b t (h d)")
        o = self.o_proj(o)
        return o, None, None


class FusedSwiGLURLSMixerV3(nn.Module):
    """
    Sequence mixer for PR-SwiGLU-GDN, PR-SwiGLU-GDN w/o Whitening, and PR-GDN (Algorithm 1):
      1. Frozen cross-head-shared residual SwiGLU map (`use_swiglu_basis=True`, Section 2.2, Eq. 4):
           phi^(h)(x) = l2(x) + (alpha_h / sqrt(d_h)) * (SiLU(s_{0,h} * (U_0 @ x_rms)) * (s_{2,h} * (U_2 @ x_rms)))
         where `self.w0`, `self.w2` correspond to U_0, U_2 in the paper (`use_swiglu_basis=False` -> linear l2 PR-GDN).
      2. Chunk-boundary diagonal whitening (`use_diag_foof=True`, Section 2.2, Eqs. 5-6 & Appendix B.2, Eq. 7):
         accumulates detached chunk key energy across prior chunks via a strictly lower-triangular FP32 scan
         and rescales coordinates by (tilde_p_c + 1e-4)^{-p_h} before unit-norm projection (`use_diag_foof=False` -> w/o Whitening).
      3. Prior-reverting residual compilation (`use_w1_prior=True`, Section 2.1, Eqs. 1-3 & Proposition 1):
         parameterizes W_{1,0}^{(h)} = diag(u_h) W_{1,shared} diag(r_h) (`w1_out_scale` = u_h, `w1_in_scale` = r_h)
         and runs on the unmodified `chunk_gated_delta_rule` kernel via v_res = v - W_{1,0}^{(h)} bar_phi_k
         and readout skip o = d_h^{-1/2} W_{1,0}^{(h)} bar_phi_q + o_delta.
      4. Fused QKV causal_conv1d (width-4 causal depthwise Conv1D with SiLU in a single CUDA call).
    """

    def __init__(self, config: HybridSwiGLURLSConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_k_dim = config.head_dim
        self.head_v_dim = int(config.head_dim * config.expand_v)
        self.d_h = int(config.head_dim * config.inter_multi)
        assert self.d_h == self.head_k_dim, (
            f"FusedSwiGLURLSMixerV3 requires inter_multi=1.0, got d_h={self.d_h}, head_k_dim={self.head_k_dim}"
        )
        self.key_dim = self.num_heads * self.head_k_dim
        self.value_dim = self.num_heads * self.head_v_dim
        self.chunk_size = config.chunk_size
        self.conv_size = config.conv_size
        self.layer_idx = layer_idx
        self.use_det_decay = config.use_det_decay
        self.use_swiglu_basis = config.use_swiglu_basis
        self.use_w1_prior = config.use_w1_prior
        self.use_diag_foof = config.use_diag_foof

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self.q_conv = ShortConvolution(
            hidden_size=self.key_dim, kernel_size=config.conv_size, bias=False, activation="silu"
        )
        self.k_conv = ShortConvolution(
            hidden_size=self.key_dim, kernel_size=config.conv_size, bias=False, activation="silu"
        )
        self.v_conv = ShortConvolution(
            hidden_size=self.value_dim, kernel_size=config.conv_size, bias=False, activation="silu"
        )

        # Multi-timescale log-decay & per-token Kalman gain beta_t in (0, 1)
        self.a_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        if self.use_det_decay:
            A_init = torch.logspace(math.log10(0.05), math.log10(12.0), self.num_heads, dtype=torch.float32)
            self.A_log = nn.Parameter(torch.log(A_init))
            self.dt_bias = nn.Parameter(torch.full((self.num_heads,), inv_softplus(0.02), dtype=torch.float32))
        else:
            # Isolated per-layer RNG generator so Row 0 / 8A / 8B receive byte-identical GDN decay init
            gen = torch.Generator().manual_seed(config.decay_seed * 1000 + layer_idx)
            A_init = torch.empty(self.num_heads, dtype=torch.float32).uniform_(0, 16, generator=gen).clamp(min=1e-4)
            self.A_log = nn.Parameter(torch.log(A_init))
            dt = torch.exp(
                torch.rand(self.num_heads, generator=gen) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
            ).clamp(min=1e-4)
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log._no_weight_decay = True
        self.dt_bias._no_weight_decay = True

        # 1. Cross-head shared full-rank Nonlinear SwiGLU basis + per-head modulation
        if self.use_swiglu_basis:
            self.w0 = nn.Parameter(torch.randn(self.d_h, self.head_k_dim) / math.sqrt(self.head_k_dim))
            self.w2 = nn.Parameter(torch.randn(self.d_h, self.head_k_dim) / math.sqrt(self.head_k_dim))
            self.s0 = nn.Parameter(torch.ones(self.num_heads, self.d_h))
            self.s2 = nn.Parameter(torch.ones(self.num_heads, self.d_h))
            self.swiglu_alpha = nn.Parameter(
                torch.full((self.num_heads,), config.swiglu_alpha_init, dtype=torch.float32)
            )
            self.s0._no_weight_decay = True
            self.s2._no_weight_decay = True
            self.swiglu_alpha._no_weight_decay = True

        # 2. Cross-head shared full-rank Bayesian Readout Prior W_{1,0}^{(h)} = diag(u_h) W1 diag(v_h)
        if self.use_w1_prior:
            self.w1_shared = nn.Parameter(
                torch.randn(self.head_v_dim, self.d_h) * (config.w1_prior_init_std / math.sqrt(self.d_h))
            )
            self.w1_in_scale = nn.Parameter(torch.ones(self.num_heads, self.d_h))
            self.w1_out_scale = nn.Parameter(torch.ones(self.num_heads, self.head_v_dim))
            self.w1_in_scale._no_weight_decay = True
            self.w1_out_scale._no_weight_decay = True

        # 3. Diagonal-FOOF Causal Bayesian Precision Preconditioning parameters
        if self.use_diag_foof:
            self.log_rls_lambda = nn.Parameter(
                torch.full((self.num_heads,), inv_softplus(config.rls_init_lambda), dtype=torch.float32)
            )
            self.p_power_raw = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
            self.log_rls_lambda._no_weight_decay = True
            self.p_power_raw._no_weight_decay = True

        self.o_norm = FusedRMSNormGated(
            hidden_size=self.head_v_dim, eps=config.norm_eps, activation="swish"
        )

    def _batched_residual_swiglu_basis(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        q, k: [B, T, H, D] -> phi_qk: [B, 2*T, H, D]
        Single fused Triton L2-norm + 2 Tensor Core GEMMs + FLA fused SwiGLU (same op as GatedMLP).
        Scalar factors sqrt(D) and 1/sqrt(d_h) are folded into per-head scale parameters to avoid
        saving redundant intermediate [B, 2*T, H, D] tensors in the autograd graph.
        """
        D = q.shape[-1]
        H = self.num_heads
        qk_unit = fla_l2_norm(torch.cat([q, k], dim=1), output_dtype=q.dtype)
        s0 = (self.s0 * math.sqrt(D)).view(1, 1, H, self.d_h).type_as(qk_unit)
        s2 = (self.s2 * math.sqrt(D)).view(1, 1, H, self.d_h).type_as(qk_unit)
        h0 = F.linear(qk_unit, self.w0.type_as(qk_unit)) * s0
        h2 = F.linear(qk_unit, self.w2.type_as(qk_unit)) * s2
        nl = fla_swiglu(h0, h2)
        alpha = (self.swiglu_alpha * (1.0 / math.sqrt(self.d_h))).view(1, 1, H, 1).type_as(qk_unit)
        return qk_unit + alpha * nl

    def _causal_precision_scale(self, phi_k: torch.Tensor, a_raw: torch.Tensor) -> torch.Tensor:
        """
        Strictly causal chunk-EMA Diagonal-FOOF precision preconditioning scale [B, T, H, dh].
        Uses standard Gauss-Newton stop-grad on empirical curvature phi_k^2 and exact algebraic
        identity p_prev[c] = lam + sum_{j<c} (prod_{m=j+1}^{c-1} gamma_m) e_j, evaluated via a
        single vectorized lower-triangular matmul for n_chunks <= 512 (zero Python loop overhead;
        exact O(T/C) fallback for ultra-long contexts > 32K).
        """
        B, T, H, D = phi_k.shape
        C = self.chunk_size
        pad = (-T) % C
        with torch.amp.autocast("cuda", enabled=False):
            with torch.no_grad():
                pk = phi_k.detach()
                if pad > 0:
                    pk = F.pad(pk, (0, 0, 0, 0, 0, pad))
                n_chunks = pk.shape[1] // C
                e_chunk = pk.view(B, n_chunks, C, H, D).float().pow(2).mean(dim=2)  # [B, n_c, H, D]

                g_tok = -torch.exp(self.A_log.detach().float()).view(1, 1, H) * F.softplus(
                    a_raw.detach().float() + self.dt_bias.detach().float().view(1, 1, H)
                )
                if pad > 0:
                    g_tok = F.pad(g_tok, (0, 0, 0, pad))
                g_chunk = g_tok.view(B, n_chunks, C, H).sum(dim=2).clamp(max=0.0)  # [B, n_c, H]

                if n_chunks <= 512:
                    G = torch.cumsum(g_chunk, dim=1)                               # [B, n_c, H]
                    G_shift = torch.cat([torch.zeros_like(G[:, :1]), G[:, :-1]], dim=1)
                    # log_M[b, h, c, j] = G[b, c-1, h] - G[b, j, h] <= 0 for c > j
                    G_s_bh = G_shift.permute(0, 2, 1)                              # [B, H, n_c]
                    G_bh = G.permute(0, 2, 1)                                      # [B, H, n_c]
                    log_M = (G_s_bh.unsqueeze(-1) - G_bh.unsqueeze(-2)).clamp(min=-80.0)
                    tril_mask = torch.ones(
                        (n_chunks, n_chunks), device=phi_k.device, dtype=torch.bool
                    ).tril(diagonal=-1)
                    M = torch.where(tril_mask, torch.exp(log_M), torch.zeros_like(log_M))
                    delta_prev = torch.einsum("bhij,bjhd->bihd", M, e_chunk)       # [B, n_c, H, D]
                else:
                    gamma_chunk = torch.exp(g_chunk).unsqueeze(-1)                 # [B, n_c, H, 1]
                    d_cur = torch.zeros((B, H, D), device=phi_k.device, dtype=torch.float32)
                    d_list = []
                    for c in range(n_chunks):
                        d_list.append(d_cur)
                        d_cur = gamma_chunk[:, c] * d_cur + e_chunk[:, c]
                    delta_prev = torch.stack(d_list, dim=1)

            lam = F.softplus(self.log_rls_lambda.float()).view(1, 1, H, 1)
            p_prev = lam + delta_prev                                              # [B, n_c, H, D]
            p_rel = p_prev / (p_prev.mean(dim=-1, keepdim=True) + 1e-6)
            p_pow = (0.5 * torch.sigmoid(self.p_power_raw.float())).view(1, 1, H, 1)
            scale_c = (p_rel + 1e-4).pow(-p_pow)                                   # [B, n_c, H, D]
            scale_t = scale_c.unsqueeze(2).expand(B, n_chunks, C, H, D).reshape(B, n_chunks * C, H, D)
            if pad > 0:
                scale_t = scale_t[:, :T]
        return scale_t.type_as(phi_k)

    def _batched_apply_w1_prior(self, bar_phi_qk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """bar_phi_qk: [B, 2*T, H, dh] -> (W_{1,0}@bar_phi_q, W_{1,0}@bar_phi_k) via 1 Tensor Core GEMM."""
        T = bar_phi_qk.shape[1] // 2
        H = self.num_heads
        z = bar_phi_qk * self.w1_in_scale.view(1, 1, H, self.d_h).type_as(bar_phi_qk)
        out = F.linear(z, self.w1_shared.type_as(z)) * self.w1_out_scale.view(1, 1, H, self.head_v_dim).type_as(z)
        return out[:, :T], out[:, T:]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, None, None]:
        # Fused QKV causal_conv1d (1 CUDA kernel instead of 3)
        qkv = torch.cat(
            [self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)],
            dim=-1,
        )
        qkv_weight = torch.cat(
            [
                self.q_conv.weight.squeeze(1),
                self.k_conv.weight.squeeze(1),
                self.v_conv.weight.squeeze(1),
            ],
            dim=0,
        )
        qkv, _ = causal_conv1d(
            x=qkv,
            weight=qkv_weight,
            bias=None,
            activation=self.q_conv.activation,
            backend=self.q_conv.backend,
        )
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)

        q = rearrange(q, "b t (h d) -> b t h d", h=self.num_heads)
        k = rearrange(k, "b t (h d) -> b t h d", h=self.num_heads)
        v = rearrange(v, "b t (h d) -> b t h d", h=self.num_heads)
        T = q.shape[1]

        # 1. Feature basis (Residual Nonlinear SwiGLU or linear l2)
        a_raw = self.a_proj(hidden_states)
        if self.use_swiglu_basis:
            phi_qk = self._batched_residual_swiglu_basis(q, k)         # [B, 2*T, H, D]
        elif self.use_diag_foof or self.use_w1_prior:
            phi_qk = fla_l2_norm(torch.cat([q, k], dim=1), output_dtype=q.dtype)
        else:
            phi_qk = None

        # 2. Strictly causal Diagonal-FOOF precision preconditioning + unit-sphere normalization
        if self.use_diag_foof:
            phi_q, phi_k = phi_qk[:, :T], phi_qk[:, T:]
            p_scale = self._causal_precision_scale(phi_k, a_raw)
            bar_phi_qk = fla_l2_norm(
                torch.cat([phi_q * p_scale, phi_k * p_scale], dim=1),
                output_dtype=q.dtype,
            )
            bar_phi_q = bar_phi_qk[:, :T].contiguous()
            bar_phi_k = bar_phi_qk[:, T:].contiguous()
            l2_in_kernel = False
        elif phi_qk is not None:
            bar_phi_qk = fla_l2_norm(phi_qk, output_dtype=q.dtype) if self.use_swiglu_basis else phi_qk
            bar_phi_q = bar_phi_qk[:, :T].contiguous()
            bar_phi_k = bar_phi_qk[:, T:].contiguous()
            l2_in_kernel = False
        else:
            bar_phi_qk = None
            bar_phi_q = q.contiguous()
            bar_phi_k = k.contiguous()
            l2_in_kernel = True

        # 3. Exact prior-centered Bayesian Leaky-RLS on fused Triton WY (beta in (0, 1))
        scale = self.d_h ** -0.5
        if self.use_w1_prior:
            prior_q, prior_k = self._batched_apply_w1_prior(bar_phi_qk)
            v_res = (v - prior_k).to(v.dtype).contiguous()
        else:
            prior_q = None
            v_res = v.contiguous()
        beta = self.b_proj(hidden_states)

        o_delta, _ = chunk_gated_delta_rule(
            q=bar_phi_q,
            k=bar_phi_k,
            v=v_res,
            g=a_raw,
            beta=beta,
            scale=scale,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=l2_in_kernel,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False,
            state_v_first=True,
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            chunk_size=self.chunk_size,
        )
        o = (prior_q * scale + o_delta) if prior_q is not None else o_delta

        g = rearrange(self.g_proj(hidden_states), "b t (h d) -> b t h d", h=self.num_heads)
        o = self.o_norm(o, g)
        o = rearrange(o, "b t h d -> b t (h d)")
        o = self.o_proj(o)
        return o, None, None


class HybridSwiGLURLSBlock(nn.Module):
    def __init__(self, config: HybridSwiGLURLSConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        if layer_idx in config.attn_layers:
            self.attn = Attention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attn_heads,
                num_kv_heads=config.num_attn_heads,
                qkv_bias=False,
                window_size=config.window_size,
                rope_theta=config.rope_theta,
                max_position_embeddings=config.max_position_embeddings,
                layer_idx=layer_idx,
            )
        elif config.fused_rls_v3:
            self.attn = FusedSwiGLURLSMixerV3(config, layer_idx=layer_idx)
        elif config.fused_rls_v2:
            self.attn = FusedSwiGLURLSMixerV2(config, layer_idx=layer_idx)
        elif config.fused_rls:
            self.attn = FusedSwiGLURLSMixer(config, layer_idx=layer_idx)
        else:
            self.attn = SwiGLURLSMixer(config, layer_idx=layer_idx)
        self.mlp_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.mlp = GatedMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act="swish",
            fuse_swiglu=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
        hidden_states, _, _ = self.attn(hidden_states=hidden_states)
        hidden_states, residual = self.mlp_norm(hidden_states, residual, True)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class HybridSwiGLURLSForCausalLM(nn.Module):
    def __init__(self, config: HybridSwiGLURLSConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [HybridSwiGLURLSBlock(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

        if isinstance(module, FusedSwiGLURLSMixerV3):
            if module.use_swiglu_basis:
                nn.init.normal_(module.w0, mean=0.0, std=1.0 / math.sqrt(module.head_k_dim))
                nn.init.normal_(module.w2, mean=0.0, std=1.0 / math.sqrt(module.head_k_dim))
                nn.init.ones_(module.s0)
                nn.init.ones_(module.s2)
            if module.use_w1_prior:
                nn.init.normal_(
                    module.w1_shared,
                    mean=0.0,
                    std=self.config.w1_prior_init_std / math.sqrt(module.d_h),
                )
                nn.init.ones_(module.w1_in_scale)
                nn.init.ones_(module.w1_out_scale)
        elif isinstance(module, FusedSwiGLURLSMixerV2):
            nn.init.normal_(module.w0, mean=0.0, std=1.0 / math.sqrt(module.head_k_dim))
            nn.init.normal_(module.w2, mean=0.0, std=1.0 / math.sqrt(module.head_k_dim))
            nn.init.normal_(module.w_up, mean=0.0, std=1.0 / math.sqrt(module.ttt_rank))
            nn.init.normal_(module.w1_v, mean=0.0, std=1.0 / math.sqrt(module.d_h))
            nn.init.normal_(module.w1_u, mean=0.0, std=0.05 / math.sqrt(module.ttt_rank))
        elif isinstance(module, FusedSwiGLURLSMixer):
            nn.init.normal_(module.w0, mean=0.0, std=1.0 / math.sqrt(module.head_k_dim))
            nn.init.normal_(module.w2, mean=0.0, std=1.0 / math.sqrt(module.head_k_dim))
            nn.init.normal_(module.w1, mean=0.0, std=0.01 / math.sqrt(module.d_h))
        elif isinstance(module, SwiGLURLSMixer):
            nn.init.normal_(module.w0, mean=0.0, std=1.0 / math.sqrt(module.head_k_dim))
            nn.init.normal_(module.w2, mean=0.0, std=1.0 / math.sqrt(module.head_k_dim))
            if module.primal_dual:
                # Variance-preserving Kaiming conv init (std=0.5 for k=4 => fast_v std~0.33)
                # + small w1 prior (std=0.1/sqrt(dh) => W1@phi std~0.06 << 0.33 => 97% pure v residual)
                conv_std = 1.0 / math.sqrt(module.conv_size)
                nn.init.normal_(module.q_conv.weight, mean=0.0, std=conv_std)
                nn.init.normal_(module.k_conv.weight, mean=0.0, std=conv_std)
                nn.init.normal_(module.v_conv.weight, mean=0.0, std=conv_std)
                nn.init.normal_(module.w1, mean=0.0, std=0.1 / math.sqrt(module.d_h))
            else:
                nn.init.normal_(module.w1, mean=0.0, std=1.0 / math.sqrt(module.d_h))
            if hasattr(module, "gamma_proj") and module.gamma_bias_init is not None:
                nn.init.constant_(module.gamma_proj.bias, module.gamma_bias_init)

    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: Optional[torch.LongTensor] = None,
    ) -> CausalLMOutputWithPast:
        hidden_states = self.embeddings(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        hidden_states = self.norm(hidden_states)

        fuse_lce = self.config.fuse_cross_entropy and self.training and labels is not None
        logits = None if fuse_lce else self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            criterion = (
                FusedLinearCrossEntropyLoss()
                if fuse_lce
                else FusedCrossEntropyLoss(inplace_backward=True)
            )
            labels = labels.to(hidden_states.device)
            shift_labels = torch.cat(
                (
                    labels[..., 1:],
                    torch.full_like(labels[:, :1], criterion.ignore_index),
                ),
                dim=1,
            )
            if fuse_lce:
                loss = criterion(
                    hidden_states, shift_labels, self.lm_head.weight, self.lm_head.bias
                )
            else:
                loss = criterion(
                    logits.view(shift_labels.numel(), -1), shift_labels.view(-1)
                )

        return CausalLMOutputWithPast(loss=loss, logits=logits)
