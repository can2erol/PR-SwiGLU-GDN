"""
Unified iso-parameter model factory (~165.8M at d=768, L=12) for apples-to-apples comparisons.

Every model shares identical:
  - vocab_size, hidden_size=768, num_layers=12, tie_word_embeddings=False
  - norm_eps=1e-6, initializer_range=0.02, RMSNorm + SwiGLU GatedMLP
  - FusedLinearCrossEntropyLoss during training (exact apples-to-apples VRAM!)
  - 9:3 SWA hybrid placement [3, 7, 11] with window_size=256 (except pure 12:0 variants & Transformer++)
"""

from __future__ import annotations

import torch.nn as nn


SUPPORTED_ARCHS = (
    "ours_8b_full_v3",
    "ours_8b_no_foof",
    "ours_8a_prior_rls",
    "ours_8b_pure_12",
    "ours_5b_fused",
    "gated_deltanet_swa",
    "gated_deltanet_pure",
    "mesa_net_swa",
    "transformer_pp",
    "gla_swa",
    "lact_vanilla",
    "lact_rls_v1",
)



ARCH_ALIASES = {
    "pr_swiglu_gdn": "ours_8b_full_v3",
    "pr_swiglu_gdn_no_whitening": "ours_8b_no_foof",
    "pr_gdn": "ours_8a_prior_rls",
    "prior_only_gdn": "ours_8a_prior_rls",
    "pr_swiglu_gdn_pure": "ours_8b_pure_12",
    "gated_deltanet": "gated_deltanet_swa",
    "muon_lact": "lact_vanilla",
    "lact_muon": "lact_vanilla",
    "mesanet": "mesa_net_swa",
}
ALL_ARCH_CHOICES = SUPPORTED_ARCHS + tuple(ARCH_ALIASES.keys())


def build_unified_model(
    arch: str,
    vocab_size: int = 50257,
    hidden_size: int = 768,
    num_layers: int = 12,
    seq_len: int = 2048,
    window_size: int = 256,
    chunk_size: int = 64,
    seed: int = 42,
    intermediate_size_override: int | None = None,
    swiglu_alpha_init: float = 0.1,
    w1_prior_init_std: float = 0.01,
    rls_init_lambda: float = 0.1,
) -> nn.Module:
    arch = ARCH_ALIASES.get(arch, arch)
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unknown arch={arch!r}. Supported: {ALL_ARCH_CHOICES}")

    swa_layers = [3, 7, 11] if num_layers == 12 else list(range(3, num_layers, 4))

    if arch in ("ours_8b_full_v3", "ours_8b_no_foof", "ours_8a_prior_rls", "ours_8b_pure_12", "ours_5b_fused"):
        from src.pr_swiglu_gdn import HybridSwiGLURLSConfig, HybridSwiGLURLSForCausalLM

        default_inter = {
            "ours_8b_full_v3": 1376,   # 165.62M (<= 165.88M)
            "ours_8b_no_foof": 1376,   # 165.62M (Prior + Frozen SwiGLU, no Diag-FOOF)
            "ours_8a_prior_rls": 1392, # 165.76M (<= 165.88M)
            "ours_8b_pure_12": 1120,   # ~165.90M (pure 12:0 TTT, zero SWA)
            "ours_5b_fused": 1280,     # 165.88M
        }[arch]
        inter = intermediate_size_override or default_inter
        is_5b = arch == "ours_5b_fused"
        cfg = HybridSwiGLURLSConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_heads=6,
            head_dim=128,
            expand_v=2.0,
            inter_multi=1.0,
            chunk_size=chunk_size,
            conv_size=4,
            rls_init_lambda=rls_init_lambda,
            swiglu_alpha_init=swiglu_alpha_init,
            w1_prior_init_std=w1_prior_init_std,
            fused_rls=is_5b,
            fused_rls_v3=not is_5b,
            use_det_decay=is_5b,
            use_swiglu_basis=(arch != "ours_8a_prior_rls"),
            use_w1_prior=True,
            use_diag_foof=(arch not in ("ours_8a_prior_rls", "ours_8b_no_foof")),
            decay_seed=seed,
            intermediate_size=inter,
            attn_layers=[] if arch == "ours_8b_pure_12" else swa_layers,
            num_attn_heads=12,
            window_size=window_size,
            max_position_embeddings=seq_len,
            norm_eps=1e-6,
            initializer_range=0.02,
            fuse_cross_entropy=True,
        )
        return HybridSwiGLURLSForCausalLM(cfg)

    if arch in ("gated_deltanet_swa", "gated_deltanet_pure"):
        from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM

        is_swa = arch == "gated_deltanet_swa"
        inter = intermediate_size_override or (1408 if is_swa else 1152)
        cfg = GatedDeltaNetConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_heads=6,
            head_dim=128,
            expand_v=2.0,
            use_gate=True,
            use_short_conv=True,
            conv_size=4,
            intermediate_size=inter,
            attn={"layers": swa_layers, "num_heads": 12, "window_size": window_size} if is_swa else None,
            max_position_embeddings=seq_len,
            tie_word_embeddings=False,
            norm_eps=1e-6,
            initializer_range=0.02,
            use_cache=False,
            fuse_cross_entropy=False,
            fuse_linear_cross_entropy=True,
        )
        return GatedDeltaNetForCausalLM(cfg)

    if arch == "mesa_net_swa":
        from fla.models.mesa_net import MesaNetConfig, MesaNetForCausalLM

        inter = intermediate_size_override or 2176  # exact 165.84M iso-param match (128-aligned)
        cfg = MesaNetConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_heads=6,
            head_dim=128,  # textbook iso-state match (2 * 6 * 128^2 = 196K state/layer; requires >=114KB SRAM e.g. A100/H100)
            use_output_gate=False,
            use_short_conv=True,
            conv_size=4,
            lambda_lower_bound=0.25,
            max_cg_step_training=30,
            max_cg_step_decoding=30,
            intermediate_size=inter,
            attn={"layers": swa_layers, "num_heads": 12, "window_size": window_size},
            max_position_embeddings=seq_len,
            tie_word_embeddings=False,
            norm_eps=1e-6,
            initializer_range=0.02,
            use_cache=False,
            fuse_cross_entropy=False,
            fuse_linear_cross_entropy=True,
        )
        return MesaNetForCausalLM(cfg)

    if arch == "transformer_pp":
        from fla.models.transformer import TransformerConfig, TransformerForCausalLM

        inter = intermediate_size_override or 2176  # exact 165.69M iso-param match (128-aligned)
        cfg = TransformerConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_heads=12,
            num_kv_heads=12,
            qkv_bias=False,
            window_size=None,  # full causal quadratic attention
            rope_theta=10000.0,
            intermediate_size=inter,
            max_position_embeddings=seq_len,
            tie_word_embeddings=False,
            norm_eps=1e-6,
            initializer_range=0.02,
            use_cache=False,
            fuse_cross_entropy=False,
            fuse_linear_cross_entropy=True,
        )
        return TransformerForCausalLM(cfg)

    if arch == "gla_swa":
        from fla.models.gla import GLAConfig, GLAForCausalLM

        inter = intermediate_size_override or 1536  # ~165.8M iso-param match
        cfg = GLAConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_heads=6,
            expand_k=1.0,
            expand_v=1.0,
            use_short_conv=True,
            conv_size=4,
            use_output_gate=True,
            intermediate_size=inter,
            attn={"layers": swa_layers, "num_heads": 12, "window_size": window_size},
            max_position_embeddings=seq_len,
            tie_word_embeddings=False,
            norm_eps=1e-6,
            initializer_range=0.02,
            use_cache=False,
            fuse_cross_entropy=False,
            fuse_linear_cross_entropy=True,
        )
        return GLAForCausalLM(cfg)

    if arch in ("lact_vanilla", "lact_rls_v1"):
        from lact_llm.lact_model import LaCTForCausalLM, LaCTSWIGLUConfig

        mode = "dot_product" if arch == "lact_vanilla" else "rls_frozen_basis_full"
        cfg = LaCTSWIGLUConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attn_heads=12,
            num_lact_heads=6,
            inter_multi=1,
            window_size=window_size,
            lact_chunk_size=256,
            use_muon=True,
            use_momentum=True,
            ttt_loss_type=mode,
            ttt_nope=True,
            rls_cg_iters=5,
            rls_init_lambda=0.1,
            fp32_states=True,
            norm_eps=1e-6,
            initializer_range=0.02,
            fuse_cross_entropy=True,
        )
        return LaCTForCausalLM(cfg)

    raise AssertionError(f"Unhandled arch: {arch}")
