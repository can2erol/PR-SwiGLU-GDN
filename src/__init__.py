"""Core modules for Prior Reversion and Frozen Nonlinear Features for Gated DeltaNet (PR-SwiGLU-GDN & PR-GDN)."""

from src.models import ALL_ARCH_CHOICES, ARCH_ALIASES, SUPPORTED_ARCHS, build_unified_model
from src.pr_swiglu_gdn import FusedSwiGLURLSMixerV3, HybridSwiGLURLSConfig, HybridSwiGLURLSForCausalLM

__all__ = [
    "ALL_ARCH_CHOICES",
    "ARCH_ALIASES",
    "SUPPORTED_ARCHS",
    "build_unified_model",
    "FusedSwiGLURLSMixerV3",
    "HybridSwiGLURLSConfig",
    "HybridSwiGLURLSForCausalLM",
]
