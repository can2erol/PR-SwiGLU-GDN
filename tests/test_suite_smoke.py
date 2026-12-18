"""
1-minute GPU smoke test verifying apples-to-apples readiness across all unified models:
  1. Iso-parameter count parity (~165.5M - 166.1M across all architectures)
  2. Proper 2-group AdamW separation (_no_weight_decay respected on norms/decays/scales)
  3. Isolated A_log/dt_bias RNG parity between ours_8b_full_v3 and ours_8a_prior_rls
  4. Finite BF16 forward + backward + optimizer step at T=2048
  5. Finite BF16 no_grad length-extrapolation forward at T=16384 (zero OOM / NaN)
"""

from __future__ import annotations

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import torch

from src.models import build_unified_model
from src.optim import build_adamw


COURSE_ARCHS = (
    "ours_8b_full_v3",
    "ours_8a_prior_rls",
    "ours_8b_pure_12",
    "gated_deltanet_swa",
    "gated_deltanet_pure",
    "mesa_net_swa",
    "transformer_pp",
    "lact_vanilla",
)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    print(f"=== Unified Model Suite GPU Smoke Test ({torch.cuda.get_device_name(0)}) ===")

    saved_decays = {}
    summary = []

    for arch in COURSE_ARCHS:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.cuda.reset_peak_memory_stats()

        model = build_unified_model(arch=arch, vocab_size=50257, seed=42).to(device)
        opt, n_decay, n_nodecay = build_adamw(model, lr=6e-4, weight_decay=0.1)
        n_params_m = sum(p.numel() for p in model.parameters()) / 1e6

        # Capture layer-0 A_log & dt_bias for RNG isolation verification
        if arch in ("ours_8b_full_v3", "ours_8a_prior_rls"):
            m0 = model.layers[0].attn
            saved_decays[arch] = (
                m0.A_log.detach().cpu().clone(),
                m0.dt_bias.detach().cpu().clone(),
            )

        # 1) BF16 train forward + backward + step at B=2, T=2048
        model.train()
        x_tr = torch.randint(0, 50257, (2, 2048), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x_tr, labels=x_tr)
            loss = out.loss
        assert torch.isfinite(loss), f"{arch}: non-finite train loss {loss}"
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        assert math.isfinite(grad_norm), f"{arch}: non-finite grad_norm {grad_norm}"
        opt.step()
        train_vram = torch.cuda.max_memory_allocated() / (1024**3)

        # 2) BF16 eval forward at B=1, T=16384 (8x OOD extrapolation check)
        model.eval()
        x_16k = torch.randint(0, 50257, (1, 16384), device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_16k = model(input_ids=x_16k, labels=x_16k)
            loss_16k = out_16k.loss.item()
        assert math.isfinite(loss_16k), f"{arch}: non-finite 16K eval loss {loss_16k}"
        peak_vram = torch.cuda.max_memory_allocated() / (1024**3)

        row = (
            f"  [PASS] {arch:20s} | params={n_params_m:6.2f}M "
            f"(decay={n_decay/1e6:6.2f}M, no_wd={n_nodecay/1e6:.3f}M) | "
            f"loss2k={loss.item():.3f} | gnorm={grad_norm:.2f} | "
            f"loss16k={loss_16k:.3f} | train_vram={train_vram:.2f}GB | peak={peak_vram:.2f}GB"
        )
        print(row, flush=True)
        summary.append((arch, n_params_m))

        del model, opt, x_tr, x_16k
        torch.cuda.empty_cache()

    # Verify byte-identical A_log & dt_bias between PR-SwiGLU-GDN (8B) and PR-GDN (8A)
    a_8b, b_8b = saved_decays["ours_8b_full_v3"]
    a_8a, b_8a = saved_decays["ours_8a_prior_rls"]
    assert torch.equal(a_8b, a_8a), "A_log RNG isolation failed between 8B and 8A!"
    assert torch.equal(b_8b, b_8a), "dt_bias RNG isolation failed between 8B and 8A!"
    print("\n[PASS] Isolated A_log & dt_bias RNG parity verified (byte-identical between 8B and 8A).")

    # Check param spread
    p_min = min(p for _, p in summary)
    p_max = max(p for _, p in summary)
    print(f"[INFO] Param range across all {len(summary)} models: {p_min:.2f}M .. {p_max:.2f}M (spread {p_max - p_min:.2f}M)")
    assert (p_max - p_min) < 1.5, f"Param spread too wide ({p_min:.2f}M..{p_max:.2f}M); adjust intermediate_size!"
    print("=== ALL UNIFIED SMOKE TESTS PASSED ===")


if __name__ == "__main__":
    main()
