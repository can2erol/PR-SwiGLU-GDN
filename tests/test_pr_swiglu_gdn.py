import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from src.pr_swiglu_gdn import (
    HybridSwiGLURLSConfig,
    HybridSwiGLURLSForCausalLM,
    FusedSwiGLURLSMixer,
    FusedSwiGLURLSMixerV2,
    FusedSwiGLURLSMixerV3,
)


def test_fused_rls_causality_and_grads():
    assert torch.cuda.is_available(), "CUDA required for fused Triton WY test."
    torch.manual_seed(42)

    cfg = HybridSwiGLURLSConfig(
        vocab_size=1024,
        hidden_size=128,
        num_hidden_layers=4,
        num_heads=2,
        head_dim=64,
        expand_v=2.0,
        inter_multi=1.0,
        chunk_size=64,
        conv_size=4,
        intermediate_size=256,
        attn_layers=[3],
        num_attn_heads=4,
        window_size=64,
        fused_rls=True,
    )
    mixer = FusedSwiGLURLSMixer(cfg, layer_idx=0).cuda().to(torch.bfloat16)

    # 1. Strict causality across chunk boundary (T=128, perturb token t0=70)
    x = torch.randn(2, 128, 128, device="cuda", dtype=torch.bfloat16)
    x_pert = x.clone()
    x_pert[:, 70, :] += 5.0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1, _, _ = mixer(x)
        y2, _, _ = mixer(x_pert)
    leak = (y1[:, :70, :].float() - y2[:, :70, :].float()).abs().max().item()
    effect = (y1[:, 70:, :].float() - y2[:, 70:, :].float()).abs().max().item()
    print(f"[1/4] FusedSwiGLURLSMixer causality | leak(<70)={leak:.3e} | effect(>=70)={effect:.3e}")
    assert leak == 0.0, f"Causal leakage detected: {leak}"
    assert effect > 1e-3, "Perturbation had no causal effect!"

    # 2. Full model forward + backward grad check across all original TTT parameters
    model = HybridSwiGLURLSForCausalLM(cfg).cuda()
    ids = torch.randint(0, 1024, (2, 128), device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    m0 = model.layers[0].attn
    for pname in ["w0", "w2", "w1", "swiglu_alpha", "log_rls_lambda", "p_power_raw", "A_log", "dt_bias"]:
        p = getattr(m0, pname)
        assert p.grad is not None, f"Missing grad for {pname}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {pname}"
    print(f"[2/4] Full HybridSwiGLURLSForCausalLM (fused_rls=True) backward PASS | loss={loss.item():.4f}")

    # 3. Exact algebraic equivalence to sequential prior-reverting Bayesian Leaky-RLS:
    #    W_tilde_t = gamma_t * W_{t-1} + (1 - gamma_t) * W_{1,0}
    #    W_t       = W_tilde_t + beta_t * (v_t - W_tilde_t @ phi_k_t) @ phi_k_t^T
    #    o_t       = (1 / sqrt(dh)) * W_t @ phi_q_t
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        from einops import rearrange
        from fla.modules.norm.l2norm import l2_norm as fla_l2_norm
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        x_eq = torch.randn(1, 96, 128, device="cuda", dtype=torch.bfloat16)
        q, _ = mixer.q_conv(x=mixer.q_proj(x_eq), cache=None, output_final_state=False)
        k, _ = mixer.k_conv(x=mixer.k_proj(x_eq), cache=None, output_final_state=False)
        v, _ = mixer.v_conv(x=mixer.v_proj(x_eq), cache=None, output_final_state=False)
        q = rearrange(q, "b t (h d) -> b t h d", h=mixer.num_heads)
        k = rearrange(k, "b t (h d) -> b t h d", h=mixer.num_heads)
        v = rearrange(v, "b t (h d) -> b t h d", h=mixer.num_heads)
        phi_q = mixer._residual_swiglu_basis(q)
        phi_k = mixer._residual_swiglu_basis(k)
        a_raw = mixer.a_proj(x_eq)
        p_scale = mixer._causal_precision_scale(phi_k, a_raw)
        bq = fla_l2_norm(phi_q * p_scale, output_dtype=q.dtype).contiguous()
        bk = fla_l2_norm(phi_k * p_scale, output_dtype=k.dtype).contiguous()
        v_res = (v - mixer._apply_w1_prior(bk)).to(v.dtype).contiguous()
        beta_raw = mixer.b_proj(x_eq)
        scale = mixer.d_h ** -0.5
        o_delta, _ = chunk_gated_delta_rule(
            q=bq, k=bk, v=v_res, g=a_raw, beta=beta_raw, scale=scale,
            initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False, state_v_first=True,
            use_gate_in_kernel=True, A_log=mixer.A_log, dt_bias=mixer.dt_bias,
            chunk_size=mixer.chunk_size,
        )
        o_fused = (mixer._apply_w1_prior(bq) * scale + o_delta).float()

        # Sequential FP32 reference directly on W_t = W_{1,0} + Delta W_t
        W = mixer.w1.float().unsqueeze(0).clone()  # [1, H, dv, dh]
        W0 = W.clone()
        gamma = torch.exp(-torch.exp(mixer.A_log.float()).view(1, 1, -1) * F.softplus(a_raw.float() + mixer.dt_bias.float().view(1, 1, -1)))
        beta = torch.sigmoid(beta_raw.float())
        o_ref_list = []
        for t in range(x_eq.shape[1]):
            gt = gamma[:, t, :, None, None]
            bt = beta[:, t, :, None, None]
            kt = bk[:, t].float()  # [1, H, dh]
            qt = bq[:, t].float()
            vt = v[:, t].float()   # [1, H, dv]
            W_tilde = gt * W + (1.0 - gt) * W0
            pred = torch.einsum("bhvd,bhd->bhv", W_tilde, kt)
            W = W_tilde + bt * torch.einsum("bhv,bhd->bhvd", vt - pred, kt)
            ot = scale * torch.einsum("bhvd,bhd->bhv", W, qt)
            o_ref_list.append(ot)
        o_ref = torch.stack(o_ref_list, dim=1)
        eq_diff = (o_fused - o_ref).abs().max().item()
    print(f"[3/4] Exact prior-reverting Bayesian Leaky-RLS equivalence | max|diff|={eq_diff:.3e}")
    assert eq_diff < 5e-2, f"Prior-centered equivalence mismatch: {eq_diff}"

    # 4. 16K forward stability check
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x16 = torch.randn(1, 16384, 128, device="cuda", dtype=torch.bfloat16)
        y16, _, _ = mixer(x16)
    max16 = y16.float().abs().max().item()
    print(f"[4/4] 16K FusedSwiGLURLSMixer stability | max|out|={max16:.4f} (finite={torch.isfinite(y16).all().item()})")
    assert torch.isfinite(y16).all() and max16 < 1e3, f"16K unstable: {max16}"
    print("ALL FusedSwiGLURLS (v1) TESTS PASSED!")


def test_fused_rls_v2_causality_equiv_and_grads():
    assert torch.cuda.is_available(), "CUDA required for fused Triton WY v2 test."
    torch.manual_seed(42)

    cfg = HybridSwiGLURLSConfig(
        vocab_size=1024,
        hidden_size=128,
        num_hidden_layers=4,
        num_heads=2,
        head_dim=64,
        expand_v=2.0,
        inter_multi=1.0,
        chunk_size=64,
        conv_size=4,
        intermediate_size=256,
        attn_layers=[3],
        num_attn_heads=4,
        window_size=64,
        fused_rls_v2=True,
        ttt_rank=32,
        allow_neg_eigval=True,
    )
    mixer = FusedSwiGLURLSMixerV2(cfg, layer_idx=0).cuda().to(torch.bfloat16)

    # 1. Strict causality across chunk boundary (T=128, perturb token t0=70 AND t0=63)
    for t0 in (63, 70):
        x = torch.randn(2, 128, 128, device="cuda", dtype=torch.bfloat16)
        x_pert = x.clone()
        x_pert[:, t0, :] += 5.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1, _, _ = mixer(x)
            y2, _, _ = mixer(x_pert)
        leak = (y1[:, :t0, :].float() - y2[:, :t0, :].float()).abs().max().item()
        effect = (y1[:, t0:, :].float() - y2[:, t0:, :].float()).abs().max().item()
        print(f"[v2 1/4] Causality (t0={t0}) | leak(<{t0})={leak:.3e} | effect(>={t0})={effect:.3e}")
        assert leak == 0.0, f"Causal leakage detected at t0={t0}: {leak}"
        assert effect > 1e-3, f"Perturbation had no causal effect at t0={t0}!"

    # 2. Full model forward + backward grad check across ALL 10 TTT parameters
    model = HybridSwiGLURLSForCausalLM(cfg).cuda()
    ids = torch.randint(0, 1024, (2, 128), device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    m0 = model.layers[0].attn
    for pname in [
        "w0", "w2", "w_up", "w1_v", "w1_u",
        "swiglu_alpha", "log_rls_lambda", "rls_novelty_scale", "A_log", "dt_bias",
    ]:
        p = getattr(m0, pname)
        assert p.grad is not None, f"Missing grad for {pname}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {pname}"
    print(f"[v2 2/4] Full HybridSwiGLURLSForCausalLM (fused_rls_v2=True) backward PASS | loss={loss.item():.4f}")

    # 3. Exact algebraic equivalence to sequential over-relaxed Householder prior-reverting Bayesian Leaky-RLS:
    #    W_tilde_t = gamma_t * W_{t-1} + (1 - gamma_t) * (U_1 @ V_1)
    #    W_t       = W_tilde_t + (2*sigmoid(beta_raw_t)) * (v_t - W_tilde_t @ bar_phi_k_t) @ bar_phi_k_t^T
    #    o_t       = (1 / sqrt(dh)) * W_t @ bar_phi_q_t
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        from einops import rearrange
        from fla.modules.convolution import causal_conv1d
        from fla.modules.norm.l2norm import l2_norm as fla_l2_norm
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        x_eq = torch.randn(1, 96, 128, device="cuda", dtype=torch.bfloat16)
        qkv = torch.cat([mixer.q_proj(x_eq), mixer.k_proj(x_eq), mixer.v_proj(x_eq)], dim=-1)
        qkv_w = torch.cat(
            [mixer.q_conv.weight.squeeze(1), mixer.k_conv.weight.squeeze(1), mixer.v_conv.weight.squeeze(1)],
            dim=0,
        )
        qkv, _ = causal_conv1d(x=qkv, weight=qkv_w, bias=None, activation=mixer.q_conv.activation, backend=mixer.q_conv.backend)
        q, k, v = torch.split(qkv, [mixer.key_dim, mixer.key_dim, mixer.value_dim], dim=-1)
        q = rearrange(q, "b t (h d) -> b t h d", h=mixer.num_heads)
        k = rearrange(k, "b t (h d) -> b t h d", h=mixer.num_heads)
        v = rearrange(v, "b t (h d) -> b t h d", h=mixer.num_heads)
        T = q.shape[1]

        phi_qk = mixer._batched_residual_swiglu_basis(q, k)
        a_raw = mixer.a_proj(x_eq)
        novelty = mixer._smooth_causal_rls_novelty(phi_qk[:, T:], a_raw)
        beta_raw = mixer.b_proj(x_eq) + (mixer.rls_novelty_scale.view(1, 1, mixer.num_heads) * novelty).to(x_eq.dtype)
        bar_phi_qk = fla_l2_norm(phi_qk, output_dtype=q.dtype)
        prior_q, prior_k = mixer._batched_apply_w1_prior(bar_phi_qk)
        bq = bar_phi_qk[:, :T].contiguous()
        bk = bar_phi_qk[:, T:].contiguous()
        v_res = (v - prior_k).to(v.dtype).contiguous()
        scale = mixer.d_h ** -0.5

        o_delta, _ = chunk_gated_delta_rule(
            q=bq, k=bk, v=v_res, g=a_raw, beta=beta_raw, scale=scale,
            initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=mixer.allow_neg_eigval, state_v_first=True,
            use_gate_in_kernel=True, A_log=mixer.A_log, dt_bias=mixer.dt_bias,
            chunk_size=mixer.chunk_size,
        )
        o_fused = (prior_q * scale + o_delta).float()

        W0 = torch.bmm(mixer.w1_u.float(), mixer.w1_v.float()).unsqueeze(0)  # [1, H, dv, dh]
        W = W0.clone()
        gamma = torch.exp(
            -torch.exp(mixer.A_log.float()).view(1, 1, -1)
            * F.softplus(a_raw.float() + mixer.dt_bias.float().view(1, 1, -1))
        )
        beta = (2.0 if mixer.allow_neg_eigval else 1.0) * torch.sigmoid(beta_raw.float())
        o_ref_list = []
        for t in range(T):
            gt = gamma[:, t, :, None, None]
            bt = beta[:, t, :, None, None]
            kt = bk[:, t].float()
            qt = bq[:, t].float()
            vt = v[:, t].float()
            W_tilde = gt * W + (1.0 - gt) * W0
            pred = torch.einsum("bhvd,bhd->bhv", W_tilde, kt)
            W = W_tilde + bt * torch.einsum("bhv,bhd->bhvd", vt - pred, kt)
            o_ref_list.append(scale * torch.einsum("bhvd,bhd->bhv", W, qt))
        o_ref = torch.stack(o_ref_list, dim=1)
        eq_diff = (o_fused - o_ref).abs().max().item()
    print(f"[v2 3/4] Exact Householder prior-reverting Bayesian Leaky-RLS equivalence | max|diff|={eq_diff:.3e}")
    assert eq_diff < 5e-2, f"v2 prior-centered equivalence mismatch: {eq_diff}"

    # 4. 16K forward stability check (with Householder beta in (0, 2)!)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x16 = torch.randn(1, 16384, 128, device="cuda", dtype=torch.bfloat16)
        y16, _, _ = mixer(x16)
    max16 = y16.float().abs().max().item()
    print(f"[v2 4/4] 16K FusedSwiGLURLSMixerV2 stability | max|out|={max16:.4f} (finite={torch.isfinite(y16).all().item()})")
    assert torch.isfinite(y16).all() and max16 < 1e3, f"v2 16K unstable: {max16}"
    print("ALL FusedSwiGLURLS (v2) TESTS PASSED!")


def test_fused_rls_v3_causality_equiv_and_grads():
    assert torch.cuda.is_available(), "CUDA required for fused Triton WY v3 test."
    torch.manual_seed(42)

    cfg = HybridSwiGLURLSConfig(
        vocab_size=1024,
        hidden_size=128,
        num_hidden_layers=4,
        num_heads=2,
        head_dim=64,
        expand_v=2.0,
        inter_multi=1.0,
        chunk_size=64,
        conv_size=4,
        intermediate_size=256,
        attn_layers=[3],
        num_attn_heads=4,
        window_size=64,
        fused_rls_v3=True,
    )
    mixer = FusedSwiGLURLSMixerV3(cfg, layer_idx=0).cuda().to(torch.bfloat16)

    # 1. Strict causality across chunk boundary (T=128, perturb t0=63 and t0=70)
    for t0 in (63, 70):
        x = torch.randn(2, 128, 128, device="cuda", dtype=torch.bfloat16)
        x_pert = x.clone()
        x_pert[:, t0, :] += 5.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1, _, _ = mixer(x)
            y2, _, _ = mixer(x_pert)
        leak = (y1[:, :t0, :].float() - y2[:, :t0, :].float()).abs().max().item()
        effect = (y1[:, t0:, :].float() - y2[:, t0:, :].float()).abs().max().item()
        print(f"[v3 1/4] Causality (t0={t0}) | leak(<{t0})={leak:.3e} | effect(>={t0})={effect:.3e}")
        assert leak == 0.0, f"v3 causal leakage detected at t0={t0}: {leak}"
        assert effect > 1e-3, f"v3 perturbation had no causal effect at t0={t0}!"

    # 2. Full model forward + backward grad check across ALL 12 TTT parameters
    model = HybridSwiGLURLSForCausalLM(cfg).cuda()
    ids = torch.randint(0, 1024, (2, 128), device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    m0 = model.layers[0].attn
    for pname in [
        "w0", "w2", "s0", "s2", "swiglu_alpha",
        "w1_shared", "w1_in_scale", "w1_out_scale",
        "log_rls_lambda", "p_power_raw", "A_log", "dt_bias",
    ]:
        p = getattr(m0, pname)
        assert p.grad is not None, f"Missing grad for {pname}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {pname}"
    print(f"[v3 2/4] Full HybridSwiGLURLSForCausalLM (fused_rls_v3=True) backward PASS | loss={loss.item():.4f}")

    # 3. Exact algebraic equivalence to sequential prior-reverting Bayesian Leaky-RLS
    #    with per-head full-rank prior W_{1,0}^{(h)} = diag(u_h) W1_shared diag(v_h)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        from einops import rearrange
        from fla.modules.convolution import causal_conv1d
        from fla.modules.norm.l2norm import l2_norm as fla_l2_norm
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        x_eq = torch.randn(1, 96, 128, device="cuda", dtype=torch.bfloat16)
        qkv = torch.cat([mixer.q_proj(x_eq), mixer.k_proj(x_eq), mixer.v_proj(x_eq)], dim=-1)
        qkv_w = torch.cat(
            [mixer.q_conv.weight.squeeze(1), mixer.k_conv.weight.squeeze(1), mixer.v_conv.weight.squeeze(1)],
            dim=0,
        )
        qkv, _ = causal_conv1d(x=qkv, weight=qkv_w, bias=None, activation=mixer.q_conv.activation, backend=mixer.q_conv.backend)
        q, k, v = torch.split(qkv, [mixer.key_dim, mixer.key_dim, mixer.value_dim], dim=-1)
        q = rearrange(q, "b t (h d) -> b t h d", h=mixer.num_heads)
        k = rearrange(k, "b t (h d) -> b t h d", h=mixer.num_heads)
        v = rearrange(v, "b t (h d) -> b t h d", h=mixer.num_heads)
        T = q.shape[1]

        phi_qk = mixer._batched_residual_swiglu_basis(q, k)
        phi_q, phi_k = phi_qk[:, :T], phi_qk[:, T:]
        a_raw = mixer.a_proj(x_eq)
        p_scale = mixer._causal_precision_scale(phi_k, a_raw)
        bar_phi_qk = fla_l2_norm(torch.cat([phi_q * p_scale, phi_k * p_scale], dim=1), output_dtype=q.dtype)
        prior_q, prior_k = mixer._batched_apply_w1_prior(bar_phi_qk)
        bq = bar_phi_qk[:, :T].contiguous()
        bk = bar_phi_qk[:, T:].contiguous()
        v_res = (v - prior_k).to(v.dtype).contiguous()
        beta_raw = mixer.b_proj(x_eq)
        scale = mixer.d_h ** -0.5

        o_delta, _ = chunk_gated_delta_rule(
            q=bq, k=bk, v=v_res, g=a_raw, beta=beta_raw, scale=scale,
            initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False, state_v_first=True,
            use_gate_in_kernel=True, A_log=mixer.A_log, dt_bias=mixer.dt_bias,
            chunk_size=mixer.chunk_size,
        )
        o_fused = (prior_q * scale + o_delta).float()

        W0 = (
            mixer.w1_out_scale.float().unsqueeze(-1)
            * mixer.w1_shared.float().unsqueeze(0)
            * mixer.w1_in_scale.float().unsqueeze(1)
        ).unsqueeze(0)  # [1, H, dv, dh]
        W = W0.clone()
        gamma = torch.exp(
            -torch.exp(mixer.A_log.float()).view(1, 1, -1)
            * F.softplus(a_raw.float() + mixer.dt_bias.float().view(1, 1, -1))
        )
        beta = torch.sigmoid(beta_raw.float())
        o_ref_list = []
        for t in range(T):
            gt = gamma[:, t, :, None, None]
            bt = beta[:, t, :, None, None]
            kt = bk[:, t].float()
            qt = bq[:, t].float()
            vt = v[:, t].float()
            W_tilde = gt * W + (1.0 - gt) * W0
            pred = torch.einsum("bhvd,bhd->bhv", W_tilde, kt)
            W = W_tilde + bt * torch.einsum("bhv,bhd->bhvd", vt - pred, kt)
            o_ref_list.append(scale * torch.einsum("bhvd,bhd->bhv", W, qt))
        o_ref = torch.stack(o_ref_list, dim=1)
        eq_diff = (o_fused - o_ref).abs().max().item()
    print(f"[v3 3/4] Exact shared-full-rank prior-reverting Bayesian Leaky-RLS equivalence | max|diff|={eq_diff:.3e}")
    assert eq_diff < 5e-2, f"v3 prior-centered equivalence mismatch: {eq_diff}"

    # 4. 16K forward stability check
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x16 = torch.randn(1, 16384, 128, device="cuda", dtype=torch.bfloat16)
        y16, _, _ = mixer(x16)
    max16 = y16.float().abs().max().item()
    print(f"[v3 4/4] 16K FusedSwiGLURLSMixerV3 stability | max|out|={max16:.4f} (finite={torch.isfinite(y16).all().item()})")
    assert torch.isfinite(y16).all() and max16 < 1e3, f"v3 16K unstable: {max16}"
    print("ALL FusedSwiGLURLS (v3) TESTS PASSED!")


if __name__ == "__main__":
    test_fused_rls_causality_and_grads()
    test_fused_rls_v2_causality_equiv_and_grads()
    test_fused_rls_v3_causality_equiv_and_grads()
