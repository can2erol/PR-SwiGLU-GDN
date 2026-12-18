import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import math
import time
import torch

from lact_llm.lact_model import LaCTSWIGLUConfig, LaCTForCausalLM


def make_mqar_batch(
    batch_size: int,
    seq_len: int,
    num_kv_pairs: int,
    vocab_size: int,
    device: torch.device,
    generator: torch.Generator = None,
):
    """
    Layout: [k_1, v_1, ..., k_K, v_K] + [distractor noise] + [k_pi(1), v_pi(1), ..., k_pi(K), v_pi(K)]
    """
    assert 4 * num_kv_pairs < seq_len, "seq_len too short"
    k_lo, k_hi = 1, max(2, vocab_size // 3)
    v_lo, v_hi = vocab_size // 3, max((vocab_size // 3) + 1, (2 * vocab_size) // 3)
    n_lo, n_hi = max((2 * vocab_size) // 3, v_lo + 1), vocab_size

    x = torch.randint(n_lo, n_hi, (batch_size, seq_len), device=device, generator=generator)
    labels = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)

    for b in range(batch_size):
        keys = torch.randperm(k_hi - k_lo, device=device, generator=generator)[:num_kv_pairs] + k_lo
        vals = torch.randint(v_lo, v_hi, (num_kv_pairs,), device=device, generator=generator)

        x[b, 0 : 2 * num_kv_pairs : 2] = keys
        x[b, 1 : 2 * num_kv_pairs : 2] = vals

        perm = torch.randperm(num_kv_pairs, device=device, generator=generator)
        q_start = seq_len - 2 * num_kv_pairs
        x[b, q_start::2] = keys[perm]
        x[b, q_start + 1 :: 2] = vals[perm]
        labels[b, q_start + 1 :: 2] = vals[perm]

    return x, labels


@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def eval_mqar(model, lengths, num_kv_pairs, vocab_size, n_batches=16, batch_size=8):
    model.eval()
    device = next(model.parameters()).device
    results = {}
    for seq_len in lengths:
        gen = torch.Generator(device=device).manual_seed(10000 + seq_len)
        correct, total = 0, 0
        for _ in range(n_batches):
            x, labels = make_mqar_batch(batch_size, seq_len, num_kv_pairs, vocab_size, device, generator=gen)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x).logits
            preds = logits[:, :-1, :].argmax(dim=-1)
            tgt = labels[:, 1:]
            mask = tgt != -100
            correct += (preds[mask] == tgt[mask]).sum().item()
            total += mask.sum().item()
        results[str(seq_len)] = round(100.0 * correct / max(1, total), 2)
    model.train()
    return results


def build_model(mode, args):
    abl_specs = {
        "abl_r0_gdn_rand":     dict(det=False, swiglu=False, prior=False, foof=False),
        "abl_r1_det_decay":    dict(det=True,  swiglu=False, prior=False, foof=False),
        "abl_r2_w1_prior":     dict(det=True,  swiglu=False, prior=True,  foof=False),
        "abl_r3_swiglu_basis": dict(det=True,  swiglu=True,  prior=False, foof=False),
        "abl_r4_diag_foof":    dict(det=True,  swiglu=False, prior=False, foof=True),
        "abl_r5_full_v3":      dict(det=True,  swiglu=True,  prior=True,  foof=True),
    }
    if mode in abl_specs:
        from src.pr_swiglu_gdn import HybridSwiGLURLSConfig, HybridSwiGLURLSForCausalLM

        sp = abl_specs[mode]
        head_dim = args.hidden_size // args.num_lact_heads
        base_inter = args.hidden_size * 2
        # Deduct exact shared-matrix cost from 4 MLPs so every row is <= 3.45M iso-param
        extra_mats = (2 if sp["swiglu"] else 0) + (2 if sp["prior"] else 0)  # in units of head_dim^2 per layer
        deduct = (extra_mats * head_dim * head_dim) // (4 * args.hidden_size)
        inter = max(128, ((base_inter - deduct) // 8) * 8)
        attn_idx = args.attn_layer if args.attn_layer >= 0 else (args.num_layers - 1)
        cfg = HybridSwiGLURLSConfig(
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_layers,
            num_heads=args.num_lact_heads,
            head_dim=head_dim,
            expand_v=2.0,
            inter_multi=1.0,
            chunk_size=args.chunk_size,
            conv_size=4,
            rls_init_lambda=args.init_lambda,
            fused_rls_v3=True,
            use_det_decay=sp["det"],
            use_swiglu_basis=sp["swiglu"],
            use_w1_prior=sp["prior"],
            use_diag_foof=sp["foof"],
            intermediate_size=inter,
            attn_layers=[attn_idx],
            num_attn_heads=args.num_attn_heads,
            window_size=args.window_size,
            max_position_embeddings=args.seq_len,
            initializer_range=0.02,
            fuse_cross_entropy=False,
        )
        return HybridSwiGLURLSForCausalLM(cfg)
    if mode in ("hybrid_fused_rls", "hybrid_fused_rls_v3"):
        from src.pr_swiglu_gdn import HybridSwiGLURLSConfig, HybridSwiGLURLSForCausalLM

        head_dim = args.hidden_size // args.num_lact_heads
        # Match 3:1 GatedDeltaNet (inter=512 at d=256) iso-parameter budget
        base_inter = args.hidden_size * 2
        if mode == "hybrid_fused_rls":
            # 3 RLS layers * H * (2*dh^2 + 2*dh^2) = 12 * H * dh^2 -> deduct from 4 MLPs (12*d*inter)
            inter = max(128, base_inter - (args.num_lact_heads * head_dim * head_dim) // args.hidden_size)
        else:
            # Cross-head shared full-rank: ~1/4 the TTT matrix params
            inter = max(128, base_inter - ((head_dim * head_dim) // args.hidden_size))
        # Align to 16
        inter = (inter // 16) * 16
        attn_idx = args.attn_layer if args.attn_layer >= 0 else (args.num_layers - 1)
        cfg = HybridSwiGLURLSConfig(
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_layers,
            num_heads=args.num_lact_heads,
            head_dim=head_dim,
            expand_v=2.0,
            inter_multi=1.0,
            chunk_size=args.chunk_size,
            conv_size=4,
            rls_init_lambda=args.init_lambda,
            fused_rls=(mode == "hybrid_fused_rls"),
            fused_rls_v3=(mode == "hybrid_fused_rls_v3"),
            intermediate_size=inter,
            attn_layers=[attn_idx],
            num_attn_heads=args.num_attn_heads,
            window_size=args.window_size,
            max_position_embeddings=args.seq_len,
            initializer_range=0.02,
            fuse_cross_entropy=False,
        )
        return HybridSwiGLURLSForCausalLM(cfg)
    elif mode == "gated_deltanet_swa":
        from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM

        head_dim = args.hidden_size // args.num_lact_heads
        attn_idx = args.attn_layer if args.attn_layer >= 0 else (args.num_layers - 1)
        cfg = GatedDeltaNetConfig(
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_layers,
            num_heads=args.num_lact_heads,
            head_dim=head_dim,
            expand_v=2.0,
            use_gate=True,
            use_short_conv=True,
            conv_size=4,
            intermediate_size=args.hidden_size * 2,
            attn={
                "layers": [attn_idx],
                "num_heads": args.num_attn_heads,
                "window_size": args.window_size,
            },
            max_position_embeddings=args.seq_len,
            tie_word_embeddings=False,
            initializer_range=0.02,
            use_cache=False,
            fuse_cross_entropy=False,
        )
        return GatedDeltaNetForCausalLM(cfg)
    else:
        cfg = LaCTSWIGLUConfig(
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_layers,
            num_attn_heads=args.num_attn_heads,
            num_lact_heads=args.num_lact_heads,
            inter_multi=1,
            window_size=args.window_size,
            lact_chunk_size=args.chunk_size,
            use_muon=True,
            use_momentum=True,
            ttt_nope=True,
            ttt_loss_type=mode,
            rls_cg_iters=args.cg_iters,
            rls_init_lambda=args.init_lambda,
            fp32_states=True,
            initializer_range=0.02,
        )
        return LaCTForCausalLM(cfg)


def train_one(mode, args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    model = build_model(mode, args).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    def lr_lambda(step):
        if step < args.warmup:
            return max(0.01, (step + 1) / args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    t0 = time.time()
    t_steady = None
    timer_warmup = min(20, max(1, args.steps // 10))

    print(f"\n================ MQAR {mode} ({n_params:.2f}M | {args.steps} steps, T={args.seq_len}, K={args.num_kv_pairs}, V={args.vocab_size}, C={args.chunk_size}) ================")
    for step in range(1, args.steps + 1):
        x, labels = make_mqar_batch(args.batch_size, args.seq_len, args.num_kv_pairs, args.vocab_size, device, generator=gen)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == timer_warmup:
            torch.cuda.synchronize()
            t_steady = time.time()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = (time.time() - t0) / 60.0
            print(f"[{mode}] step {step:4d}/{args.steps} | lr {sched.get_last_lr()[0]:.1e} | loss {loss.item():.3f} | {elapsed:.1f}m")

    torch.cuda.synchronize()
    steady_sec = time.time() - t_steady
    steady_steps = args.steps - timer_warmup
    tok_per_sec = round((steady_steps * args.batch_size * args.seq_len) / steady_sec, 1)

    accs = eval_mqar(model, args.eval_lengths, args.num_kv_pairs, args.vocab_size)
    elapsed = round((time.time() - t0) / 60.0, 2)
    print(f"  -> {mode} ({n_params:.2f}M) MQAR Acc (%): {accs} | {tok_per_sec} tok/s | total: {elapsed}m")
    return {"params_m": round(n_params, 2), "acc": accs, "tok_per_sec": tok_per_sec, "elapsed_min": elapsed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--modes",
        nargs="+",
        default=[
            "dot_product",
            "dot_product_leaky",
            "bayesian_leaky_rls_diag",
            "rls_frozen_basis_diag",
            "rls_frozen_basis_full",
            "rls_residual_w0w2_diag",
            "rls_residual_w0w2_full",
        ],
    )
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--num_kv_pairs", type=int, default=6)
    p.add_argument("--eval_lengths", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--vocab_size", type=int, default=32)
    p.add_argument("--chunk_size", type=int, default=64)
    p.add_argument("--window_size", type=int, default=16)
    p.add_argument("--attn_layer", type=int, default=-1, help="SWA layer index for 3:1 hybrids (-1 => last layer).")
    p.add_argument("--hidden_size", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_attn_heads", type=int, default=4)
    p.add_argument("--num_lact_heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--cg_iters", type=int, default=5)
    p.add_argument("--init_lambda", type=float, default=0.001)
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_json", type=str, default="mqar_basis_shootout_seed42.json")
    args = p.parse_args()

    summary = {}
    for mode in args.modes:
        summary[mode] = train_one(mode, args)

    print("\n=== MQAR BASIS SHOOTOUT ===")
    print(json.dumps(summary, indent=2))
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
