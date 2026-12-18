"""
Unified apples-to-apples FineWeb-Edu pretraining harness.

All architectures built via `src.models.build_unified_model` share identical:
  - Token stream & cached 2M-token validation split (`src.data`)
  - 2-group AdamW (`_no_weight_decay` respected) & cosine LR schedule (`src.optim`)
  - FusedLinearCrossEntropyLoss during training (matched peak VRAM)
  - BF16 autocast, grad clip 1.0, exact length-extrapolation eval (2K..16K)
  - Periodic checkpointing with O(1) instant `--resume` support for long 1B-token runs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.data import (
    build_or_load_train_tokens_mmap,
    build_val_tokens,
    mmap_batch_stream,
    train_batch_stream,
)
from src.models import ALL_ARCH_CHOICES, ARCH_ALIASES, build_unified_model
from src.optim import build_adamw, build_cosine_schedule


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_ppls(
    model: torch.nn.Module,
    val_ids: torch.Tensor,
    lengths: Tuple[int, ...] = (2048, 4096, 8192, 16384),
    n_batches: int = 16,
    device: str = "cuda",
) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for L in lengths:
        max_batches = len(val_ids) // L
        nb = min(n_batches, max_batches)
        if nb == 0:
            continue
        tot_loss = 0.0
        for i in range(nb):
            x = val_ids[i * L : (i + 1) * L].unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=x).loss
            tot_loss += float(loss.item())
        mean_loss = tot_loss / nb
        out[str(L)] = round(math.exp(min(mean_loss, 20.0)), 2)
    model.train()
    return out


def collect_telemetry(model: torch.nn.Module) -> Dict[str, list]:
    telemetry: Dict[str, list] = {}
    rls_lambdas = [
        round(F.softplus(m.log_rls_lambda.float()).mean().item(), 4)
        for m in model.modules()
        if hasattr(m, "log_rls_lambda")
    ]
    if rls_lambdas:
        telemetry["rls_lambdas"] = rls_lambdas

    swiglu_alpha_abs = [
        round(m.swiglu_alpha.float().abs().mean().item(), 4)
        for m in model.modules()
        if hasattr(m, "swiglu_alpha") and m.swiglu_alpha is not None
    ]
    if swiglu_alpha_abs:
        telemetry["swiglu_alpha_abs"] = swiglu_alpha_abs

    p_power = [
        round((0.5 * torch.sigmoid(m.p_power_raw.float())).mean().item(), 4)
        for m in model.modules()
        if hasattr(m, "p_power_raw") and m.p_power_raw is not None
    ]
    if p_power:
        telemetry["p_power"] = p_power

    w1_prior_rms = []
    for m in model.modules():
        if hasattr(m, "w1_shared") and m.w1_shared is not None:
            w1_prior_rms.append(round(m.w1_shared.float().pow(2).mean().sqrt().item(), 4))
        elif hasattr(m, "w1") and isinstance(m.w1, torch.nn.Parameter):
            w1_prior_rms.append(round(m.w1.float().pow(2).mean().sqrt().item(), 4))
    if w1_prior_rms:
        telemetry["w1_prior_rms"] = w1_prior_rms

    mesa_lambdas = [
        round(
            (
                F.softplus(m.lambda_params.float()) + getattr(m, "lambda_lower_bound", 0.25)
            ).mean().item(),
            4,
        )
        for m in model.modules()
        if hasattr(m, "lambda_params")
    ]
    if mesa_lambdas:
        telemetry["mesa_lambdas"] = mesa_lambdas

    return telemetry


def main() -> None:
    p = argparse.ArgumentParser(description="Unified apples-to-apples FineWeb-Edu trainer.")
    p.add_argument("--arch", type=str, required=True, choices=ALL_ARCH_CHOICES)
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--total_tokens", type=int, default=1_000_000_000)
    p.add_argument("--steps", type=int, default=0, help="Explicit steps (overrides --total_tokens if > 0).")
    p.add_argument("--warmup", type=int, default=-1, help="Warmup steps (<0 -> 5%% of steps, capped [100, 1000]).")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--hidden_size", type=int, default=768)
    p.add_argument("--num_layers", type=int, default=12)
    p.add_argument("--window_size", type=int, default=256)
    p.add_argument("--chunk_size", type=int, default=64)
    p.add_argument("--swiglu_alpha_init", type=float, default=0.1)
    p.add_argument("--w1_prior_init_std", type=float, default=0.01)
    p.add_argument("--rls_init_lambda", type=float, default=0.1)
    p.add_argument("--intermediate_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--save_every", type=int, default=3000)
    p.add_argument("--eval_batches", type=int, default=16)
    p.add_argument("--final_eval_batches", type=int, default=16)
    p.add_argument("--eval_lengths", nargs="+", type=int, default=[2048, 4096, 8192, 16384])
    p.add_argument("--val_tokens", type=int, default=2_000_000)
    p.add_argument("--val_cache_path", type=str, default="data_cache/fineweb_val_2m_gpt2.pt")
    p.add_argument(
        "--train_cache_path",
        type=str,
        default="",
        help="Optional local uint16 memmap path for offline deterministic training batches.",
    )
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_ckpt_dir", type=str, default="ckpts_unified_1b")
    p.add_argument("--no_save_ckpt", action="store_true", help="Skip saving final weights (useful for sweeps).")
    p.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if present.")
    p.add_argument("--out_json", type=str, required=True)
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = args.steps if args.steps > 0 else int(round(args.total_tokens / toks_per_step))
    warmup_steps = (
        args.warmup
        if args.warmup >= 0
        else min(1000, max(100, int(round(0.05 * total_steps))))
    )
    args.arch = ARCH_ALIASES.get(args.arch, args.arch)
    run_name = args.run_name or args.arch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== Unified FineWeb-Edu Run: {run_name} (arch={args.arch}) ===")
    print(
        f"GPU={gpu_name} | steps={total_steps:,} (warmup={warmup_steps}) | "
        f"toks/step={toks_per_step:,} | total_toks={total_steps * toks_per_step / 1e6:.2f}M | "
        f"lr={args.lr} | wd={args.weight_decay} | seed={args.seed}"
    )

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.model_max_length = int(1e9)
    val_ids, skip_docs = build_val_tokens(
        tokenizer, val_tokens_target=args.val_tokens, cache_path=args.val_cache_path
    )

    os.makedirs(args.save_ckpt_dir, exist_ok=True)
    resume_path = os.path.join(args.save_ckpt_dir, f"{run_name}_seed{args.seed}_latest.pt")
    final_ckpt_path = os.path.join(args.save_ckpt_dir, f"{run_name}_seed{args.seed}.pt")

    if (
        args.resume
        and not args.no_save_ckpt
        and os.path.exists(final_ckpt_path)
        and os.path.exists(args.out_json)
    ):
        print(
            f"[skip] {run_name} already completed ({final_ckpt_path} & {args.out_json} exist)."
        )
        return

    set_seed(args.seed)
    model = build_unified_model(
        arch=args.arch,
        vocab_size=tokenizer.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        seq_len=args.seq_len,
        window_size=args.window_size,
        chunk_size=args.chunk_size,
        seed=args.seed,
        intermediate_size_override=args.intermediate_size,
        swiglu_alpha_init=args.swiglu_alpha_init,
        w1_prior_init_std=args.w1_prior_init_std,
        rls_init_lambda=args.rls_init_lambda,
    ).cuda()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    opt, n_decay, n_nodecay = build_adamw(
        model, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, args.beta2)
    )
    sched = build_cosine_schedule(
        opt, warmup_steps=warmup_steps, total_steps=total_steps, min_lr_ratio=args.min_lr_ratio
    )
    print(
        f"[{run_name}] params={n_params:.2f}M "
        f"(decay={n_decay/1e6:.2f}M, no_decay={n_nodecay/1e6:.3f}M)"
    )

    start_step = 0
    val_curve: Dict[str, float] = {}
    stream_state: Dict[str, int] = {"docs_seen": 0}

    if args.resume and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cuda", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start_step = int(ckpt["step"])
        val_curve = dict(ckpt.get("val_curve", {}))
        stream_state["docs_seen"] = int(ckpt.get("docs_seen", 0))
        print(
            f"[resume] Restored {resume_path} at step {start_step}/{total_steps} "
            f"(docs_seen={stream_state['docs_seen']:,})"
        )

    if args.train_cache_path:
        total_tokens_needed = total_steps * toks_per_step
        mm = build_or_load_train_tokens_mmap(
            tokenizer,
            skip_docs=skip_docs,
            target_tokens=total_tokens_needed,
            cache_path=args.train_cache_path,
        )
        stream = mmap_batch_stream(
            mm,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            start_token_offset=start_step * toks_per_step,
        )
    else:
        stream = train_batch_stream(
            tokenizer,
            skip_docs=skip_docs,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            state=stream_state,
        )

    torch.cuda.reset_peak_memory_stats()
    model.train()
    t0 = time.time()
    timer_warmup_step = start_step + min(5, max(1, (total_steps - start_step) // 10))
    t_steady = None
    eval_sec = 0.0
    post_warmup_gnorms = []

    for step in range(start_step + 1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(args.grad_accum):
            batch = next(stream).cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=batch, labels=batch).loss / args.grad_accum
            loss.backward()
            loss_accum += float(loss.item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        if step > warmup_steps and math.isfinite(gnorm):
            post_warmup_gnorms.append(gnorm)
        opt.step()
        sched.step()

        if step == timer_warmup_step:
            torch.cuda.synchronize()
            t_steady = time.time()

        if step == start_step + 1 or step % args.log_every == 0 or step == total_steps:
            elapsed = (time.time() - t0) / 60.0
            print(
                f"[{run_name}] step {step:5d}/{total_steps} | "
                f"lr {sched.get_last_lr()[0]:.2e} | loss {loss_accum:.4f} | gnorm {gnorm:.2f} | {elapsed:.1f}m",
                flush=True,
            )

        if args.eval_every > 0 and step % args.eval_every == 0 and step < total_steps:
            torch.cuda.synchronize()
            t_ev = time.time()
            mid_ppl = eval_ppls(
                model, val_ids, lengths=(args.seq_len,), n_batches=args.eval_batches
            )
            torch.cuda.synchronize()
            if t_steady is not None:
                eval_sec += time.time() - t_ev
            val_curve[str(step)] = mid_ppl[str(args.seq_len)]
            print(
                f"  [val @ step {step}] T={args.seq_len} PPL: {mid_ppl[str(args.seq_len)]}",
                flush=True,
            )

        if args.save_every > 0 and step % args.save_every == 0 and step < total_steps:
            tmp_resume = f"{resume_path}.tmp"
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "val_curve": val_curve,
                    "docs_seen": stream_state["docs_seen"],
                },
                tmp_resume,
            )
            os.replace(tmp_resume, resume_path)
            print(f"  [ckpt @ step {step}] Saved atomic resume state -> {resume_path}", flush=True)

    torch.cuda.synchronize()
    steady_sec = max(1e-6, (time.time() - (t_steady or t0)) - eval_sec)
    steady_steps = max(1, total_steps - timer_warmup_step)
    tok_per_sec = round((steady_steps * toks_per_step) / steady_sec, 1)
    steady_min = round((steady_sec / steady_steps) * total_steps / 60.0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    ppls = eval_ppls(
        model,
        val_ids,
        lengths=tuple(args.eval_lengths),
        n_batches=args.final_eval_batches,
    )
    val_curve[str(total_steps)] = ppls[str(args.seq_len)]
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    telemetry = collect_telemetry(model)

    if post_warmup_gnorms:
        gn_t = torch.tensor(post_warmup_gnorms, dtype=torch.float32)
        grad_stats = {
            "p50": round(float(gn_t.quantile(0.50).item()), 3),
            "p95": round(float(gn_t.quantile(0.95).item()), 3),
            "max": round(float(gn_t.max().item()), 3),
        }
    else:
        grad_stats = {}

    print(
        f"-> {run_name} FINAL PPLs: {ppls} | gnorm(p50/p95/max): {grad_stats} | "
        f"steady: {steady_min}m ({tok_per_sec:,.1f} tok/s) | "
        f"VRAM: {peak_vram_gb} GB | total: {elapsed_min}m",
        flush=True,
    )
    if telemetry:
        print(f"-> telemetry: {telemetry}", flush=True)

    if not args.no_save_ckpt:
        tmp_final = f"{final_ckpt_path}.tmp"
        torch.save(model.state_dict(), tmp_final)
        os.replace(tmp_final, final_ckpt_path)
        print(f"Saved final weights -> {final_ckpt_path}")
    else:
        final_ckpt_path = None
    if os.path.exists(resume_path):
        os.remove(resume_path)

    result = {
        "run_name": run_name,
        "arch": args.arch,
        "gpu": gpu_name,
        "params_m": round(n_params, 2),
        "n_decay_m": round(n_decay / 1e6, 2),
        "n_nodecay_m": round(n_nodecay / 1e6, 3),
        "steps": total_steps,
        "warmup": warmup_steps,
        "tokens_m": round((total_steps * toks_per_step) / 1e6, 2),
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "chunk_size": args.chunk_size,
        "swiglu_alpha_init": args.swiglu_alpha_init,
        "w1_prior_init_std": args.w1_prior_init_std,
        "rls_init_lambda": args.rls_init_lambda,
        "seed": args.seed,
        "ppls": ppls,
        "val_curve": val_curve,
        "grad_stats": grad_stats,
        "tok_per_sec": tok_per_sec,
        "steady_min": steady_min,
        "elapsed_min": elapsed_min,
        "peak_vram_gb": peak_vram_gb,
        "telemetry": telemetry,
        "ckpt_path": final_ckpt_path,
    }

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved results JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
