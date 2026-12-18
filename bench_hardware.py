"""
Standardized single-GPU hardware benchmark for all unified models (~3 minutes total).

Decouples hardware-dependent metrics from multi-GPU/heterogeneous Slurm training runs:
  1. Training throughput (tok/s) and peak VRAM (GB) at B=16, T=2048 in BF16 + FusedLinearCE
     (exact training step: forward + backward + grad clip + AdamW step; matches Table 7)
  2. Inference prefill latency (ms) and peak VRAM (GB) across T in {2048, 4096, 8192, 16384}
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
import torch

from src.models import build_unified_model
from src.optim import build_adamw


DEFAULT_ARCHS = [
    "ours_8b_full_v3",
    "ours_8b_no_foof",
    "ours_8a_prior_rls",
    "ours_8b_pure_12",
    "gated_deltanet_swa",
    "gated_deltanet_pure",
    "mesa_net_swa",
    "transformer_pp",
    "lact_vanilla",
]


def bench_train_step(
    model: torch.nn.Module,
    batch_size: int = 16,
    seq_len: int = 2048,
    warmup: int = 5,
    iters: int = 20,
    device: str = "cuda",
) -> dict:
    opt, _, _ = build_adamw(model, lr=6e-4, weight_decay=0.1)
    model.train()
    x = torch.randint(0, 50257, (batch_size, seq_len), device=device)

    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    tok_per_sec = (iters * batch_size * seq_len) / dt
    del opt, x
    model.zero_grad(set_to_none=True)
    return {
        "train_tok_per_sec": round(tok_per_sec, 1),
        "train_step_ms": round(1000.0 * dt / iters, 2),
        "train_peak_vram_gb": round(peak_gb, 2),
    }


@torch.no_grad()
def bench_prefill(
    model: torch.nn.Module,
    lengths=(2048, 4096, 8192, 16384),
    warmup: int = 3,
    iters: int = 10,
    device: str = "cuda",
) -> dict:
    model.eval()
    out = {}
    for L in lengths:
        torch.cuda.empty_cache()
        x = torch.randint(0, 50257, (1, L), device=device)
        try:
            for _ in range(warmup):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(input_ids=x).logits
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(iters):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(input_ids=x).logits
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            out[str(L)] = {
                "ms": round(1000.0 * dt / iters, 2),
                "tok_per_sec": round((iters * L) / dt, 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            }
        except torch.cuda.OutOfMemoryError:
            out[str(L)] = {"oom": True}
            torch.cuda.empty_cache()
        del x
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Standardized single-GPU hardware benchmark.")
    p.add_argument("--archs", nargs="+", default=DEFAULT_ARCHS)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--train_iters", type=int, default=20)
    p.add_argument("--prefill_iters", type=int, default=10)
    p.add_argument("--out_json", type=str, default="hardware_benchmark_unified.json")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Standardized Single-GPU Hardware Benchmark ({gpu_name}) ===")

    results = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "models": {},
    }

    for arch in args.archs:
        torch.cuda.empty_cache()
        model = build_unified_model(arch=arch, vocab_size=50257, seed=42).cuda()
        params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

        try:
            train_stats = bench_train_step(
                model,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                iters=args.train_iters,
            )
        except torch.cuda.OutOfMemoryError:
            train_stats = {"oom": True}
            torch.cuda.empty_cache()

        prefill_stats = bench_prefill(model, iters=args.prefill_iters)
        results["models"][arch] = {
            "params_m": params_m,
            "train": train_stats,
            "prefill": prefill_stats,
        }

        t_tps = train_stats.get("train_tok_per_sec", "OOM")
        t_vram = train_stats.get("train_peak_vram_gb", "OOM")
        p2k = prefill_stats.get("2048", {}).get("ms", "OOM")
        p16k = prefill_stats.get("16384", {}).get("ms", "OOM")
        print(
            f"  {arch:20s} | {params_m:6.2f}M | train: {str(t_tps):>8s} tok/s ({t_vram} GB) | "
            f"prefill 2K={p2k}ms, 16K={p16k}ms",
            flush=True,
        )

        del model
        gc.collect()
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved hardware benchmark -> {args.out_json}")


if __name__ == "__main__":
    main()
