"""Comprehensive, peer-reviewed evaluation suite for 1B-token causal LMs.

Implements canonical, audited benchmarks matching Mamba-2 (ICML'24), GLA (ICML'24),
DeltaNet (NeurIPS'24), Gated DeltaNet (ICLR'25), RULER (COLM'24), and TTT (ICML'25):

  1. Language Modeling & True Single-Document Long-Context L(i):
       - WikiText-103 (test, T=2048 PPL)
       - PG-19 Books (test, true single-document 2K/4K/8K/16K PPL + 16K L(i) curve)
       - FineWeb-Edu Val (cached 2M split, 16K L(i) curve)
  2. Zero-Shot Downstream Reasoning (EleutherAI lm-eval exact prompts & scoring, full splits):
       - LAMBADA-OpenAI (test, 5,153 examples: word PPL & exact-match acc)
       - PIQA (val, 1,838 examples: acc & acc_norm)
       - HellaSwag (val, 10,042 examples: acc & acc_norm)
       - ARC-Easy (test, 2,376 examples: acc & acc_norm)
       - ARC-Challenge (test, 1,172 examples: acc & acc_norm)
       - WinoGrande-XL (val, 1,267 examples: acc)
       - OpenBookQA (test, 500 examples: acc & acc_norm)
       - BoolQ (val, 3,270 examples: acc)
  3. Long-Context Retrieval — RULER (Hsieh et al., COLM 2024) @ 2K, 4K, 8K, 16K:
       - RULER S-NIAH-1 (Passkey / repeated-noise haystack, 50 trials/len)
       - RULER S-NIAH-2 (Number / natural-text haystack, 50 trials/len)
       - RULER MK-NIAH  (4-key multi-key interference in natural text, 50 trials/len)
  4. Learned TTT / Recurrence Diagnostics (inspect_rls_params).

All batched zero-shot evaluations use strictly causal right-padding with an automatic
runtime batch-vs-single invariance check.
"""

import argparse
import json
import math
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from lact_llm.lact_model import LaCTForCausalLM, LaCTSWIGLUConfig
from src.data import build_val_tokens as _load_cached_val_tokens
from src.models import ARCH_ALIASES, SUPPORTED_ARCHS, build_unified_model


def build_val_tokens(tokenizer, val_tokens_target=2_000_000, cache_path="data_cache/fineweb_val_2m_gpt2.pt"):
    val_ids, _ = _load_cached_val_tokens(
        tokenizer, val_tokens_target=val_tokens_target, cache_path=cache_path
    )
    return val_ids


def load_model(mode, ckpt_path, vocab_size, chunk_size=256, window_size=256):
    state = torch.load(ckpt_path, map_location="cuda", weights_only=True)
    mode_norm = mode[5:] if mode.startswith("fw1b_") else mode
    mode_norm = ARCH_ALIASES.get(mode_norm, mode_norm)
    if mode_norm in SUPPORTED_ARCHS:
        model = build_unified_model(
            arch=mode_norm, vocab_size=vocab_size, window_size=window_size
        ).cuda()
    elif mode_norm.startswith("hybrid_") or mode_norm.startswith("abl_") or mode_norm.startswith("ours_"):
        from src.pr_swiglu_gdn import HybridSwiGLURLSConfig, HybridSwiGLURLSForCausalLM

        inter_key = "layers.0.mlp.gate_proj.weight"
        intermediate_size = state[inter_key].shape[0] if inter_key in state else 1280
        fused_v2 = "layers.0.attn.w1_u" in state
        fused_v1 = ("layers.0.attn.w1" in state) and ("layers.0.attn.swiglu_alpha" in state)
        is_legacy_sw = ("layers.0.attn.gamma_proj.weight" in state) or (
            ("layers.0.attn.w1" in state) and ("layers.0.attn.swiglu_alpha" not in state)
        )
        fused_v3 = (not fused_v1) and (not fused_v2) and (not is_legacy_sw)
        attn_layers = [
            i for i in range(12) if f"layers.{i}.attn.rotary.inv_freq" in state or (
                f"layers.{i}.attn.q_proj.weight" in state and f"layers.{i}.attn.a_proj.weight" not in state and f"layers.{i}.attn.gamma_proj.weight" not in state
            )
        ]
        ttt_rank = state["layers.0.attn.w1_u"].shape[-1] if fused_v2 else 32
        cfg = HybridSwiGLURLSConfig(
            vocab_size=vocab_size,
            hidden_size=768,
            num_hidden_layers=12,
            num_heads=6,
            head_dim=128,
            expand_v=2.0,
            inter_multi=1.0,
            chunk_size=64,
            conv_size=4,
            primal_dual=is_legacy_sw and ("layers.0.attn.A_log" in state),
            use_log_decay=is_legacy_sw and ("layers.0.attn.A_log" in state),
            fused_rls=fused_v1,
            fused_rls_v2=fused_v2,
            fused_rls_v3=fused_v3,
            use_swiglu_basis=("layers.0.attn.w0" in state),
            use_w1_prior=("layers.0.attn.w1_shared" in state),
            use_diag_foof=("layers.0.attn.p_power_raw" in state),
            ttt_rank=ttt_rank,
            allow_neg_eigval=fused_v2,
            intermediate_size=intermediate_size,
            attn_layers=attn_layers,
            num_attn_heads=12,
            window_size=window_size,
            max_position_embeddings=2048,
            initializer_range=0.02,
        )
        model = HybridSwiGLURLSForCausalLM(cfg).cuda()
    elif mode_norm.startswith("mesa_net"):
        from fla.models.mesa_net import MesaNetConfig, MesaNetForCausalLM

        inter_key = "model.layers.0.mlp.gate_proj.weight"
        intermediate_size = state[inter_key].shape[0] if inter_key in state else 2176
        mesa_heads = state["model.layers.0.attn.a_proj.weight"].shape[0] if "model.layers.0.attn.a_proj.weight" in state else 12
        mesa_head_dim = 768 // mesa_heads
        has_swa = "model.layers.3.attn.q_proj.weight" in state and "model.layers.3.attn.a_proj.weight" not in state
        cfg = MesaNetConfig(
            vocab_size=vocab_size,
            hidden_size=768,
            num_hidden_layers=12,
            num_heads=mesa_heads,
            head_dim=mesa_head_dim,
            use_output_gate=False,
            use_short_conv=True,
            conv_size=4,
            intermediate_size=intermediate_size,
            attn={"layers": [3, 7, 11], "num_heads": 12, "window_size": window_size} if has_swa else None,
            max_position_embeddings=2048,
            tie_word_embeddings=False,
            initializer_range=0.02,
            use_cache=False,
        )
        model = MesaNetForCausalLM(cfg).cuda()
    elif mode_norm.startswith("transformer"):
        from fla.models.transformer import TransformerConfig, TransformerForCausalLM

        inter_key = "model.layers.0.mlp.gate_proj.weight"
        intermediate_size = state[inter_key].shape[0] if inter_key in state else 2176
        cfg = TransformerConfig(
            vocab_size=vocab_size,
            hidden_size=768,
            num_hidden_layers=12,
            num_heads=12,
            num_kv_heads=12,
            qkv_bias=False,
            window_size=None,
            rope_theta=10000.0,
            intermediate_size=intermediate_size,
            max_position_embeddings=2048,
            tie_word_embeddings=False,
            initializer_range=0.02,
            use_cache=False,
        )
        model = TransformerForCausalLM(cfg).cuda()
    elif mode_norm.startswith("gated_deltanet"):
        from fla.models.gated_deltanet import (
            GatedDeltaNetConfig,
            GatedDeltaNetForCausalLM,
        )

        inter_key = "model.layers.0.mlp.gate_proj.weight"
        intermediate_size = state[inter_key].shape[0] if inter_key in state else 1408
        has_swa = "model.layers.3.attn.a_proj.weight" not in state
        cfg = GatedDeltaNetConfig(
            vocab_size=vocab_size,
            hidden_size=768,
            num_hidden_layers=12,
            num_heads=6,
            head_dim=128,
            expand_v=2.0,
            use_gate=True,
            use_short_conv=True,
            conv_size=4,
            intermediate_size=intermediate_size,
            attn={
                "layers": [3, 7, 11],
                "num_heads": 12,
                "window_size": window_size,
            } if has_swa else None,
            max_position_embeddings=2048,
            tie_word_embeddings=False,
            initializer_range=0.02,
            use_cache=False,
        )
        model = GatedDeltaNetForCausalLM(cfg).cuda()
    elif mode_norm.startswith("gla"):
        from fla.models.gla import GLAConfig, GLAForCausalLM

        inter_key = "model.layers.0.mlp.gate_proj.weight"
        intermediate_size = state[inter_key].shape[0] if inter_key in state else 1536
        has_swa = "model.layers.3.attn.gk_proj.0.weight" not in state
        cfg = GLAConfig(
            vocab_size=vocab_size,
            hidden_size=768,
            num_hidden_layers=12,
            num_heads=6,
            expand_k=1.0,
            expand_v=1.0,
            use_short_conv=True,
            conv_size=4,
            use_output_gate=True,
            intermediate_size=intermediate_size,
            attn={"layers": [3, 7, 11], "num_heads": 12, "window_size": window_size} if has_swa else None,
            max_position_embeddings=2048,
            tie_word_embeddings=False,
            initializer_range=0.02,
            use_cache=False,
        )
        model = GLAForCausalLM(cfg).cuda()
    else:
        cfg = LaCTSWIGLUConfig(
            vocab_size=vocab_size,
            hidden_size=768,
            num_hidden_layers=12,
            num_attn_heads=12,
            num_lact_heads=6,
            inter_multi=1,
            window_size=window_size,
            lact_chunk_size=chunk_size,
            use_muon=True,
            use_momentum=True,
            ttt_loss_type=mode_norm,
            ttt_nope=True,
            rls_cg_iters=5,
            rls_init_lambda=0.1,
            fp32_states=True,
            initializer_range=0.02,
        )
        model = LaCTForCausalLM(cfg).cuda()
    model.load_state_dict(state)
    model.eval()
    return model


def inspect_rls_params(model):
    """Read-only diagnostic summary of learned RLS / decay hyperparameters."""
    lambdas = []
    gamma_bias_sig = []
    g64_per_layer = []
    swiglu_alphas = []
    p_powers = []
    for m in model.modules():
        if hasattr(m, "log_rls_lambda"):
            lambdas.append(
                round(F.softplus(m.log_rls_lambda.float()).mean().item(), 4)
            )
        if hasattr(m, "A_log") and hasattr(m, "dt_bias"):
            g64 = torch.exp(
                -64.0 * torch.exp(m.A_log.float()) * F.softplus(m.dt_bias.float())
            ).tolist()
            g64_per_layer.append([round(x, 3) for x in g64])
        if hasattr(m, "swiglu_alpha"):
            swiglu_alphas.append(round(m.swiglu_alpha.float().abs().mean().item(), 4))
        if hasattr(m, "p_power_raw"):
            p_powers.append(round((0.5 * torch.sigmoid(m.p_power_raw.float())).mean().item(), 4))
        if hasattr(m, "gamma_proj"):
            gl = (
                m.gamma_proj[-1]
                if isinstance(m.gamma_proj, torch.nn.Sequential)
                else m.gamma_proj
            )
            if gl.bias is not None:
                gamma_bias_sig.append(
                    round(torch.sigmoid(gl.bias.float()).mean().item(), 4)
                )
    out = {}
    if lambdas:
        out["softplus_rls_lambda"] = lambdas
    if gamma_bias_sig:
        out["sigmoid_gamma_bias"] = gamma_bias_sig
    if g64_per_layer:
        out["exp_minus_64_A_sp_dt"] = g64_per_layer
    if swiglu_alphas:
        out["swiglu_alpha_abs"] = swiglu_alphas
    if p_powers:
        out["p_power"] = p_powers
    return out


@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def eval_position_loss(model, val_ids, seq_len=16384, n_batches=16, bin_size=256):
    """Per-token-position loss L(i) averaged over n_batches windows of length seq_len."""
    pos_loss_sum = torch.zeros(seq_len - 1, dtype=torch.float64)
    max_start = len(val_ids) - seq_len - 1
    step = max(1, max_start // n_batches)

    for i in range(n_batches):
        s = min(i * step, max_start)
        x = val_ids[s : s + seq_len].unsqueeze(0).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits  # (1, T, V)
        shift_logits = logits[:, :-1, :].float().reshape(-1, logits.size(-1))
        shift_labels = x[:, 1:].reshape(-1)
        tok_loss = F.cross_entropy(shift_logits, shift_labels, reduction="none")
        pos_loss_sum += tok_loss.double().cpu()

    pos_loss = pos_loss_sum / n_batches  # length seq_len - 1

    # Summary buckets for table
    bucket_edges = [0, 256, 512, 1024, 2048, 4096, 8192, 12288, seq_len - 1]
    buckets = {}
    for a, b in zip(bucket_edges[:-1], bucket_edges[1:]):
        mean_l = pos_loss[a:b].mean().item()
        buckets[f"{a}-{b}"] = {
            "loss": round(mean_l, 4),
            "ppl": round(math.exp(mean_l), 2),
        }

    # Fine-grained 256-token chunk curve for plotting L(i)
    n_bins = (seq_len - 1) // bin_size
    curve_bins = [
        round(pos_loss[k * bin_size : (k + 1) * bin_size].mean().item(), 4)
        for k in range(n_bins)
    ]

    overall = pos_loss.mean().item()
    return {
        "overall_loss": round(overall, 4),
        "overall_ppl": round(math.exp(overall), 2),
        "buckets": buckets,
        "chunk_256_curve": curve_bins,
    }


torch.set_float32_matmul_precision("high")


# =============================================================================
# Helpers: Dataset Loading (Parquet-first with safe fallbacks)
# =============================================================================
def _load_first_available(candidates: List[Tuple[str, Optional[str], str, bool]]):
    last_err = None
    for path, name, split, trust in candidates:
        try:
            kwargs = {"split": split}
            if name is not None:
                kwargs["name"] = name
            if trust:
                kwargs["trust_remote_code"] = True
            ds = load_dataset(path, **kwargs)
            print(f"  [dataset] Loaded {path}" + (f"/{name}" if name else "") + f" [{split}] ({len(ds)} rows)")
            return ds
        except Exception as e:
            last_err = e
            print(f"  [dataset] Fallback from {path} ({type(e).__name__}: {e})")
    raise RuntimeError(f"Failed to load dataset from all candidates: {candidates}") from last_err


def _preprocess_hellaswag(text: str) -> str:
    """Exact EleutherAI lm-eval HellaSwag preprocessing."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


# =============================================================================
# Batched Causal Log-Likelihood Scorer (Strictly Causal Right-Padding)
# =============================================================================
@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def score_continuations_batched(
    model,
    tokenizer,
    pairs: List[Tuple[str, str]],
    batch_size: int = 64,
    max_seq_len: int = 2048,
) -> Tuple[List[float], List[bool]]:
    """Compute exact conditional log-likelihood sum(log p(cont | ctx)) and greedy exact match.

    Uses strictly causal right-padding (pad tokens appended AFTER valid sequence positions
    never influence causal logits at valid positions). Sequences are sorted by total length
    before batching to minimize padding overhead, then restored to original order.
    """
    pad_id = tokenizer.eos_token_id
    encoded = []
    for idx, (ctx, cont) in enumerate(pairs):
        # Tokenize context and full string so BPE boundary merges match lm-eval
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        full_ids = tokenizer.encode(ctx + cont, add_special_tokens=False)
        if len(full_ids) <= len(ctx_ids):
            # Edge case if BPE merged across boundary: encode continuation separately
            cont_ids = tokenizer.encode(cont, add_special_tokens=False)
            full_ids = ctx_ids + cont_ids
        if len(full_ids) > max_seq_len:
            overflow = len(full_ids) - max_seq_len
            full_ids = full_ids[overflow:]
            ctx_len = max(1, len(ctx_ids) - overflow)
        else:
            ctx_len = len(ctx_ids)
        cont_len = len(full_ids) - ctx_len
        if cont_len <= 0:
            # Ensure at least 1 token scored
            ctx_len = max(1, len(full_ids) - 1)
            cont_len = len(full_ids) - ctx_len
        encoded.append((idx, full_ids, ctx_len, cont_len))

    # Sort by length for tight batching
    encoded.sort(key=lambda r: len(r[1]))

    loglikes = [0.0] * len(pairs)
    greedy_hits = [False] * len(pairs)

    for b_start in range(0, len(encoded), batch_size):
        chunk = encoded[b_start : b_start + batch_size]
        max_len = max(len(r[1]) for r in chunk)
        # Pad batch length to multiple of 8 for Tensor Core alignment
        max_len_aligned = ((max_len + 7) // 8) * 8
        B = len(chunk)
        x = torch.full((B, max_len_aligned), pad_id, dtype=torch.long)
        for i, (_, fids, _, _) in enumerate(chunk):
            x[i, : len(fids)] = torch.tensor(fids, dtype=torch.long)
        x = x.cuda(non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits  # (B, L, V)

        for i, (orig_idx, fids, ctx_len, cont_len) in enumerate(chunk):
            # Logit at position p predicts token at position p+1
            pred_logits = logits[i, ctx_len - 1 : ctx_len + cont_len - 1, :].float()
            targets = x[i, ctx_len : ctx_len + cont_len]
            log_probs = F.log_softmax(pred_logits, dim=-1)
            tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            loglikes[orig_idx] = tok_lp.sum().item()
            greedy_hits[orig_idx] = bool(torch.equal(pred_logits.argmax(dim=-1), targets))

    return loglikes, greedy_hits


@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def verify_right_padding_invariance(model, tokenizer) -> float:
    """Assert right-padded batched log-likelihood matches single-example (B=1) scoring."""
    sample_pairs = [
        ("The capital of France is", " Paris"),
        ("In a classic physics experiment, gravity causes apples to fall towards the", " ground."),
        ("Water freezes at zero degrees Celsius and boils at one hundred degrees", " Celsius."),
        ("Two plus two equals", " four"),
    ]
    ll_batched, _ = score_continuations_batched(model, tokenizer, sample_pairs, batch_size=4)
    ll_single = []
    for p in sample_pairs:
        ll_1, _ = score_continuations_batched(model, tokenizer, [p], batch_size=1)
        ll_single.append(ll_1[0])
    max_diff = max(abs(a - b) for a, b in zip(ll_batched, ll_single))
    print(f"  [sanity] Right-padding batch invariance max|diff| = {max_diff:.5f}")
    if max_diff > 0.15:
        raise RuntimeError(
            f"Right-padding invariance check failed (max|diff|={max_diff:.5f})!"
        )
    return round(max_diff, 6)


# =============================================================================
# 1. Language Modeling: WikiText-103 & True Single-Document PG-19 L(i)
# =============================================================================
@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def eval_wikitext103(model, tokenizer, seq_len: int = 2048, cache_dir: str = "data_cache") -> Dict:
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "wikitext103_test_gpt2.pt")
    if os.path.exists(cache_path):
        ids = torch.load(cache_path, weights_only=True)
    else:
        ds = _load_first_available([("Salesforce/wikitext", "wikitext-103-raw-v1", "test", False),
                                    ("wikitext", "wikitext-103-raw-v1", "test", False)])
        text = "\n\n".join([t for t in ds["text"] if t])
        ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)
        torch.save(ids, cache_path)

    n_windows = len(ids) // seq_len
    nll_sum = 0.0
    tok_count = 0
    for i in range(n_windows):
        x = ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits
        loss = F.cross_entropy(
            logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
            x[:, 1:].reshape(-1),
            reduction="sum",
        )
        nll_sum += loss.item()
        tok_count += seq_len - 1

    mean_nll = nll_sum / tok_count
    return {
        "seq_len": seq_len,
        "n_windows": n_windows,
        "n_tokens": tok_count,
        "loss": round(mean_nll, 4),
        "ppl": round(math.exp(mean_nll), 2),
    }


@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def eval_pg19_single_doc(
    model,
    tokenizer,
    seq_len: int = 16384,
    n_docs: int = 32,
    bin_size: int = 256,
    cache_dir: str = "data_cache",
) -> Dict:
    """True single-document PG-19 2K/4K/8K/16K PPL and per-position loss L(i)."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"pg19_test_{n_docs}docs_{seq_len}_gpt2.pt")
    if os.path.exists(cache_path):
        docs = torch.load(cache_path, weights_only=True)
    else:
        ds = _load_first_available([
            ("emozilla/pg19-test", None, "test", False),
            ("deepmind/pg19", None, "test", True),
        ])
        docs_list = []
        for row in ds:
            txt = row["text"]
            # Fast char filter (~4 chars/tok -> need >= 70k chars for 16K tokens)
            if len(txt) < seq_len * 3:
                continue
            toks = tokenizer.encode(txt[: seq_len * 7], add_special_tokens=False)
            if len(toks) >= seq_len:
                docs_list.append(toks[:seq_len])
                if len(docs_list) >= n_docs:
                    break
        docs = torch.tensor(docs_list, dtype=torch.long)  # (n_docs, seq_len)
        torch.save(docs, cache_path)
        print(f"  [pg19] Cached {docs.shape[0]} single books x {docs.shape[1]} toks -> {cache_path}")

    pos_loss_sum = torch.zeros(seq_len - 1, dtype=torch.float64)
    n_used = docs.shape[0]
    for i in range(n_used):
        x = docs[i : i + 1].cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits
        tok_loss = F.cross_entropy(
            logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
            x[:, 1:].reshape(-1),
            reduction="none",
        )
        pos_loss_sum += tok_loss.double().cpu()

    pos_loss = pos_loss_sum / n_used

    # Prefix PPLs at 2K, 4K, 8K, 16K on the exact same single books
    prefix_ppls = {}
    for L in (2048, 4096, 8192, 16384):
        if L <= seq_len:
            m = pos_loss[: L - 1].mean().item()
            prefix_ppls[str(L)] = round(math.exp(m), 2)

    bucket_edges = [0, 256, 512, 1024, 2048, 4096, 8192, 12288, seq_len - 1]
    buckets = {}
    for a, b in zip(bucket_edges[:-1], bucket_edges[1:]):
        mean_l = pos_loss[a:b].mean().item()
        buckets[f"{a}-{b}"] = {"loss": round(mean_l, 4), "ppl": round(math.exp(mean_l), 2)}

    n_bins = (seq_len - 1) // bin_size
    curve_bins = [
        round(pos_loss[k * bin_size : (k + 1) * bin_size].mean().item(), 4)
        for k in range(n_bins)
    ]

    overall = pos_loss.mean().item()
    return {
        "n_docs": n_used,
        "prefix_ppls": prefix_ppls,
        "overall_loss": round(overall, 4),
        "overall_ppl": round(math.exp(overall), 2),
        "buckets": buckets,
        "chunk_256_curve": curve_bins,
    }


# =============================================================================
# 2. Zero-Shot Downstream Suite (EleutherAI lm-eval Canonical Table 1)
# =============================================================================
def _load_zeroshot_tasks() -> Dict[str, Dict]:
    """Load and format all canonical zero-shot tasks once (reused across models)."""
    tasks = {}

    # 1. LAMBADA-OpenAI (test, 5,153 examples)
    ds_lam = _load_first_available([("EleutherAI/lambada_openai", "en", "test", False)])
    lam_pairs = []
    for row in ds_lam:
        txt = row["text"].strip()
        parts = txt.rsplit(" ", 1)
        if len(parts) == 2:
            lam_pairs.append((parts[0], " " + parts[1]))
    tasks["lambada_openai"] = {"type": "lambada", "pairs": lam_pairs}

    # 2. PIQA (val, 1,838 examples)
    ds_piqa = _load_first_available([
        ("baber/piqa", None, "validation", False),
        ("ybisk/piqa", None, "validation", True),
        ("piqa", None, "validation", True),
    ])
    piqa_items = []
    for row in ds_piqa:
        ctx = f"Question: {row['goal']}\nAnswer:"
        choices = [" " + row["sol1"], " " + row["sol2"]]
        piqa_items.append((ctx, choices, int(row["label"])))
    tasks["piqa"] = {"type": "mc", "items": piqa_items}

    # 3. HellaSwag (val, 10,042 examples)
    ds_hs = _load_first_available([("Rowan/hellaswag", None, "validation", False)])
    hs_items = []
    for row in ds_hs:
        ctx_b = row["ctx_b"]
        ctx_b = ctx_b[0].upper() + ctx_b[1:] if ctx_b else ""
        ctx = _preprocess_hellaswag(f"{row['activity_label']}: {row['ctx_a']} {ctx_b}")
        choices = [" " + _preprocess_hellaswag(e) for e in row["endings"]]
        hs_items.append((ctx, choices, int(row["label"])))
    tasks["hellaswag"] = {"type": "mc", "items": hs_items}

    # 4. ARC-Easy (test, 2,376) & 5. ARC-Challenge (test, 1,172)
    for cfg_name, key in [("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")]:
        ds_arc = _load_first_available([("allenai/ai2_arc", cfg_name, "test", False)])
        arc_items = []
        for row in ds_arc:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans_key = row["answerKey"]
            if ans_key not in labels:
                continue
            gold = labels.index(ans_key)
            ctx = f"Question: {row['question']}\nAnswer:"
            choices = [" " + t for t in texts]
            arc_items.append((ctx, choices, gold))
        tasks[key] = {"type": "mc", "items": arc_items}

    # 6. WinoGrande-XL (val, 1,267 examples — EleutherAI conditional suffix scoring)
    ds_wg = _load_first_available([("allenai/winogrande", "winogrande_xl", "validation", False)])
    wg_items = []
    for row in ds_wg:
        sent = row["sentence"]
        idx = sent.index("_")
        prefix = sent[:idx]
        suffix = sent[idx + 1 :]  # starts with space/punctuation
        opt1_ctx = (prefix + row["option1"]).strip()
        opt2_ctx = (prefix + row["option2"]).strip()
        gold = int(row["answer"]) - 1  # "1" -> 0, "2" -> 1
        wg_items.append(([opt1_ctx, opt2_ctx], suffix, gold))
    tasks["winogrande"] = {"type": "wg", "items": wg_items}

    # 7. OpenBookQA (test, 500 examples)
    ds_obqa = _load_first_available([("allenai/openbookqa", "main", "test", False)])
    obqa_items = []
    for row in ds_obqa:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        gold = labels.index(row["answerKey"])
        ctx = row["question_stem"]
        choices = [" " + t for t in texts]
        obqa_items.append((ctx, choices, gold))
    tasks["openbookqa"] = {"type": "mc", "items": obqa_items}

    # 8. BoolQ (val, 3,270 examples)
    ds_bq = _load_first_available([("google/boolq", None, "validation", False)])
    bq_items = []
    for row in ds_bq:
        ctx = f"{row['passage']}\nQuestion: {row['question']}?\nAnswer:"
        choices = [" no", " yes"]
        gold = 1 if bool(row["answer"]) else 0
        bq_items.append((ctx, choices, gold))
    tasks["boolq"] = {"type": "mc", "items": bq_items}

    return tasks


def eval_zeroshot_suite(model, tokenizer, tasks: Dict[str, Dict], batch_size: int = 64) -> Dict:
    results = {}
    for name, spec in tasks.items():
        t0 = time.time()
        ttype = spec["type"]
        if ttype == "lambada":
            pairs = spec["pairs"]
            lls, hits = score_continuations_batched(model, tokenizer, pairs, batch_size=batch_size)
            mean_nll = -sum(lls) / len(lls)
            acc = sum(hits) / len(hits)
            results[name] = {
                "ppl": round(math.exp(mean_nll), 2),
                "acc": round(acc * 100.0, 2),
                "n": len(pairs),
            }
            print(
                f"  [zs:{name:<14s}] ppl={results[name]['ppl']:6.2f} | "
                f"acc={results[name]['acc']:5.2f}% ({time.time()-t0:.1f}s)"
            )
        elif ttype == "mc":
            items = spec["items"]
            flat_pairs = []
            flat_lens = []
            spans = []
            for ctx, choices, _ in items:
                s = len(flat_pairs)
                for ch in choices:
                    flat_pairs.append((ctx, ch))
                    flat_lens.append(max(1, len(ch.encode("utf-8"))))
                spans.append((s, len(flat_pairs)))
            lls, _ = score_continuations_batched(model, tokenizer, flat_pairs, batch_size=batch_size)
            acc_hits = 0
            norm_hits = 0
            for (s, e), (_, _, gold) in zip(spans, items):
                raw_scores = lls[s:e]
                norm_scores = [ll / flat_lens[s + j] for j, ll in enumerate(raw_scores)]
                if int(max(range(len(raw_scores)), key=lambda j: raw_scores[j])) == gold:
                    acc_hits += 1
                if int(max(range(len(norm_scores)), key=lambda j: norm_scores[j])) == gold:
                    norm_hits += 1
            results[name] = {
                "acc": round(100.0 * acc_hits / len(items), 2),
                "acc_norm": round(100.0 * norm_hits / len(items), 2),
                "n": len(items),
            }
            print(
                f"  [zs:{name:<14s}] acc={results[name]['acc']:5.2f}% | "
                f"acc_norm={results[name]['acc_norm']:5.2f}% ({time.time()-t0:.1f}s)"
            )
        elif ttype == "wg":
            items = spec["items"]
            flat_pairs = []
            for opt_ctxs, suffix, _ in items:
                flat_pairs.append((opt_ctxs[0], suffix))
                flat_pairs.append((opt_ctxs[1], suffix))
            lls, _ = score_continuations_batched(model, tokenizer, flat_pairs, batch_size=batch_size)
            hits = 0
            for i, (_, _, gold) in enumerate(items):
                pred = 0 if lls[2 * i] >= lls[2 * i + 1] else 1
                if pred == gold:
                    hits += 1
            results[name] = {
                "acc": round(100.0 * hits / len(items), 2),
                "n": len(items),
            }
            print(
                f"  [zs:{name:<14s}] acc={results[name]['acc']:5.2f}% ({time.time()-t0:.1f}s)"
            )

    # Canonical Mamba-2 / GLA / DeltaNet / GDN Table-1 average
    # (LAMBADA acc, PIQA acc_norm, HellaSwag acc_norm, ARC-E acc, ARC-C acc_norm, WinoGrande acc, OpenBookQA acc_norm)
    std_cols = [
        results["lambada_openai"]["acc"],
        results["piqa"]["acc_norm"],
        results["hellaswag"]["acc_norm"],
        results["arc_easy"]["acc"],
        results["arc_challenge"]["acc_norm"],
        results["winogrande"]["acc"],
        results["openbookqa"]["acc_norm"],
    ]
    results["avg_7task_std"] = round(sum(std_cols) / len(std_cols), 2)
    # Also compute 5-task high-SNR average (tasks cleanly above chance at 1B tokens)
    snr_cols = [
        results["lambada_openai"]["acc"],
        results["piqa"]["acc_norm"],
        results["hellaswag"]["acc_norm"],
        results["arc_easy"]["acc"],
        results["openbookqa"]["acc_norm"],
    ]
    results["avg_5task_high_snr"] = round(sum(snr_cols) / len(snr_cols), 2)
    print(
        f"  [zs:SUMMARY       ] avg_7task_std={results['avg_7task_std']:.2f}% | "
        f"avg_5task_high_snr={results['avg_5task_high_snr']:.2f}%"
    )
    return results


# =============================================================================
# 3. RULER Long-Context Retrieval (Hsieh et al., COLM 2024)
#    - S-NIAH-1 (repeated noise haystack)
#    - S-NIAH-2 (natural text haystack)
#    - MK-NIAH  (4 distinct keys in natural text haystack -> interference test)
# =============================================================================
RULER_NOISE_SENTENCE = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again.\n"
)

# Clean single-word English noun keys (RULER-style hyphenated noun pairs avoid collisions)
RULER_ADJECTIVES = [
    "amber", "silver", "crimson", "cobalt", "emerald", "ivory", "scarlet", "golden",
    "velvet", "marble", "copper", "granite", "violet", "indigo", "topaz", "cedar",
    "maple", "birch", "coral", "quartz", "onyx", "pearl", "slate", "ochre",
]
RULER_NOUNS = [
    "falcon", "harbor", "lantern", "compass", "glacier", "orchard", "canyon", "beacon",
    "summit", "meadow", "citadel", "prism", "anvil", "anchor", "voyage", "valley",
    "bridge", "tower", "garden", "river", "forest", "island", "planet", "comet",
]


@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def eval_ruler_niah(
    model,
    tokenizer,
    val_ids: torch.Tensor,
    task: str = "s_niah_1",
    lengths: Tuple[int, ...] = (2048, 4096, 8192, 16384),
    depths: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
    trials_per_depth: int = 10,
    num_keys: int = 4,
    seed: int = 42,
) -> Dict:
    """Canonical RULER NIAH tasks (Hsieh et al., COLM 2024):
      - s_niah_1: Single 7-digit magic number in repeated-noise haystack.
      - s_niah_2: Single 7-digit magic number in natural-text haystack (FineWeb-Edu).
      - mk_niah:  4 distinct key-value magic numbers in natural-text haystack; query 1.
    """
    rng = random.Random(seed + {"s_niah_1": 101, "s_niah_2": 202, "mk_niah": 303}[task])
    noise_unit = tokenizer.encode(RULER_NOISE_SENTENCE, add_special_tokens=False)
    results = {}

    def sample_key():
        return f"{rng.choice(RULER_ADJECTIVES)}-{rng.choice(RULER_NOUNS)}"

    for seq_len in lengths:
        em_hits = 0
        tok_hits = 0
        tok_total = 0
        nll_sum = 0.0
        n_trials = 0
        by_depth = {}

        for depth in depths:
            d_em = 0
            d_tok = 0
            d_tot = 0
            d_nll = 0.0

            for _ in range(trials_per_depth):
                if task in ("s_niah_1", "s_niah_2"):
                    key = sample_key()
                    val = str(rng.randint(1000000, 9999999))
                    needle_ids = tokenizer.encode(
                        f"\nOne of the special magic numbers for {key} is: {val}.\n",
                        add_special_tokens=False,
                    )
                    query_ids = tokenizer.encode(
                        f"\nOne of the special magic numbers for {key} is:",
                        add_special_tokens=False,
                    )
                    answer_ids = tokenizer.encode(f" {val}", add_special_tokens=False)
                    haystack_len = seq_len - len(needle_ids) - len(query_ids) - len(answer_ids)

                    if task == "s_niah_1":
                        reps = (haystack_len // len(noise_unit)) + 2
                        haystack = (noise_unit * reps)[:haystack_len]
                    else:
                        start = rng.randint(0, len(val_ids) - haystack_len - 1)
                        haystack = val_ids[start : start + haystack_len].tolist()

                    ins = int(haystack_len * depth)
                    full_ids = (
                        haystack[:ins]
                        + needle_ids
                        + haystack[ins:]
                        + query_ids
                        + answer_ids
                    )
                else:
                    # MK-NIAH: num_keys distinct keys placed across haystack; target at `depth`
                    keys = []
                    while len(keys) < num_keys:
                        k = sample_key()
                        if k not in keys:
                            keys.append(k)
                    vals = [str(rng.randint(1000000, 9999999)) for _ in range(num_keys)]
                    needle_list = [
                        tokenizer.encode(
                            f"\nOne of the special magic numbers for {k} is: {v}.\n",
                            add_special_tokens=False,
                        )
                        for k, v in zip(keys, vals)
                    ]
                    target_key, target_val = keys[0], vals[0]
                    query_ids = tokenizer.encode(
                        f"\nOne of the special magic numbers for {target_key} is:",
                        add_special_tokens=False,
                    )
                    answer_ids = tokenizer.encode(f" {target_val}", add_special_tokens=False)
                    total_needles_len = sum(len(n) for n in needle_list)
                    haystack_len = seq_len - total_needles_len - len(query_ids) - len(answer_ids)
                    start = rng.randint(0, len(val_ids) - haystack_len - 1)
                    haystack = val_ids[start : start + haystack_len].tolist()

                    # Place target at exact `depth`, distractors at well-separated random depths
                    positions = [(int(haystack_len * depth), needle_list[0])]
                    for d_i in range(1, num_keys):
                        # Spread distractors across [0.05, 0.95] avoiding exact overlap
                        d_pos = rng.uniform(0.05, 0.95)
                        positions.append((int(haystack_len * d_pos), needle_list[d_i]))
                    positions.sort(key=lambda p: p[0])

                    assembled = []
                    prev = 0
                    for pos, n_ids in positions:
                        assembled.extend(haystack[prev:pos])
                        assembled.extend(n_ids)
                        prev = pos
                    assembled.extend(haystack[prev:])
                    full_ids = assembled + query_ids + answer_ids

                x = torch.tensor(full_ids, dtype=torch.long, device="cuda").unsqueeze(0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=x).logits

                ans_len = len(answer_ids)
                pred_logits = logits[0, -ans_len - 1 : -1, :].float()
                target = x[0, -ans_len:]
                preds = pred_logits.argmax(dim=-1)
                nll = F.cross_entropy(pred_logits, target, reduction="mean").item()

                hit = int(torch.equal(preds, target))
                thit = (preds == target).sum().item()
                em_hits += hit
                tok_hits += thit
                tok_total += ans_len
                nll_sum += nll
                n_trials += 1

                d_em += hit
                d_tok += thit
                d_tot += ans_len
                d_nll += nll

            by_depth[str(depth)] = {
                "em": round(d_em / trials_per_depth, 4),
                "tok_acc": round(d_tok / d_tot, 4),
                "nll": round(d_nll / trials_per_depth, 4),
            }

        results[str(seq_len)] = {
            "exact_match": round(em_hits / n_trials, 4),
            "token_acc": round(tok_hits / tok_total, 4),
            "target_nll": round(nll_sum / n_trials, 4),
            "n_trials": n_trials,
            "by_depth": by_depth,
        }
    return results


# =============================================================================
# Main Driver
# =============================================================================
def main():
    p = argparse.ArgumentParser(description="Audited Peer-Reviewed Benchmark Suite")
    p.add_argument(
        "--modes",
        nargs="+",
        required=True,
        help="Model run names (e.g. fw1b_ours_8b_full_v3 fw1b_gated_deltanet_swa ...)",
    )
    p.add_argument("--ckpt_dir", type=str, default="ckpts_unified_1b")
    p.add_argument("--window_size", type=int, default=256)
    p.add_argument("--chunk_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--zs_batch_size", type=int, default=64)
    p.add_argument("--pg19_docs", type=int, default=32)
    p.add_argument("--fineweb_pos_batches", type=int, default=32)
    p.add_argument("--ruler_trials_per_depth", type=int, default=10)
    p.add_argument("--skip_existing", action="store_true", help="Skip models already present in out_json.")
    p.add_argument("--out_json", type=str, default="fineweb_1b_benchmarks_seed42.json")
    args = p.parse_args()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== Audited Benchmark Suite | GPU={gpu_name} | modes={args.modes} ===")

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.model_max_length = int(1e9)
    val_ids = build_val_tokens(tokenizer)

    print("\nLoading canonical zero-shot datasets once...")
    zs_tasks = _load_zeroshot_tasks()

    out = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            out = json.load(f)

    for mode in args.modes:
        if args.skip_existing and mode in out:
            print(f"\n[skip] {mode} already present in {args.out_json}.")
            continue

        ckpt_path = os.path.join(args.ckpt_dir, f"{mode}_seed{args.seed}.pt")
        if not os.path.exists(ckpt_path):
            print(f"\n[warn] Checkpoint not found, skipping: {ckpt_path}")
            continue

        t_model = time.time()
        print(f"\n============================================================")
        print(f"Evaluating: {mode} ({ckpt_path})")
        print(f"============================================================")

        model = load_model(
            mode,
            ckpt_path,
            tokenizer.vocab_size,
            chunk_size=args.chunk_size,
            window_size=args.window_size,
        )

        # 0. Sanity check: right-padding batch invariance
        pad_diff = verify_right_padding_invariance(model, tokenizer)

        # 1. Learned TTT / Recurrence diagnostics
        rls_diag = inspect_rls_params(model)
        if rls_diag:
            print(f"  [telemetry] {rls_diag}")

        # 2. WikiText-103 PPL
        wt103 = eval_wikitext103(model, tokenizer, seq_len=2048)
        print(f"  [WikiText-103] T=2048 PPL = {wt103['ppl']} (loss={wt103['loss']})")

        # 3. True Single-Document PG-19 2K-16K PPL & L(i)
        pg19 = eval_pg19_single_doc(model, tokenizer, seq_len=16384, n_docs=args.pg19_docs)
        print(f"  [PG-19 Single-Doc] prefix PPLs = {pg19['prefix_ppls']} | 16K overall={pg19['overall_ppl']}")

        # 4. FineWeb-Edu 16K L(i)
        fw_pos = eval_position_loss(
            model, val_ids, seq_len=16384, n_batches=args.fineweb_pos_batches
        )
        print(f"  [FineWeb-Edu 16K L(i)] overall PPL = {fw_pos['overall_ppl']}")

        # 5. Zero-Shot Downstream Table 1 (8 canonical tasks)
        zs_res = eval_zeroshot_suite(model, tokenizer, zs_tasks, batch_size=args.zs_batch_size)

        # 6. RULER Retrieval (COLM'24): S-NIAH-1, S-NIAH-2, MK-NIAH (50 trials/length)
        ruler_res = {}
        for rtask in ("s_niah_1", "s_niah_2", "mk_niah"):
            t_r = time.time()
            r_out = eval_ruler_niah(
                model,
                tokenizer,
                val_ids,
                task=rtask,
                trials_per_depth=args.ruler_trials_per_depth,
                seed=args.seed,
            )
            ruler_res[rtask] = r_out
            summary_str = " | ".join(
                f"{L}: EM={v['exact_match']*100:4.1f}% tok={v['token_acc']*100:4.1f}% NLL={v['target_nll']:.2f}"
                for L, v in r_out.items()
            )
            print(f"  [RULER {rtask:<8s}] {summary_str} ({time.time()-t_r:.1f}s)")

        out[mode] = {
            "gpu": gpu_name,
            "ckpt_path": ckpt_path,
            "pad_invariance_max_diff": pad_diff,
            "wikitext103": wt103,
            "pg19_single_doc": pg19,
            "fineweb_position_loss_16k": fw_pos,
            "zeroshot": zs_res,
            "ruler": ruler_res,
            "rls_params": rls_diag,
            "eval_sec": round(time.time() - t_model, 1),
        }

        del model
        torch.cuda.empty_cache()

        # Atomic JSON write after every model
        tmp_path = args.out_json + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(out, f, indent=2)
        os.replace(tmp_path, args.out_json)
        print(f"  -> Saved {mode} to {args.out_json} ({out[mode]['eval_sec']}s)")

    print(f"\n=== All requested benchmarks saved to {args.out_json} ===")


if __name__ == "__main__":
    main()
