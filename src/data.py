"""Shared FineWeb-Edu streaming data pipeline (deterministic val cache + train stream)."""

from __future__ import annotations

import os
import time
from typing import Iterator, Tuple

import numpy as np
import torch
from datasets import load_dataset


def build_val_tokens(
    tokenizer,
    val_tokens_target: int = 2_000_000,
    cache_path: str | None = None,
) -> Tuple[torch.Tensor, int]:
    """Build or load cached FineWeb-Edu validation tokens and return (val_ids, skip_docs)."""
    if cache_path and os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        val_ids = blob["val_ids"]
        docs_used = int(blob["docs_used"])
        print(f"[data] Loaded cached {len(val_ids):,} val tokens ({docs_used} docs) from {cache_path}.")
        return val_ids, docs_used

    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    eos = tokenizer.eos_token_id
    buf = []
    docs_used = 0
    for row in ds:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        buf.extend(ids)
        buf.append(eos)
        docs_used += 1
        if len(buf) >= val_tokens_target:
            break
    val_ids = torch.tensor(buf[:val_tokens_target], dtype=torch.long)
    print(f"[data] Cached {len(val_ids):,} val tokens from {docs_used} docs.")
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save({"val_ids": val_ids, "docs_used": docs_used}, cache_path)
    return val_ids, docs_used


def train_batch_stream(
    tokenizer,
    skip_docs: int,
    batch_size: int,
    seq_len: int,
    dataset_config: str = "sample-10BT",
    state: dict | None = None,
) -> Iterator[torch.Tensor]:
    """Stream fixed-length packed token batches from FineWeb-Edu after skipping val docs."""
    docs_offset = int(state.get("docs_seen", 0)) if state is not None else 0
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name=dataset_config,
        split="train",
        streaming=True,
    ).skip(skip_docs + docs_offset)
    eos = tokenizer.eos_token_id
    tokens_per_batch = batch_size * seq_len
    buf = []
    docs_seen = docs_offset
    for row in ds:
        buf.extend(tokenizer.encode(row["text"], add_special_tokens=False))
        buf.append(eos)
        docs_seen += 1
        while len(buf) >= tokens_per_batch:
            chunk = buf[:tokens_per_batch]
            buf = buf[tokens_per_batch:]
            if state is not None:
                state["docs_seen"] = docs_seen
            yield torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len)


def build_or_load_train_tokens_mmap(
    tokenizer,
    skip_docs: int,
    target_tokens: int,
    cache_path: str,
    dataset_config: str = "sample-10BT",
    doc_batch_size: int = 512,
) -> np.memmap:
    """
    Build once or open a local uint16 disk memmap of FineWeb-Edu training tokens (~2.0 GB per 1B tokens).
    Eliminates live HuggingFace HTTP disconnects, removes CPU tokenization stalls during GPU training,
    guarantees byte-identical batches across all models, and enables O(1) exact-token resume.
    """
    assert tokenizer.vocab_size < 65535, f"uint16 requires vocab < 65535, got {tokenizer.vocab_size}"
    if os.path.exists(cache_path):
        n_existing = os.path.getsize(cache_path) // 2
        if n_existing >= target_tokens:
            print(
                f"[data] Opened cached train memmap {cache_path} "
                f"({n_existing:,} tokens >= {target_tokens:,} needed).",
                flush=True,
            )
            return np.memmap(cache_path, dtype=np.uint16, mode="r", shape=(n_existing,))

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    tmp_path = f"{cache_path}.tmp.{os.getpid()}"
    print(
        f"[data] Pre-tokenizing {target_tokens:,} train tokens to {cache_path} "
        f"({target_tokens * 2 / (1024**3):.2f} GB uint16)...",
        flush=True,
    )
    t0 = time.time()
    mm = np.memmap(tmp_path, dtype=np.uint16, mode="w+", shape=(target_tokens,))
    eos = tokenizer.eos_token_id

    written = 0
    docs_consumed = 0
    while written < target_tokens:
        try:
            ds = load_dataset(
                "HuggingFaceFW/fineweb-edu",
                name=dataset_config,
                split="train",
                streaming=True,
            ).skip(skip_docs + docs_consumed)
            text_buf = []
            for row in ds:
                text_buf.append(row["text"])
                docs_consumed += 1
                if len(text_buf) >= doc_batch_size:
                    enc = tokenizer(text_buf, add_special_tokens=False)["input_ids"]
                    text_buf.clear()
                    flat = []
                    for ids in enc:
                        flat.extend(ids)
                        flat.append(eos)
                    arr = np.asarray(flat, dtype=np.uint16)
                    take = min(len(arr), target_tokens - written)
                    mm[written : written + take] = arr[:take]
                    written += take
                    if written >= target_tokens:
                        break
            if text_buf and written < target_tokens:
                enc = tokenizer(text_buf, add_special_tokens=False)["input_ids"]
                flat = []
                for ids in enc:
                    flat.extend(ids)
                    flat.append(eos)
                arr = np.asarray(flat, dtype=np.uint16)
                take = min(len(arr), target_tokens - written)
                mm[written : written + take] = arr[:take]
                written += take
        except Exception as exc:
            print(
                f"[data] Transient stream error at {written:,}/{target_tokens:,} tokens ({exc}); "
                f"retrying in 5s from doc {skip_docs + docs_consumed}...",
                flush=True,
            )
            time.sleep(5.0)

    mm.flush()
    del mm
    os.replace(tmp_path, cache_path)
    dt = (time.time() - t0) / 60.0
    print(f"[data] Cached {target_tokens:,} train tokens to {cache_path} in {dt:.2f}m.", flush=True)
    return np.memmap(cache_path, dtype=np.uint16, mode="r", shape=(target_tokens,))


def mmap_batch_stream(
    mm: np.memmap,
    batch_size: int,
    seq_len: int,
    start_token_offset: int = 0,
) -> Iterator[torch.Tensor]:
    """Yield deterministic fixed-length token batches from a uint16 memmap."""
    tokens_per_batch = batch_size * seq_len
    pos = start_token_offset
    limit = len(mm)
    while pos + tokens_per_batch <= limit:
        arr = np.asarray(mm[pos : pos + tokens_per_batch], dtype=np.int64)
        pos += tokens_per_batch
        yield torch.from_numpy(arr).view(batch_size, seq_len)
