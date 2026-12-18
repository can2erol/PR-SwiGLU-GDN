"""Canonical 2-group AdamW (proper _no_weight_decay handling) and cosine LR schedule."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


def build_adamw(
    model: nn.Module,
    lr: float = 6e-4,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> Tuple[torch.optim.AdamW, int, int]:
    """
    Standard 2-group AdamW matching fla/flame/Llama conventions:
      - No weight decay on 1D params (biases, RMSNorm weights, A_log, dt_bias, lambda_params, etc.)
      - No weight decay on any param explicitly tagged `_no_weight_decay = True`
        (including per-head scale matrices s0, s2, w1_in_scale, w1_out_scale).
      - Standard weight_decay on 2D+ weight matrices.
    """
    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            getattr(p, "_no_weight_decay", False)
            or p.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "A_log" in name
            or "dt_bias" in name
            or "lambda" in name.lower()
            or "qk_scale" in name
            or "qk_offset" in name
        )
        if is_no_decay:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps)
    n_decay = sum(p.numel() for p in decay_params)
    n_nodecay = sum(p.numel() for p in no_decay_params)
    return opt, n_decay, n_nodecay


def build_cosine_schedule(
    opt: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * lr."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.01, (step + 1) / max(1, warmup_steps))
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
