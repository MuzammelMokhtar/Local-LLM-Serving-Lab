"""Pure PyTorch equivalents of every custom kernel.

These are the contract. The CUDA and Triton paths are only allowed to be used
because `verify()` shows they agree with these to within float tolerance.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(dtype) * weight


def dequant_int8_kv(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (q.to(torch.float16) * scale.to(torch.float16))


def router_topk(logits: torch.Tensor, k: int):
    flat = logits.reshape(-1, logits.shape[-1]).float()
    probs = F.softmax(flat, dim=-1)
    val, idx = probs.topk(k, dim=-1)
    counts = torch.zeros(flat.shape[-1], dtype=torch.int32, device=logits.device)
    counts.index_add_(0, idx.reshape(-1).to(torch.int64),
                      torch.ones(idx.numel(), dtype=torch.int32, device=logits.device))
    return idx.to(torch.int32), val, counts
