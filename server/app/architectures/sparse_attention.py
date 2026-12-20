"""Sparse attention: masks, a real banded kernel, and the cost curve.

Dense causal attention is O(T^2) in both time and memory. The usual "sparse"
demo builds a boolean mask and hands it to the dense kernel, which saves
nothing: the T x T mask is itself the memory you were trying to avoid.

`banded_attention` below never materialises a T x T anything. It walks query
blocks and, for each one, attends only to the key blocks inside the window
plus the global prefix. Work is O(T * (window + global)), and peak memory is
whatever one block costs. That is the difference between a mask and a kernel.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Patterns (for visualisation and for the masked reference path)
# --------------------------------------------------------------------------
def pattern(kind: str, T: int, window: int = 128, n_global: int = 8,
            stride: int = 64, device="cpu") -> torch.Tensor:
    """Boolean [T, T]: True where a query may attend to a key."""
    i = torch.arange(T, device=device).unsqueeze(1)
    j = torch.arange(T, device=device).unsqueeze(0)
    causal = j <= i
    if kind == "dense":
        return causal
    if kind == "sliding":
        return causal & (i - j < window)
    if kind == "sliding_global":                     # Longformer
        return (causal & (i - j < window)) | (j < n_global)
    if kind == "dilated":                            # LongNet style
        return causal & (((i - j) % stride == 0) | (i - j < window // 4))
    if kind == "bigbird":                            # window + global + random
        g = torch.Generator(device="cpu").manual_seed(0)
        rand = (torch.rand(T, T, generator=g).to(device) < 0.02)
        return (causal & ((i - j < window) | rand)) | (j < n_global)
    raise ValueError(f"unknown pattern {kind!r}")


def density(kind: str, T: int, **kw) -> float:
    m = pattern(kind, T, **kw)
    return float(m.sum()) / (T * T)


# --------------------------------------------------------------------------
# The actual sparse computation
# --------------------------------------------------------------------------
@torch.no_grad()
def banded_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     window: int = 128, n_global: int = 8,
                     block: int = 64) -> torch.Tensor:
    """Causal sliding-window attention with a global prefix, block by block.

    q, k, v: [B, H, T, D]. Never allocates anything of size T x T.
    """
    B, H, T, D = q.shape
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(D)

    for start in range(0, T, block):
        stop = min(start + block, T)
        qb = q[:, :, start:stop]                                  # [B,H,b,D]

        # Block-granular window anchored on the FIRST query in the block, so
        # every query keeps at least `window` keys and no row can end up fully
        # masked (which would make softmax produce NaN).
        lo = max(0, start - window + 1)
        key_slices = [k[:, :, lo:stop]]
        val_slices = [v[:, :, lo:stop]]
        offsets = [lo]
        if n_global and lo > 0:                                   # global prefix
            g = min(n_global, lo)
            key_slices.insert(0, k[:, :, :g])
            val_slices.insert(0, v[:, :, :g])
            offsets.insert(0, 0)

        kb = torch.cat(key_slices, dim=2)
        vb = torch.cat(val_slices, dim=2)
        scores = (qb @ kb.transpose(-1, -2)) * scale              # [B,H,b,kb]

        # Positions of the gathered keys, so causality is still exact.
        pos = torch.cat([torch.arange(o, o + s.shape[2], device=q.device)
                         for o, s in zip(offsets, key_slices)])
        qpos = torch.arange(start, stop, device=q.device).unsqueeze(1)
        scores = scores.masked_fill(pos.unsqueeze(0) > qpos, float("-inf"))

        out[:, :, start:stop] = F.softmax(scores, dim=-1).to(vb.dtype) @ vb
    return out


@torch.no_grad()
def dense_attention(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------
def _time(fn, warmup: int = 1, iters: int = 3) -> tuple[float, int]:
    cuda = torch.cuda.is_available()
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if cuda:
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / iters
    peak = torch.cuda.max_memory_allocated() // 2**20 if cuda else 0
    return elapsed, peak


def sweep(seq_lens: list[int] | None = None, heads: int = 8, head_dim: int = 64,
          window: int = 128, n_global: int = 8, block: int = 64) -> list[dict]:
    """Dense vs banded at growing context. The dense row is skipped once it
    would not fit, which is itself the result worth showing."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    seq_lens = seq_lens or [512, 1024, 2048, 4096, 8192]
    rows = []

    for T in seq_lens:
        shape = (1, heads, T, head_dim)
        try:
            q, k, v = (torch.randn(shape, device=device, dtype=dtype) for _ in range(3))
        except torch.cuda.OutOfMemoryError:
            rows.append({"seq_len": T, "error": "out of memory allocating q, k, v"})
            break

        row: dict = {"seq_len": T,
                     "dense_bytes_theory": heads * T * T * 2,
                     "banded_bytes_theory": heads * T * min(window + block + n_global, T) * 2,
                     "density": round(min((window + block + n_global) / T, 1.0), 4)}
        try:
            row["dense_ms"], row["dense_peak_mb"] = [
                round(x * 1000, 3) if i == 0 else x
                for i, x in enumerate(_time(lambda: dense_attention(q, k, v)))]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            row["dense_ms"], row["dense_peak_mb"] = None, None
            row["dense_note"] = "out of memory"

        row["banded_ms"], row["banded_peak_mb"] = [
            round(x * 1000, 3) if i == 0 else x
            for i, x in enumerate(_time(
                lambda: banded_attention(q, k, v, window, n_global, block)))]

        if row.get("dense_ms"):
            row["speedup"] = round(row["dense_ms"] / row["banded_ms"], 2)
        del q, k, v
        if device == "cuda":
            torch.cuda.empty_cache()
        rows.append(row)
    return rows


@torch.no_grad()
def fidelity(T: int = 512, heads: int = 4, head_dim: int = 64,
             window: int = 128, n_global: int = 8) -> dict:
    """How far the banded output drifts from dense. Efficiency claims are
    worthless without this number next to them."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    q, k, v = (torch.randn(1, heads, T, head_dim, device=device) for _ in range(3))
    a, b = dense_attention(q, k, v), banded_attention(q, k, v, window, n_global)
    diff = (a - b).abs()
    cos = F.cosine_similarity(a.flatten(0, 2), b.flatten(0, 2), dim=-1).mean()
    return {"seq_len": T, "window": window, "global": n_global,
            "max_abs_error": round(float(diff.max()), 5),
            "mean_abs_error": round(float(diff.mean()), 6),
            "cosine_similarity": round(float(cos), 5)}


def preview(kind: str, T: int = 256, size: int = 64, **kw) -> list[list[int]]:
    """Downsample the pattern to a small grid the browser can draw."""
    m = pattern(kind, T, **kw).float()
    pooled = F.adaptive_avg_pool2d(m.unsqueeze(0).unsqueeze(0), size)[0, 0]
    return (pooled * 100).round().int().tolist()
