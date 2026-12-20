"""Triton path for the same operations.

Triton ships officially for Linux. On Windows it is available through the
community `triton-windows` build, so this module is imported defensively and
the dispatcher simply reports `available: false` when it is absent. The kernel
below is the reason it is worth having: one program per row, the whole row held
in registers, one load and one store.
"""
from __future__ import annotations

AVAILABLE = False
REASON = "triton not installed"

try:
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _rmsnorm_kernel(X, W, Y, stride, n_cols, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        scale = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / n_cols + eps)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + row * stride + cols, (x * scale * w).to(tl.float32), mask=mask)

    def fused_rmsnorm(x, weight, eps: float = 1e-6):
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).contiguous()
        out = torch.empty_like(flat, dtype=torch.float32)
        block = triton.next_power_of_2(flat.shape[-1])
        _rmsnorm_kernel[(flat.shape[0],)](
            flat, weight.contiguous(), out, flat.stride(0), flat.shape[-1], eps,
            BLOCK=block, num_warps=8 if block >= 2048 else 4)
        return out.to(x.dtype).reshape(shape)

    AVAILABLE = True
    REASON = f"triton {triton.__version__}"
except Exception as exc:  # pragma: no cover - depends on the host
    REASON = f"{type(exc).__name__}: {exc}"

    def fused_rmsnorm(*_a, **_k):
        raise RuntimeError(REASON)
