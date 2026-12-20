"""Kernel dispatcher: CUDA extension, then Triton, then PyTorch.

The compile is attempted once, lazily, and never fatally. On a machine without
the CUDA Toolkit and MSVC the project still runs end to end on the reference
path, and `status()` says exactly which backend answered and why.

Building the extension on Windows needs:
  * the CUDA Toolkit (nvcc on PATH), version matching the torch build
  * Visual Studio Build Tools with the C++ workload (cl.exe on PATH)
Run from a "x64 Native Tools Command Prompt" and both appear automatically.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import torch

from . import reference, triton_kernels

HERE = Path(__file__).resolve().parent
_EXT = None
_STATUS: dict = {"cuda_extension": None, "reason": "not attempted yet"}


def _try_build(verbose: bool = False):
    global _EXT, _STATUS
    if _EXT is not None or _STATUS.get("attempted"):
        return _EXT
    _STATUS["attempted"] = True

    if not torch.cuda.is_available():
        _STATUS.update(cuda_extension=False, reason="no CUDA device")
        return None
    if shutil.which("nvcc") is None:
        _STATUS.update(cuda_extension=False,
                       reason="nvcc not on PATH; install the CUDA Toolkit to enable it")
        return None
    if os.name == "nt" and shutil.which("cl") is None:
        _STATUS.update(cuda_extension=False,
                       reason="cl.exe not on PATH; open an x64 Native Tools Command Prompt")
        return None

    try:
        from torch.utils.cpp_extension import load
        t0 = time.perf_counter()
        _EXT = load(
            name="saturate_kernels",
            sources=[str(HERE / "csrc" / "saturate_kernels.cu")],
            extra_cuda_cflags=["-O3", "--use_fast_math"]
            + (["-allow-unsupported-compiler"] if os.name == "nt" else []),
            extra_cflags=["-O3"] if os.name != "nt" else ["/O2"],
            verbose=verbose,
        )
        _STATUS.update(cuda_extension=True,
                       reason=f"built in {time.perf_counter() - t0:.1f}s",
                       arch=torch.cuda.get_device_capability(0))
    except Exception as exc:
        _EXT = None
        _STATUS.update(cuda_extension=False, reason=f"{type(exc).__name__}: {exc}")
    return _EXT


def build(verbose: bool = False) -> dict:
    """Explicit, slow (1-3 min on first run), cached afterwards. Run as a job."""
    _try_build(verbose)
    return status()


def status() -> dict:
    """Reports state. Never compiles: a status call must return instantly."""
    attempted = bool(_STATUS.get("attempted"))
    toolchain = {"nvcc": shutil.which("nvcc") is not None,
                 "cl": (shutil.which("cl") is not None) if os.name == "nt" else None}
    reason = _STATUS.get("reason")
    if not attempted:
        ready = torch.cuda.is_available() and toolchain["nvcc"] and toolchain["cl"] is not False
        reason = ("toolchain found, not built yet: press Build" if ready else
                  "needs the CUDA Toolkit (nvcc)" + (" and cl.exe (VS Build Tools)" if os.name == "nt" else "")
                  + "; the PyTorch reference is used meanwhile")
    return {
        "cuda_extension": bool(_STATUS.get("cuda_extension")),
        "cuda_attempted": attempted,
        "toolchain": toolchain,
        "cuda_reason": reason,
        "triton": triton_kernels.AVAILABLE,
        "triton_reason": triton_kernels.REASON,
        "active_backend": ("cuda" if _STATUS.get("cuda_extension")
                           else "triton" if (triton_kernels.AVAILABLE and torch.cuda.is_available())
                           else "torch"),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


# -- dispatched operations -------------------------------------------------
def fused_rmsnorm(x, weight, eps: float = 1e-6, backend: str = "auto"):
    if backend in ("auto", "cuda"):
        ext = _try_build() if backend == "cuda" else _EXT
        if ext is not None and x.is_cuda:
            return ext.fused_rmsnorm(x.contiguous(), weight.contiguous(), eps)
        if backend == "cuda":
            raise RuntimeError(_STATUS.get("reason", "cuda extension unavailable"))
    if backend in ("auto", "triton") and triton_kernels.AVAILABLE and x.is_cuda:
        return triton_kernels.fused_rmsnorm(x, weight, eps)
    return reference.fused_rmsnorm(x, weight, eps)


def dequant_int8_kv(q, scale, backend: str = "auto"):
    if backend in ("auto", "cuda"):
        ext = _try_build() if backend == "cuda" else _EXT
        if ext is not None and q.is_cuda:
            return ext.dequant_int8_kv(q.contiguous(), scale.contiguous())
        if backend == "cuda":
            raise RuntimeError(_STATUS.get("reason", "cuda extension unavailable"))
    return reference.dequant_int8_kv(q, scale)


def router_topk(logits, k: int, backend: str = "auto"):
    if backend in ("auto", "cuda"):
        ext = _try_build() if backend == "cuda" else _EXT
        if ext is not None and logits.is_cuda and logits.shape[-1] <= 32:
            return ext.router_topk(logits.contiguous(), k)
        if backend == "cuda":
            raise RuntimeError(_STATUS.get("reason", "cuda extension unavailable"))
    return reference.router_topk(logits, k)


# -- correctness and speed -------------------------------------------------
def verify(tol: float = 2e-2) -> dict:
    """Every fast path is checked against the reference before it is trusted."""
    _try_build()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []

    x = torch.randn(512, 1024, device=device, dtype=torch.float16)
    w = torch.randn(1024, device=device, dtype=torch.float16)
    got, want = fused_rmsnorm(x, w), reference.fused_rmsnorm(x, w)
    results.append({"op": "fused_rmsnorm",
                    "max_abs_error": round(float((got.float() - want.float()).abs().max()), 6)})

    q = torch.randint(-127, 127, (256, 64), dtype=torch.int8, device=device)
    s = (torch.rand(256, 1, device=device) * 0.01 + 1e-3).to(torch.float16)
    got, want = dequant_int8_kv(q, s), reference.dequant_int8_kv(q, s)
    results.append({"op": "dequant_int8_kv",
                    "max_abs_error": round(float((got.float() - want.float()).abs().max()), 6)})

    logits = torch.randn(1024, 8, device=device)
    gi, gv, gc = router_topk(logits, 2)
    ri, rv, rc = reference.router_topk(logits, 2)
    results.append({"op": "router_topk",
                    "index_match": bool(torch.equal(gi.cpu().int(), ri.cpu().int())),
                    "max_abs_error": round(float((gv - rv).abs().max()), 6),
                    "histogram_match": bool(torch.equal(gc.cpu().int(), rc.cpu().int()))})

    for r in results:
        r["passes"] = (r.get("max_abs_error", 0) <= tol
                       and r.get("index_match", True) and r.get("histogram_match", True))
    return {"backend": status()["active_backend"], "tolerance": tol,
            "all_pass": all(r["passes"] for r in results), "checks": results}


def _bench(fn, iters: int = 50) -> float:
    for _ in range(5):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def benchmark(rows: int = 4096, hidden: int = 2048) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    x = torch.randn(rows, hidden, device=device, dtype=dtype)
    w = torch.randn(hidden, device=device, dtype=dtype)

    out = [{"backend": "torch (reference)",
            "ms": round(_bench(lambda: reference.fused_rmsnorm(x, w)), 4)}]
    if _try_build() is not None:
        out.append({"backend": "cuda (custom)",
                    "ms": round(_bench(lambda: fused_rmsnorm(x, w, backend="cuda")), 4)})
    if triton_kernels.AVAILABLE and device == "cuda":
        out.append({"backend": "triton",
                    "ms": round(_bench(lambda: triton_kernels.fused_rmsnorm(x, w)), 4)})

    base = out[0]["ms"]
    bytes_touched = x.numel() * x.element_size() * 2      # one read, one write
    for row in out:
        row["speedup"] = round(base / row["ms"], 2)
        row["effective_gbps"] = round(bytes_touched / (row["ms"] / 1000) / 1e9, 1)
    return {"op": "fused_rmsnorm", "shape": [rows, hidden], "results": out,
            "status": status()}
