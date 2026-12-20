"""Endpoints for architectures, kernels and evaluations.

Anything that can run for minutes is a background job with a poll endpoint,
because holding an HTTP request open through a model reload is how a serving
layer earns a reputation for being flaky.
"""
from __future__ import annotations

import threading
import uuid
from pathlib import Path

import torch
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from ..architectures import dynamic, sparse_attention as sparse
from ..architectures.moe import MoELanguageModel, param_report
from ..config import ROOT
from ..evals import harness
from ..kernels import benchmark as kernel_benchmark, build as kernel_build, router_topk, status as kernel_status, verify

router = APIRouter(prefix="/api/arch", tags=["architectures"])
JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()
_MOE: dict = {}


def _job(fn, *args, **kwargs) -> tuple[str, object]:
    jid = uuid.uuid4().hex[:8]
    JOBS[jid] = {"id": jid, "status": "running", "result": None}

    def run():
        try:
            JOBS[jid].update(status="done", result=fn(*args, **kwargs))
        except Exception as exc:
            JOBS[jid].update(status="error", result={"error": f"{type(exc).__name__}: {exc}"})
    return jid, run


@router.get("/job/{job_id}")
def poll(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "No such job.")
    return job


# ---------------------------------------------------------------- sparse
class SparseRequest(BaseModel):
    seq_lens: list[int] = Field(default_factory=lambda: [512, 1024, 2048, 4096])
    window: int = 128
    n_global: int = 8
    heads: int = 8


@router.post("/sparse/sweep")
def sparse_sweep(req: SparseRequest, background: BackgroundTasks):
    jid, run = _job(sparse.sweep, req.seq_lens, req.heads, 64, req.window, req.n_global)
    background.add_task(run)
    return {"job_id": jid}


@router.get("/sparse/pattern")
def sparse_pattern(kind: str = "sliding_global", seq_len: int = 256,
                   window: int = 48, n_global: int = 6, size: int = 48):
    try:
        grid = sparse.preview(kind, seq_len, size, window=window, n_global=n_global)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return {"kind": kind, "seq_len": seq_len, "grid": grid,
            "density": round(sparse.density(kind, seq_len, window=window,
                                            n_global=n_global), 4)}


@router.get("/sparse/fidelity")
def sparse_fidelity(seq_len: int = 512, window: int = 128, n_global: int = 8):
    return sparse.fidelity(seq_len, 4, 64, window, n_global)


# ------------------------------------------------------------------- moe
class MoERequest(BaseModel):
    n_experts: int = Field(8, ge=2, le=32)
    top_k: int = Field(2, ge=1, le=4)
    d_model: int = Field(256, ge=64, le=512)
    n_layers: int = Field(4, ge=2, le=8)
    seq_len: int = Field(128, ge=32, le=256)
    batch: int = Field(8, ge=1, le=32)
    resident: int = Field(0, ge=0, le=32, description="experts kept on the GPU; 0 keeps all")


def _build_moe(req: MoERequest) -> MoELanguageModel:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MoELanguageModel(d_model=req.d_model, n_layers=req.n_layers,
                             n_experts=req.n_experts, top_k=req.top_k,
                             max_len=req.seq_len).to(device)
    ckpt = ROOT / "data" / "moe" / "moe.pt"
    loaded = False
    if ckpt.exists():
        try:
            saved = torch.load(ckpt, map_location=device, weights_only=True)
            cfg = saved.get("config", {})
            same = (cfg.get("n_experts") == req.n_experts and cfg.get("d_model") == req.d_model
                    and cfg.get("n_layers") == req.n_layers and cfg.get("max_len") == req.seq_len
                    and cfg.get("top_k") == req.top_k)
            if same:
                model.load_state_dict(saved["state_dict"])
                loaded = True
        except Exception:      # a stale or mismatched checkpoint must never break the page
            loaded = False
    if req.resident:
        model.enable_offload(req.resident, torch.device(device))
    _MOE["model"], _MOE["trained"] = model, loaded
    return model


@router.post("/moe/route")
def moe_route(req: MoERequest):
    """One forward pass, then the routing histogram, imbalance and PCIe traffic."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _build_moe(req)
    model.eval()
    tokens = torch.randint(32, 127, (req.batch, req.seq_len), device=device)
    with torch.no_grad():
        model(tokens)
    return {
        "params": param_report(model),
        "routing": model.routing_report(),
        "trained_checkpoint": _MOE.get("trained", False),
        "offload_resident": req.resident,
        "device": device,
    }


@router.post("/moe/sample")
def moe_sample(prompt: str = "The KV cache ", tokens: int = 160,
               threshold: float = 0.85):
    model = _MOE.get("model")
    if model is None:
        raise HTTPException(409, "Run a routing pass first so a model exists.")
    device = next(model.parameters()).device
    dense = model.generate(prompt.encode(), n=tokens, device=str(device))
    adaptive = dynamic.early_exit_sample(model, prompt.encode(), n=tokens,
                                         threshold=threshold, device=str(device))
    return {"full_depth": dense, "early_exit": adaptive,
            "trained_checkpoint": _MOE.get("trained", False)}


# --------------------------------------------------------------- dynamic
class ConfidenceRequest(BaseModel):
    prompt: str = "Explain in one sentence why decoding is memory bound."


@router.post("/dynamic/confidence")
def dynamic_confidence(req: ConfidenceRequest, background: BackgroundTasks):
    jid, run = _job(dynamic.layer_confidence, req.prompt)
    background.add_task(run)
    return {"job_id": jid}


class AdaptiveRequest(BaseModel):
    prompt: str = "Name three things that limit inference on a 4 GB GPU."
    max_new_tokens: int = Field(192, ge=16, le=1024)
    entropy_floor: float = Field(0.35, ge=0.01, le=3.0)


@router.post("/dynamic/adaptive")
def dynamic_adaptive(req: AdaptiveRequest, background: BackgroundTasks):
    jid, run = _job(dynamic.adaptive_generate, req.prompt,
                    req.max_new_tokens, req.entropy_floor)
    background.add_task(run)
    return {"job_id": jid}


# --------------------------------------------------------------- kernels
@router.get("/kernels/status")
def kernels_status():
    return kernel_status()


@router.post("/kernels/build")
def kernels_build(background: BackgroundTasks):
    jid, run = _job(kernel_build)
    background.add_task(run)
    return {"job_id": jid}


@router.post("/kernels/verify")
def kernels_verify(background: BackgroundTasks):
    jid, run = _job(verify)
    background.add_task(run)
    return {"job_id": jid}


@router.post("/kernels/benchmark")
def kernels_benchmark(background: BackgroundTasks, rows: int = 4096,
                      hidden: int = 2048):
    jid, run = _job(kernel_benchmark, rows, hidden)
    background.add_task(run)
    return {"job_id": jid}


@router.post("/kernels/router")
def kernels_router(tokens: int = 4096, experts: int = 8, top_k: int = 2):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logits = torch.randn(tokens, experts, device=device)
    idx, val, counts = router_topk(logits, top_k)
    return {"backend": kernel_status()["active_backend"],
            "counts": counts.tolist(),
            "example_routes": idx[:8].tolist(),
            "example_weights": [[round(x, 4) for x in r] for r in val[:8].tolist()]}


# ----------------------------------------------------------------- evals
class EvalRequest(BaseModel):
    precisions: list[str] = Field(default_factory=lambda: ["fp16", "int4"])
    model_id: str | None = None


@router.get("/evals/tasks")
def eval_tasks():
    return {"tasks": [{k: v for k, v in t.items() if k != "keywords"}
                      for t in harness.load_tasks()]}


@router.post("/evals/run")
def eval_run(req: EvalRequest, background: BackgroundTasks):
    jid, run = _job(harness.compare, req.precisions, req.model_id)
    background.add_task(run)
    return {"job_id": jid}
