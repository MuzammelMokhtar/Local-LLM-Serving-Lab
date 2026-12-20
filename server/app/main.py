"""Saturate API — FastAPI application factory."""
from __future__ import annotations

import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from .config import settings
from .engine.loader import registry
from .engine.profiler import gpu_snapshot, hardware
from .routers import agent, arch, chat, lab, mm, rag

REQUESTS: dict[str, int] = defaultdict(int)
LATENCY: dict[str, float] = defaultdict(float)
STARTED = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.eager_load:
        # Load in the background so the API answers immediately. The first run
        # downloads ~1 GB; blocking startup on that looks exactly like a crash.
        def _warm():
            try:
                print(f"[saturate] loading {settings.base_model} ({settings.precision}) ...")
                registry.load()
                print("[saturate] model ready")
            except Exception as exc:  # /api/lab/model/load can retry
                print(f"[saturate] model load failed: {type(exc).__name__}: {exc}")
        threading.Thread(target=_warm, daemon=True, name="model-warmup").start()
    yield
    registry.unload()


app = FastAPI(
    title="Saturate",
    version="1.0.0",
    summary="Hardware-aware LLM serving, retrieval and agents on one consumer GPU.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


@app.middleware("http")
async def instrument(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    key = getattr(route, "path", request.url.path)
    REQUESTS[key] += 1
    LATENCY[key] += time.perf_counter() - started
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
    return response


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    return JSONResponse(status_code=500,
                        content={"error": type(exc).__name__, "detail": str(exc)})


for r in (chat.router, rag.router, agent.router, lab.router, mm.router, arch.router):
    app.include_router(r)


@app.get("/healthz", tags=["ops"])
def healthz():
    return {"status": "ok", "uptime_s": round(time.time() - STARTED, 1),
            "model_ready": registry.ready(), "model_loading": registry.loading,
            "model_error": registry.error, "device": hardware().device}


@app.get("/metrics", response_class=PlainTextResponse, tags=["ops"])
def metrics():
    live = gpu_snapshot()
    lines = ["# HELP saturate_requests_total Requests per route",
             "# TYPE saturate_requests_total counter"]
    for path, count in REQUESTS.items():
        lines.append(f'saturate_requests_total{{route="{path}"}} {count}')
    lines += ["# HELP saturate_route_seconds_total Cumulative latency per route",
              "# TYPE saturate_route_seconds_total counter"]
    for path, seconds in LATENCY.items():
        lines.append(f'saturate_route_seconds_total{{route="{path}"}} {seconds:.4f}')
    lines += ["# HELP saturate_vram_used_bytes VRAM in use",
              "# TYPE saturate_vram_used_bytes gauge",
              f"saturate_vram_used_bytes {live.get('vram_used_mb', 0) * 2**20}"]
    return "\n".join(lines) + "\n"


@app.get("/", tags=["ops"])
def root():
    return {"name": "Saturate", "docs": "/docs", "health": "/healthz",
            "hardware": hardware().as_dict()}
