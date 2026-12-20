import asyncio

from fastapi import APIRouter, BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect

from ..config import settings
from ..engine import benchmark as bench
from ..engine.loader import registry
from ..engine.profiler import gpu_snapshot, hardware
from ..schemas import AdapterRequest, BenchmarkRequest, LoadRequest

router = APIRouter(prefix="/api/lab", tags=["lab"])


@router.get("/hardware")
def hw():
    return {"spec": hardware().as_dict(), "live": gpu_snapshot(), "model": registry.info()}


@router.post("/model/load")
def load(req: LoadRequest):
    try:
        return registry.load(req.model_id, req.precision, force=True)
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")


@router.post("/model/unload")
def unload():
    registry.unload()
    return {"ready": False, "live": gpu_snapshot()}


@router.get("/model/catalog")
def catalog():
    return {"models": [settings.base_model, settings.big_model],
            "precisions": ["fp16", "int8", "int4"],
            "adapters": registry.adapters()}


@router.post("/adapter")
def adapter(req: AdapterRequest):
    try:
        return registry.attach_adapter(req.name) if req.name else registry.detach_adapter()
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")


@router.post("/benchmark")
def start_benchmark(req: BenchmarkRequest, background: BackgroundTasks):
    model_id = req.model_id or registry.model_id or settings.base_model
    matrix = req.matrix or bench.default_matrix(model_id)
    jid = bench.new_job()
    bench.JOBS[jid]["progress"] = {"done": 0, "total": len(matrix)}
    background.add_task(bench.run_job, jid, matrix, req.max_new_tokens,
                        req.prompt or bench.PROMPT)
    return {"job_id": jid, "status": "queued", "total": len(matrix)}


@router.get("/benchmark/{job_id}")
def poll_benchmark(job_id: str):
    job = bench.JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "No such benchmark job.")
    return job


@router.websocket("/telemetry")
async def telemetry(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            await ws.send_json({"live": gpu_snapshot(), "model": registry.info()})
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return
    except Exception:
        return
