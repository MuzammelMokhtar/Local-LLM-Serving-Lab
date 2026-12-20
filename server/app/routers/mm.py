from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..multimodal import models as mm

router = APIRouter(prefix="/api/mm", tags=["multimodal"])


@router.get("/status")
def status():
    return {"loaded": mm.loaded()}


@router.post("/unload")
def unload(which: str | None = None):
    return {"unloaded": mm.unload(which), "loaded": mm.loaded()}


@router.post("/caption")
async def caption(file: UploadFile = File(...), prompt: str | None = Form(None)):
    try:
        return mm.caption(await file.read(), prompt)
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")


@router.post("/classify")
async def classify(file: UploadFile = File(...), labels: str = Form("a laptop,a person,a cat,a chart")):
    parts = [l.strip() for l in labels.split(",") if l.strip()]
    if len(parts) < 2:
        raise HTTPException(422, "Give at least two comma-separated labels.")
    try:
        return mm.classify(await file.read(), parts)
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")


@router.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    from pathlib import Path
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    try:
        return mm.transcribe(await file.read(), suffix)
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")
