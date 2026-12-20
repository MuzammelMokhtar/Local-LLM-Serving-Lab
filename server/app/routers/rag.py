from fastapi import APIRouter, File, HTTPException, UploadFile

from ..config import settings
from ..rag.pipeline import store
from ..schemas import IngestTextRequest, QueryRequest

router = APIRouter(prefix="/api/rag", tags=["retrieval"])
ALLOWED = {".txt", ".md", ".pdf"}


@router.get("/stats")
def stats():
    return store.stats()


@router.post("/ingest/text")
def ingest_text(req: IngestTextRequest):
    n = store.add(req.text, req.source)
    return {"source": req.source, "chunks": n, **store.stats()}


@router.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    from pathlib import Path
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Supported formats: {', '.join(sorted(ALLOWED))}")
    raw = await file.read()
    if suffix == ".pdf":
        import io
        from pypdf import PdfReader
        text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(raw)).pages)
    else:
        text = raw.decode("utf-8", errors="ignore")
    n = store.add(text, file.filename or "upload")
    if n == 0:
        raise HTTPException(422, "No extractable text in that file.")
    return {"source": file.filename, "chunks": n, **store.stats()}


@router.post("/ingest/corpus")
def ingest_corpus():
    added = store.ingest_dir(settings.corpus_dir)
    return {"added": added, **store.stats()}


@router.post("/query")
def query(req: QueryRequest):
    return {"query": req.query, "hits": store.search(req.query, k=req.top_k)}


@router.delete("/index")
def clear():
    store.clear()
    return store.stats()
