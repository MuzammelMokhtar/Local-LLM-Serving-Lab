"""Hybrid retrieval: dense embeddings + BM25, fused with Reciprocal Rank Fusion.

Dense retrieval alone misses exact identifiers (error codes, function names,
part numbers); BM25 alone misses paraphrase. RRF needs no score calibration
between the two, which is why it beats a weighted sum you have to hand-tune.

The embedding model runs on CPU by default. On a 4 GB GPU, the 90 MB it would
take is 90 MB the LLM does not get, and MiniLM on an i5 is fast enough.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np

from ..config import settings

_MODEL = None
_LOCK = threading.RLock()


def embedder():
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            from sentence_transformers import SentenceTransformer
            _MODEL = SentenceTransformer(settings.embed_model, device=settings.embed_device)
        return _MODEL


def chunk(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Sentence-aware windows, so a chunk rarely starts mid-thought."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, buf = [], ""
    for s in sentences:
        if len(buf) + len(s) + 1 <= size:
            buf = f"{buf} {s}".strip()
        else:
            if buf:
                chunks.append(buf)
            buf = (buf[-overlap:] + " " + s).strip() if overlap and buf else s
            while len(buf) > size:
                chunks.append(buf[:size])
                buf = buf[size - overlap:]
    if buf:
        chunks.append(buf)
    return chunks


def read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


class HybridStore:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.sources: list[str] = []
        self.vectors: np.ndarray | None = None
        self.bm25 = None
        self.lock = threading.RLock()
        self.load()

    # -- persistence ------------------------------------------------------
    @property
    def _vec_path(self) -> Path:
        return settings.index_dir / "vectors.npy"

    @property
    def _meta_path(self) -> Path:
        return settings.index_dir / "meta.json"

    def save(self) -> None:
        if self.vectors is not None:
            np.save(self._vec_path, self.vectors)
        self._meta_path.write_text(json.dumps(
            {"texts": self.texts, "sources": self.sources}), encoding="utf-8")

    def load(self) -> None:
        if self._meta_path.exists():
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self.texts, self.sources = meta["texts"], meta["sources"]
            if self._vec_path.exists():
                self.vectors = np.load(self._vec_path)
            self._rebuild_bm25()

    def clear(self) -> None:
        with self.lock:
            self.texts, self.sources, self.vectors, self.bm25 = [], [], None, None
            for p in (self._vec_path, self._meta_path):
                p.unlink(missing_ok=True)

    def _rebuild_bm25(self) -> None:
        try:
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi([t.lower().split() for t in self.texts]) if self.texts else None
        except Exception:
            self.bm25 = None

    # -- writes -----------------------------------------------------------
    def add(self, text: str, source: str) -> int:
        parts = chunk(text)
        if not parts:
            return 0
        vecs = embedder().encode(parts, normalize_embeddings=True,
                                 batch_size=32, show_progress_bar=False)
        vecs = np.asarray(vecs, dtype=np.float32)
        with self.lock:
            self.texts.extend(parts)
            self.sources.extend([source] * len(parts))
            self.vectors = vecs if self.vectors is None else np.vstack([self.vectors, vecs])
            self._rebuild_bm25()
            self.save()
        return len(parts)

    def ingest_dir(self, directory: Path) -> dict:
        added = {}
        for p in sorted(directory.glob("**/*")):
            if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}:
                added[p.name] = self.add(read_file(p), p.name)
        return added

    # -- reads ------------------------------------------------------------
    def search(self, query: str, k: int = 5, alpha: float = 60.0) -> list[dict]:
        if not self.texts:
            return []
        q = np.asarray(embedder().encode([query], normalize_embeddings=True),
                       dtype=np.float32)[0]
        dense = self.vectors @ q
        dense_rank = np.argsort(-dense)[: k * 4]

        fused: dict[int, float] = {}
        for rank, idx in enumerate(dense_rank):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (alpha + rank + 1)
        if self.bm25 is not None:
            lex = np.asarray(self.bm25.get_scores(query.lower().split()))
            for rank, idx in enumerate(np.argsort(-lex)[: k * 4]):
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (alpha + rank + 1)
            lex_norm = lex / (lex.max() or 1.0)
        else:
            lex_norm = np.zeros_like(dense)

        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [{
            "id": i,
            "text": self.texts[i],
            "source": self.sources[i],
            "dense": round(float(dense[i]), 4),
            "lexical": round(float(lex_norm[i]), 4),
            "score": round(float(s), 5),
        } for i, s in top]

    def stats(self) -> dict:
        return {
            "chunks": len(self.texts),
            "documents": len(set(self.sources)),
            "sources": sorted(set(self.sources)),
            "dim": int(self.vectors.shape[1]) if self.vectors is not None else 0,
            "embed_model": settings.embed_model,
            "embed_device": settings.embed_device,
            "index_mb": round((self.vectors.nbytes / 2**20) if self.vectors is not None else 0, 2),
        }


store = HybridStore()

GROUNDED_SYSTEM = (
    "You answer strictly from the numbered context passages. Cite the passages "
    "you use as [1], [2] and so on, inline. If the passages do not contain the "
    "answer, say that they do not and stop. Never invent a citation."
)


def build_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[{n}] ({h['source']}) {h['text']}" for n, h in enumerate(hits, 1))
