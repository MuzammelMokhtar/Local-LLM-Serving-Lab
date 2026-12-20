import json

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from ..engine.generate import stream_chat
from ..rag.pipeline import GROUNDED_SYSTEM, build_context, store
from ..schemas import ChatRequest, RagChatRequest

router = APIRouter(prefix="/api/chat", tags=["chat"])
SSE = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
       "X-Accel-Buffering": "no", "Connection": "keep-alive"}


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/stream")
def chat_stream(req: ChatRequest):
    def gen():
        for ev in stream_chat([m.model_dump() for m in req.messages],
                              system=req.system, max_new_tokens=req.max_new_tokens,
                              temperature=req.temperature, top_p=req.top_p,
                              kv_mode=req.kv_mode, speculative=req.speculative):
            yield sse(ev)
        yield sse({"type": "done"})
    return StreamingResponse(gen(), media_type="text/event-stream", headers=SSE)


@router.post("/rag/stream")
def rag_stream(req: RagChatRequest):
    question = req.messages[-1].content if req.messages else ""
    hits = store.search(question, k=req.top_k)

    def gen():
        yield sse({"type": "sources", "hits": hits})
        if not hits:
            yield sse({"type": "token",
                       "text": "Nothing is indexed yet. Add a document on the "
                               "Retrieval tab and ask again."})
            yield sse({"type": "done"})
            return
        grounded = [m.model_dump() for m in req.messages[:-1]]
        grounded.append({"role": "user",
                         "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}"})
        for ev in stream_chat(grounded, system=GROUNDED_SYSTEM,
                              max_new_tokens=req.max_new_tokens,
                              temperature=req.temperature, top_p=req.top_p,
                              kv_mode=req.kv_mode, speculative=req.speculative):
            yield sse(ev)
        yield sse({"type": "done"})
    return StreamingResponse(gen(), media_type="text/event-stream", headers=SSE)
