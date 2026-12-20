import json

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from ..agents.react import TOOLS, run
from ..schemas import AgentRequest

router = APIRouter(prefix="/api/agent", tags=["agent"])


@router.get("/tools")
def tools():
    return {"tools": [{"name": n, "description": d} for n, (_, d) in TOOLS.items()]}


@router.post("/stream")
def agent_stream(req: AgentRequest):
    def gen():
        try:
            for ev in run(req.question, max_steps=req.max_steps):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'text': f'{type(exc).__name__}: {exc}'})}\n\n"
        yield "data: {\"type\": \"done\"}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})
