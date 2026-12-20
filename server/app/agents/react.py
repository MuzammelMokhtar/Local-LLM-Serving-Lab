"""A small ReAct loop that a 0.5B model can actually drive.

Two design choices make this work on a tiny model:
  1. One JSON object per turn, with a schema short enough to fit in working
     memory, rather than OpenAI-style parallel tool calls.
  2. A repair pass: if the model emits prose around the JSON, or trailing
     commas, we extract and fix rather than failing the turn.
"""
from __future__ import annotations

import ast
import json
import operator as op
import re
from typing import Callable, Iterator

from ..engine.generate import complete
from ..engine.profiler import gpu_snapshot, hardware
from ..rag.pipeline import store

_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg, ast.FloorDiv: op.floordiv}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only arithmetic is allowed")


def calculator(expression: str = "", **_) -> str:
    """Arithmetic only: the expression is parsed to an AST and walked, so no
    eval() and no way to reach the interpreter."""
    return str(_eval(ast.parse(str(expression), mode="eval").body))


def search_docs(query: str = "", **_) -> str:
    hits = store.search(query, k=3)
    if not hits:
        return "The document index is empty."
    return "\n".join(f"[{i}] ({h['source']}) {h['text'][:400]}" for i, h in enumerate(hits, 1))


def gpu_telemetry(**_) -> str:
    s, hw = gpu_snapshot(), hardware()
    return json.dumps({"gpu": hw.name, "vram_used_mb": s.get("vram_used_mb"),
                       "vram_total_mb": s.get("vram_total_mb"),
                       "utilisation_pct": s.get("gpu_util_pct"),
                       "temperature_c": s.get("temp_c"),
                       "memory_bandwidth_gbs": round(hw.bandwidth / 1e9, 1)})


def kv_cache_math(tokens: str = "4096", **_) -> str:
    """Size the KV cache for the loaded model at a given context length."""
    from ..engine.loader import registry
    per_tok = registry.meta.get("kv_bytes_per_token", 0)
    n = int(re.sub(r"[^0-9]", "", str(tokens)) or 4096)
    return (f"{n} tokens x {per_tok} bytes/token = "
            f"{per_tok * n / 2**20:.1f} MB in fp16, "
            f"{per_tok * n / 2**20 / 1.94:.1f} MB with the int8 cache.")


TOOLS: dict[str, tuple[Callable, str]] = {
    "calculator": (calculator, 'evaluate arithmetic. input: {"expression": "17*23+4"}'),
    "search_docs": (search_docs, 'search the ingested documents. input: {"query": "..."}'),
    "gpu_telemetry": (gpu_telemetry, "read live GPU memory, utilisation and temperature. input: {}"),
    "kv_cache_math": (kv_cache_math, 'size the KV cache at a context length. input: {"tokens": "8192"}'),
}

SYSTEM = """You are a tool-using agent. Reply with ONE JSON object and nothing else.

To use a tool:
{"thought": "why", "action": "<tool name>", "action_input": {...}}

To answer the user:
{"thought": "why", "final": "the answer"}

Tools:
""" + "\n".join(f"- {n}: {d}" for n, (_, d) in TOOLS.items())


def _parse(raw: str) -> dict:
    raw = raw.strip()
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return {"final": raw}
    blob = match.group(0)
    for attempt in (blob, re.sub(r",\s*([}\]])", r"\1", blob), blob.replace("'", '"')):
        try:
            parsed = json.loads(attempt)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return {"final": raw}


def run(question: str, max_steps: int = 5) -> Iterator[dict]:
    transcript: list[dict] = [{"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        raw = complete(transcript, system=SYSTEM, temperature=0.2,
                       max_new_tokens=220, kv_mode="fp16")
        action = _parse(raw)
        yield {"type": "thought", "step": step, "text": action.get("thought", ""), "raw": raw}

        if "final" in action or "action" not in action:
            yield {"type": "final", "step": step,
                   "text": action.get("final") or raw}
            return

        name = str(action.get("action", "")).strip()
        args = action.get("action_input") or {}
        if isinstance(args, str):
            args = {"query": args, "expression": args, "tokens": args}
        yield {"type": "action", "step": step, "tool": name, "input": args}

        if name not in TOOLS:
            result = f"No tool named {name!r}. Pick one of: {', '.join(TOOLS)}."
        else:
            try:
                result = TOOLS[name][0](**args)
            except Exception as exc:
                result = f"{type(exc).__name__}: {exc}"
        yield {"type": "observation", "step": step, "tool": name, "text": result}

        transcript += [
            {"role": "assistant", "content": json.dumps(action)},
            {"role": "user", "content": f"Tool result: {result}\n"
                                        "Reply with the next JSON object."},
        ]
    yield {"type": "final", "step": max_steps,
           "text": "Step budget reached before the agent produced an answer."}
