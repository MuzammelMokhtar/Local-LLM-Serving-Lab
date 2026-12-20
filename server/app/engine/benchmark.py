"""Sweep harness: run the same prompt under different serving configurations
and report what each one actually costs."""
from __future__ import annotations

import time
import uuid
from threading import Lock

import torch

from . import kv_cache as kv
from .generate import build_prompt
from .loader import registry
from .profiler import gpu_snapshot, roofline

PROMPT = ("Explain, in about 150 words, why single-stream LLM decoding is "
          "limited by memory bandwidth rather than by arithmetic throughput.")

JOBS: dict[str, dict] = {}
_LOCK = Lock()


def _one(model_id: str, precision: str, kv_mode: str, speculative: int,
         max_new_tokens: int, prompt: str) -> dict:
    registry.load(model_id, precision)
    tok, model = registry.tokenizer, registry.model
    text = build_prompt(tok, [{"role": "user", "content": prompt}])
    inputs = tok(text, return_tensors="pt").to(model.device)
    n_prompt = int(inputs["input_ids"].shape[-1])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # Prefill only, to isolate time-to-first-token.
    cache = kv.make_cache(kv_mode)
    t0 = time.perf_counter()
    with torch.inference_mode():
        model(**inputs, past_key_values=cache, use_cache=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0

    gen_kwargs = dict(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                      past_key_values=kv.make_cache(kv_mode), use_cache=True,
                      pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if speculative > 0:
        gen_kwargs["prompt_lookup_num_tokens"] = speculative
        gen_kwargs["past_key_values"] = kv.make_cache("fp16")

    t1 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**gen_kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t1

    n_out = int(out.shape[-1]) - n_prompt
    decode_s = max(total_s - prefill_s, 1e-6)
    decode_tps = n_out / decode_s
    meta = registry.meta
    rl = roofline(meta.get("weight_bytes", 0), meta.get("kv_bytes_per_token", 0),
                  n_prompt + n_out, decode_tps)
    return {
        "label": f"{precision} / kv={kv_mode}" + (f" / spec={speculative}" if speculative else ""),
        "model_id": model_id, "precision": precision, "kv_mode": kv_mode,
        "speculative": speculative,
        "prompt_tokens": n_prompt, "output_tokens": n_out,
        "ttft_ms": round(prefill_s * 1000, 1),
        "prefill_tps": round(n_prompt / prefill_s, 1),
        "decode_tps": round(decode_tps, 2),
        "total_s": round(total_s, 3),
        "weight_mb": round(meta.get("weight_bytes", 0) / 2**20, 1),
        "cache": kv.describe(cache),
        "peak_vram_mb": (torch.cuda.max_memory_allocated() // 2**20)
        if torch.cuda.is_available() else 0,
        "saturation_pct": rl["saturation_pct"],
        "ceiling_tps": rl["ceiling_tps"],
    }


def default_matrix(model_id: str) -> list[dict]:
    return [
        {"model_id": model_id, "precision": "fp16", "kv_mode": "fp16", "speculative": 0},
        {"model_id": model_id, "precision": "fp16", "kv_mode": "int8", "speculative": 0},
        {"model_id": model_id, "precision": "fp16", "kv_mode": "fp16", "speculative": 10},
        {"model_id": model_id, "precision": "int4", "kv_mode": "fp16", "speculative": 0},
    ]


def run_job(job_id: str, matrix: list[dict], max_new_tokens: int, prompt: str) -> None:
    rows: list[dict] = []
    for i, cfg in enumerate(matrix):
        with _LOCK:
            JOBS[job_id]["status"] = "running"
            JOBS[job_id]["progress"] = {"done": i, "total": len(matrix),
                                        "current": cfg}
        try:
            rows.append(_one(max_new_tokens=max_new_tokens, prompt=prompt, **cfg))
        except Exception as exc:
            rows.append({"label": f"{cfg['precision']} / kv={cfg['kv_mode']}",
                         "error": f"{type(exc).__name__}: {exc}", **cfg})
        with _LOCK:
            JOBS[job_id]["rows"] = rows
    with _LOCK:
        JOBS[job_id].update(status="done", rows=rows,
                            progress={"done": len(matrix), "total": len(matrix)},
                            gpu=gpu_snapshot())


def new_job() -> str:
    jid = uuid.uuid4().hex[:8]
    JOBS[jid] = {"id": jid, "status": "queued", "rows": [],
                 "progress": {"done": 0, "total": 0}}
    return jid
