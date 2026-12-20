"""Streaming generation with per-request instrumentation."""
from __future__ import annotations

import threading
import time
from typing import Iterator

import torch
from transformers import TextIteratorStreamer

from . import kv_cache as kv
from .loader import registry
from .profiler import gpu_snapshot, roofline


def build_prompt(tokenizer, messages: list[dict], system: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def stream_chat(messages: list[dict], *, system: str | None = None,
                max_new_tokens: int = 320, temperature: float = 0.7,
                top_p: float = 0.9, kv_mode: str = "fp16",
                speculative: int = 0) -> Iterator[dict]:
    """Yields {'type': 'token'|'stats'|'error', ...} events."""
    if not registry.ready():
        try:
            registry.load()
        except Exception as exc:
            yield {"type": "error",
                   "message": f"The model could not be loaded ({type(exc).__name__}: {exc}). "
                              "On a first run this usually means the download failed; "
                              "check your connection and send the message again."}
            return
    tok, model = registry.tokenizer, registry.model

    notes: list[str] = []
    if speculative > 0 and kv_mode == "int8":
        # Assisted decoding rewinds the cache on rejection; keep that path on
        # the stock fp16 cache so the two optimisations never fight.
        kv_mode = "fp16"
        notes.append("int8 KV disabled: speculative decoding owns the cache")

    text = build_prompt(tok, messages, system)
    inputs = tok(text, return_tensors="pt").to(model.device)
    n_prompt = int(inputs["input_ids"].shape[-1])
    cache = kv.make_cache(kv_mode)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        **inputs, streamer=streamer, max_new_tokens=max_new_tokens,
        past_key_values=cache, use_cache=True,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
    )
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
    else:
        gen_kwargs.update(do_sample=False)
    if speculative > 0:
        gen_kwargs["prompt_lookup_num_tokens"] = int(speculative)

    error: list[str] = []

    def _run():
        try:
            with torch.inference_mode():
                model.generate(**gen_kwargs)
        except Exception as exc:  # surfaced to the client, not swallowed
            error.append(f"{type(exc).__name__}: {exc}")
            streamer.end()

    worker = threading.Thread(target=_run, daemon=True)
    t0 = time.perf_counter()
    worker.start()

    ttft = None
    pieces: list[str] = []
    for piece in streamer:
        if not piece:
            continue
        if ttft is None:
            ttft = time.perf_counter() - t0
        pieces.append(piece)
        yield {"type": "token", "text": piece}
    worker.join()
    elapsed = time.perf_counter() - t0

    if error:
        yield {"type": "error", "message": error[0]}
        return

    full = "".join(pieces)
    n_out = len(tok(full, add_special_tokens=False)["input_ids"]) or 1
    ttft = ttft or elapsed
    decode_s = max(elapsed - ttft, 1e-6)
    decode_tps = (n_out - 1) / decode_s if n_out > 1 else n_out / elapsed

    if speculative > 0 and n_out > max_new_tokens:
        notes.append(f"speculative decoding overshot the {max_new_tokens}-token cap by "
                     f"{n_out - max_new_tokens} (accepted draft block)")
    meta = registry.meta
    rl = roofline(meta.get("weight_bytes", 0), meta.get("kv_bytes_per_token", 0),
                  n_prompt + n_out, decode_tps)
    yield {
        "type": "stats",
        "prompt_tokens": n_prompt,
        "output_tokens": n_out,
        "ttft_ms": round(ttft * 1000, 1),
        "prefill_tps": round(n_prompt / ttft, 1) if ttft else 0,
        "decode_tps": round(decode_tps, 2),
        "total_s": round(elapsed, 3),
        "kv_mode": kv_mode,
        "speculative": speculative,
        "cache": kv.describe(cache),
        "roofline": rl,
        "peak_vram_mb": (torch.cuda.max_memory_allocated() // 2**20)
        if torch.cuda.is_available() else 0,
        "gpu": gpu_snapshot(),
        "model": {"id": registry.model_id, "precision": registry.precision,
                  "adapter": registry.adapter},
        "notes": notes,
    }


def complete(messages: list[dict], **kw) -> str:
    """Blocking helper used by the agent loop and the benchmark harness."""
    out = []
    for ev in stream_chat(messages, **kw):
        if ev["type"] == "token":
            out.append(ev["text"])
        elif ev["type"] == "error":
            raise RuntimeError(ev["message"])
    return "".join(out)
