"""Vision and speech, loaded lazily and evictable.

On a 4 GB card you cannot hold an LLM, a captioner, CLIP and Whisper at once.
Each model here loads on first use and can be dropped from VRAM by the
/api/mm/unload endpoint, so the lab never has to restart to free memory.
"""
from __future__ import annotations

import io
import threading

import torch

from ..config import settings

_LOCK = threading.RLock()
_CACHE: dict[str, object] = {}


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def unload(which: str | None = None) -> list[str]:
    with _LOCK:
        keys = list(_CACHE) if which in (None, "all") else [k for k in _CACHE if k == which]
        for k in keys:
            _CACHE.pop(k, None)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return keys


def _blip():
    with _LOCK:
        if "blip" not in _CACHE:
            from transformers import BlipForConditionalGeneration, BlipProcessor
            proc = BlipProcessor.from_pretrained(settings.caption_model)
            model = BlipForConditionalGeneration.from_pretrained(
                settings.caption_model, torch_dtype=torch.float16
                if _device() == "cuda" else torch.float32).to(_device()).eval()
            _CACHE["blip"] = (proc, model)
        return _CACHE["blip"]


def _clip():
    with _LOCK:
        if "clip" not in _CACHE:
            from transformers import CLIPModel, CLIPProcessor
            proc = CLIPProcessor.from_pretrained(settings.clip_model)
            model = CLIPModel.from_pretrained(settings.clip_model).to(_device()).eval()
            _CACHE["clip"] = (proc, model)
        return _CACHE["clip"]


def _whisper():
    with _LOCK:
        if "whisper" not in _CACHE:
            from faster_whisper import WhisperModel
            # int8 on CPU keeps VRAM free for the LLM and is real-time on an i5.
            _CACHE["whisper"] = WhisperModel(settings.whisper_model,
                                             device="cpu", compute_type="int8")
        return _CACHE["whisper"]


def _image(data: bytes):
    from PIL import Image
    return Image.open(io.BytesIO(data)).convert("RGB")


def caption(data: bytes, prompt: str | None = None) -> dict:
    proc, model = _blip()
    img = _image(data)
    inputs = proc(img, prompt, return_tensors="pt") if prompt else proc(img, return_tensors="pt")
    inputs = {k: (v.to(_device()).half() if v.dtype == torch.float32 and _device() == "cuda"
                  else v.to(_device())) for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=40, num_beams=3)
    return {"caption": proc.decode(out[0], skip_special_tokens=True).strip(),
            "size": list(img.size)}


def classify(data: bytes, labels: list[str]) -> dict:
    proc, model = _clip()
    img = _image(data)
    inputs = proc(text=[f"a photo of {l}" for l in labels], images=img,
                  return_tensors="pt", padding=True).to(_device())
    with torch.inference_mode():
        probs = model(**inputs).logits_per_image.softmax(dim=-1)[0]
    ranked = sorted(zip(labels, probs.tolist()), key=lambda x: -x[1])
    return {"labels": [{"label": l, "score": round(p, 4)} for l, p in ranked]}


def transcribe(data: bytes, suffix: str = ".wav") -> dict:
    import tempfile
    from pathlib import Path
    model = _whisper()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as fh:
        fh.write(data)
        path = fh.name
    try:
        segments, info = model.transcribe(path, beam_size=1, vad_filter=True)
        segs = [{"start": round(s.start, 2), "end": round(s.end, 2),
                 "text": s.text.strip()} for s in segments]
    finally:
        Path(path).unlink(missing_ok=True)
    return {"text": " ".join(s["text"] for s in segs).strip(),
            "language": info.language,
            "duration_s": round(info.duration, 2),
            "segments": segs}


def loaded() -> list[str]:
    return sorted(_CACHE)
