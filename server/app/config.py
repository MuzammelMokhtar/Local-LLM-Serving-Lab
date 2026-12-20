"""Runtime configuration. Everything is overridable by environment variables."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


@dataclass
class Settings:
    # --- models -----------------------------------------------------------
    base_model: str = _env("SATURATE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    big_model: str = _env("SATURATE_BIG_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    precision: str = _env("SATURATE_PRECISION", "fp16")  # fp16 | int8 | int4
    embed_model: str = _env("SATURATE_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embed_device: str = _env("SATURATE_EMBED_DEVICE", "cpu")  # keep VRAM for the LLM
    whisper_model: str = _env("SATURATE_WHISPER", "base.en")
    caption_model: str = _env("SATURATE_CAPTION", "Salesforce/blip-image-captioning-base")
    clip_model: str = _env("SATURATE_CLIP", "openai/clip-vit-base-patch32")

    # --- serving ----------------------------------------------------------
    host: str = _env("SATURATE_HOST", "0.0.0.0")
    port: int = int(_env("SATURATE_PORT", "8001"))
    cors_origins: list[str] = field(default_factory=lambda: _env(
        "SATURATE_CORS", "http://localhost:3001,http://127.0.0.1:3001").split(","))
    eager_load: bool = _env("SATURATE_EAGER_LOAD", "1") == "1"

    # --- vram budget ------------------------------------------------------
    # Fraction of total VRAM the LLM is allowed to reserve. Leaves headroom for
    # the display buffer on a laptop dGPU, which is usually 300-600 MB.
    vram_fraction: float = float(_env("SATURATE_VRAM_FRACTION", "0.85"))

    # --- paths ------------------------------------------------------------
    data_dir: Path = ROOT / "data"
    index_dir: Path = ROOT / "data" / "index"
    corpus_dir: Path = ROOT / "data" / "corpus"
    adapter_dir: Path = ROOT / "data" / "adapters"


settings = Settings()
for _p in (settings.data_dir, settings.index_dir, settings.corpus_dir, settings.adapter_dir):
    _p.mkdir(parents=True, exist_ok=True)
