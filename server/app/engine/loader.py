"""Model registry: load, quantise, hot-swap LoRA adapters, free VRAM.

One process, one GPU, 4 GB. Everything here exists to make that survivable:
weights are loaded at an explicit precision, only one LLM is resident at a
time, and adapters attach without reloading the base model.
"""
from __future__ import annotations

import gc
import threading
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from ..config import settings
from .kv_cache import bytes_per_token


class ModelRegistry:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.model = None
        self.base_model = None
        self.tokenizer = None
        self.model_id: str | None = None
        self.precision: str | None = None
        self.adapter: str | None = None
        self.meta: dict = {}
        self.loading = False
        self.error: str | None = None

    # -- lifecycle --------------------------------------------------------
    def _quant_config(self, precision: str):
        if precision == "int4":
            return BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
        if precision == "int8":
            return BitsAndBytesConfig(load_in_8bit=True)
        return None

    def load(self, model_id: str | None = None, precision: str | None = None,
             force: bool = False) -> dict:
        model_id = model_id or settings.base_model
        precision = precision or settings.precision
        with self.lock:
            if not force and self.model_id == model_id and self.precision == precision:
                return self.info()
            self.unload()
            self.loading, self.error = True, None
            try:
                return self._load(model_id, precision)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                self.loading = False

    def _load(self, model_id: str, precision: str) -> dict:
        with self.lock:
            t0 = time.perf_counter()
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            t_tok = time.perf_counter() - t0

            kwargs: dict = {"low_cpu_mem_usage": True}
            qcfg = self._quant_config(precision)
            if qcfg is not None:
                kwargs["quantization_config"] = qcfg
                kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "cpu"
            else:
                kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

            t1 = time.perf_counter()
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
            if qcfg is None and torch.cuda.is_available():
                model = model.to("cuda")
            model.eval()
            t_weights = time.perf_counter() - t1

            self.model = self.base_model = model
            self.model_id, self.precision, self.adapter = model_id, precision, None
            weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
            weight_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
            self.meta = {
                "params": sum(p.numel() for p in model.parameters()),
                "weight_bytes": int(weight_bytes),
                "kv_bytes_per_token": bytes_per_token(model.config),
                "load_tokenizer_s": round(t_tok, 3),
                "load_weights_s": round(t_weights, 3),
                "vram_after_mb": (torch.cuda.memory_allocated() // 2**20)
                if torch.cuda.is_available() else 0,
                "max_position_embeddings": getattr(model.config, "max_position_embeddings", None),
            }
            return self.info()

    def unload(self) -> None:
        with self.lock:
            self.model = self.base_model = self.tokenizer = None
            self.model_id = self.precision = self.adapter = None
            self.meta = {}
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

    # -- LoRA -------------------------------------------------------------
    def attach_adapter(self, name: str) -> dict:
        from peft import PeftModel
        path = Path(settings.adapter_dir) / name
        if not path.exists():
            raise FileNotFoundError(f"No adapter at {path}")
        with self.lock:
            if self.base_model is None:
                self.load()
            self.model = PeftModel.from_pretrained(self.base_model, str(path))
            self.model.eval()
            self.adapter = name
            return self.info()

    def detach_adapter(self) -> dict:
        with self.lock:
            self.model = self.base_model
            self.adapter = None
            return self.info()

    def adapters(self) -> list[str]:
        return sorted(p.name for p in Path(settings.adapter_dir).iterdir()
                      if p.is_dir() and (p / "adapter_config.json").exists())

    # -- info -------------------------------------------------------------
    def ready(self) -> bool:
        return self.model is not None

    def info(self) -> dict:
        return {
            "model_id": self.model_id,
            "precision": self.precision,
            "adapter": self.adapter,
            "ready": self.ready(),
            "loading": self.loading,
            "error": self.error,
            "adapters_available": self.adapters(),
            **self.meta,
        }


registry = ModelRegistry()
