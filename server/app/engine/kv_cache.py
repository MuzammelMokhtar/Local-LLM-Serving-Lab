"""KV cache implementations and accounting.

At long context the KV cache, not the weights, is what kills you. For
Qwen2.5-0.5B (24 layers, 2 KV heads, head_dim 64) an fp16 cache costs
24 * 2 * 2 * 64 * 2 bytes = 12 KB per token, so 32k tokens is ~390 MB. On a
4 GB laptop GPU that is the difference between serving a long document and
crashing.

`QuantizedKVCache` stores keys and values as per-token, per-head symmetric
int8 with an fp16 scale, and keeps the most recent `residual` tokens in fp16
so the freshest, most attention-heavy entries stay exact. That is ~1.94x
smaller with no change to positional indexing, which means no accuracy cliff
of the kind you get from window eviction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers.cache_utils import Cache, DynamicCache


@dataclass
class CacheReport:
    mode: str
    layers: int
    seq_len: int
    physical_bytes: int
    logical_bytes: int

    @property
    def compression(self) -> float:
        return self.logical_bytes / self.physical_bytes if self.physical_bytes else 1.0

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "layers": self.layers,
            "seq_len": self.seq_len,
            "physical_mb": round(self.physical_bytes / 2**20, 2),
            "logical_mb": round(self.logical_bytes / 2**20, 2),
            "compression": round(self.compression, 2),
        }


def _quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 over the head_dim axis -> (int8 values, fp16 scales)."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
    q = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def _dequantize(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (q.to(dtype) * scale.to(dtype))


class QuantizedKVCache(Cache):
    """int8 KV cache with an fp16 residual window.

    Implements the subset of the transformers `Cache` contract that greedy and
    sampled generation actually touch: update / get_seq_length / get_max_length
    / crop / reorder_cache.
    """

    def __init__(self, residual: int = 64):
        super().__init__()
        self.residual = residual
        self._kq: list[torch.Tensor | None] = []
        self._ks: list[torch.Tensor | None] = []
        self._vq: list[torch.Tensor | None] = []
        self._vs: list[torch.Tensor | None] = []
        self._kr: list[torch.Tensor | None] = []   # fp16 residual window
        self._vr: list[torch.Tensor | None] = []
        self._seen_tokens = 0
        self._dtype: torch.dtype | None = None

    # -- plumbing ---------------------------------------------------------
    def _grow(self, layer_idx: int) -> None:
        while len(self._kq) <= layer_idx:
            for lst in (self._kq, self._ks, self._vq, self._vs, self._kr, self._vr):
                lst.append(None)

    def __len__(self) -> int:
        return len(self._kq)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._kq):
            return 0
        n = 0
        if self._kq[layer_idx] is not None:
            n += self._kq[layer_idx].shape[-2]
        if self._kr[layer_idx] is not None:
            n += self._kr[layer_idx].shape[-2]
        return n

    def get_max_length(self) -> int | None:
        return None

    def get_max_cache_shape(self) -> int | None:   # newer transformers name
        return None

    # -- core -------------------------------------------------------------
    def update(self, key_states: torch.Tensor, value_states: torch.Tensor,
               layer_idx: int, cache_kwargs: dict[str, Any] | None = None):
        self._grow(layer_idx)
        self._dtype = key_states.dtype
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]

        kr = key_states if self._kr[layer_idx] is None else torch.cat(
            [self._kr[layer_idx], key_states], dim=-2)
        vr = value_states if self._vr[layer_idx] is None else torch.cat(
            [self._vr[layer_idx], value_states], dim=-2)

        # Spill everything older than the residual window into int8.
        overflow = kr.shape[-2] - self.residual
        if overflow > 0:
            kq, ks = _quantize(kr[..., :overflow, :])
            vq, vs = _quantize(vr[..., :overflow, :])
            if self._kq[layer_idx] is None:
                self._kq[layer_idx], self._ks[layer_idx] = kq, ks
                self._vq[layer_idx], self._vs[layer_idx] = vq, vs
            else:
                self._kq[layer_idx] = torch.cat([self._kq[layer_idx], kq], dim=-2)
                self._ks[layer_idx] = torch.cat([self._ks[layer_idx], ks], dim=-2)
                self._vq[layer_idx] = torch.cat([self._vq[layer_idx], vq], dim=-2)
                self._vs[layer_idx] = torch.cat([self._vs[layer_idx], vs], dim=-2)
            kr, vr = kr[..., overflow:, :], vr[..., overflow:, :]

        self._kr[layer_idx], self._vr[layer_idx] = kr, vr

        dt = key_states.dtype
        if self._kq[layer_idx] is None:
            return kr, vr
        k_full = torch.cat([_dequantize(self._kq[layer_idx], self._ks[layer_idx], dt), kr], dim=-2)
        v_full = torch.cat([_dequantize(self._vq[layer_idx], self._vs[layer_idx], dt), vr], dim=-2)
        return k_full, v_full

    def crop(self, max_length: int) -> None:
        """Needed by assisted / speculative decoding when a draft is rejected."""
        if max_length < 0:
            max_length = self.get_seq_length() + max_length
        for i in range(len(self._kq)):
            n_q = 0 if self._kq[i] is None else self._kq[i].shape[-2]
            if max_length <= n_q:
                for lst in (self._kq, self._ks, self._vq, self._vs):
                    if lst[i] is not None:
                        lst[i] = lst[i][..., :max_length, :]
                self._kr[i] = self._vr[i] = None
            else:
                keep = max_length - n_q
                if self._kr[i] is not None:
                    self._kr[i] = self._kr[i][..., :keep, :]
                    self._vr[i] = self._vr[i][..., :keep, :]
        self._seen_tokens = max_length

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        for i in range(len(self._kq)):
            for lst in (self._kq, self._ks, self._vq, self._vs, self._kr, self._vr):
                if lst[i] is not None:
                    lst[i] = lst[i].index_select(0, beam_idx.to(lst[i].device))

    # -- accounting -------------------------------------------------------
    def report(self) -> CacheReport:
        phys = logical = 0
        esize = torch.empty(0, dtype=self._dtype or torch.float16).element_size()
        for i in range(len(self._kq)):
            for t in (self._kq[i], self._ks[i], self._vq[i], self._vs[i],
                      self._kr[i], self._vr[i]):
                if t is not None:
                    phys += t.numel() * t.element_size()
            for t in (self._kq[i], self._kr[i]):
                if t is not None:
                    logical += t.numel() * 2 * esize   # key + value at the model's own dtype
        return CacheReport("int8+fp16 window", len(self._kq),
                           self.get_seq_length(), phys, logical)


def report_dynamic(cache: DynamicCache, mode: str = "fp16") -> CacheReport:
    phys = 0
    layers = len(cache.key_cache) if hasattr(cache, "key_cache") else len(cache)
    for attr in ("key_cache", "value_cache"):
        for t in getattr(cache, attr, []):
            if t is not None:
                phys += t.numel() * t.element_size()
    return CacheReport(mode, layers, cache.get_seq_length(), phys, phys)


def make_cache(mode: str, residual: int = 64) -> Cache:
    return QuantizedKVCache(residual=residual) if mode == "int8" else DynamicCache()


def describe(cache: Cache) -> dict:
    if isinstance(cache, QuantizedKVCache):
        return cache.report().as_dict()
    return report_dynamic(cache).as_dict()


def bytes_per_token(config) -> int:
    """fp16 KV cost of one extra token, straight from the model config."""
    kv_heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads)
    return 2 * config.num_hidden_layers * kv_heads * head_dim * 2
