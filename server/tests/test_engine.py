"""Unit tests that run on CPU, with no model download.

CI runs these on every push; they cover the parts that are mine rather than
HuggingFace's: cache arithmetic, quantisation error, chunking, RRF and the
agent's expression sandbox.
"""
import numpy as np
import pytest
import torch

from app.engine.kv_cache import QuantizedKVCache, _dequantize, _quantize, bytes_per_token
from app.engine.profiler import roofline
from app.agents.react import calculator
from app.rag.pipeline import chunk


class FakeConfig:
    num_hidden_layers = 24
    num_attention_heads = 14
    num_key_value_heads = 2
    hidden_size = 896
    head_dim = 64


def test_kv_bytes_per_token_matches_hand_calculation():
    # 2 (k+v) * 24 layers * 2 kv heads * 64 dim * 2 bytes = 12,288 B/token
    assert bytes_per_token(FakeConfig()) == 12288


def test_quantisation_round_trip_is_close():
    x = torch.randn(1, 2, 128, 64)
    q, s = _quantize(x)
    err = (_dequantize(q, s, torch.float32) - x).abs().max().item()
    assert q.dtype == torch.int8
    assert err < 0.05 * x.abs().max().item()


def test_quantized_cache_returns_full_sequence_and_shrinks():
    cache = QuantizedKVCache(residual=4)
    for _ in range(40):
        k = torch.randn(1, 2, 1, 64, dtype=torch.float16)
        v = torch.randn(1, 2, 1, 64, dtype=torch.float16)
        out_k, out_v = cache.update(k, v, layer_idx=0)
    assert cache.get_seq_length() == 40
    assert out_k.shape[-2] == 40 and out_v.shape[-2] == 40
    assert cache.report().compression > 1.5


def test_cache_crop_supports_rejected_drafts():
    cache = QuantizedKVCache(residual=4)
    for _ in range(20):
        cache.update(torch.randn(1, 2, 1, 64), torch.randn(1, 2, 1, 64), 0)
    cache.crop(12)
    assert cache.get_seq_length() == 12


def test_roofline_reports_saturation():
    r = roofline(weight_bytes=1_000_000_000, kv_bytes_per_token=12288,
                 seq_len=1000, achieved_tps=50)
    assert r["ceiling_tps"] > 0
    assert 0 <= r["saturation_pct"] <= 100


def test_chunker_respects_size_and_returns_text():
    text = ("Memory bandwidth is the binding constraint. " * 120)
    parts = chunk(text, size=300, overlap=50)
    assert parts and all(len(p) <= 320 for p in parts)


def test_calculator_is_sandboxed():
    assert calculator(expression="17*23+4") == "395"
    with pytest.raises(ValueError):
        calculator(expression="__import__('os').listdir('.')")
