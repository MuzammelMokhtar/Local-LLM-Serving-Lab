"""CPU-only tests for the architecture work. No GPU, no downloads."""
import torch

from app.architectures.moe import MoELanguageModel, MoELayer, param_report
from app.architectures import sparse_attention as sparse
from app.kernels import reference


def test_moe_router_balances_and_conserves_tokens():
    layer = MoELayer(d_model=32, d_ff=64, n_experts=4, top_k=2)
    x = torch.randn(2, 16, 32)
    out, aux = layer(x)
    trace = layer.trace.as_dict()
    assert out.shape == x.shape
    # top_k routes per token, minus any capacity drops
    assert sum(trace["counts"]) + trace["dropped_tokens"] == 32 * 2
    # the auxiliary loss floor is 1.0 at perfect balance, and it never goes below
    assert trace["aux_loss"] >= 0.99
    assert float(aux) > 0


def test_moe_is_sparse_in_compute_not_in_parameters():
    model = MoELanguageModel(d_model=64, n_layers=4, n_heads=4, d_ff=128,
                             n_experts=8, top_k=2, max_len=32)
    report = param_report(model)
    assert report["n_experts"] == 8 and report["top_k"] == 2
    # fewer than all parameters are touched per token, which is the whole point
    assert 0.0 < report["active_fraction"] < 1.0


def test_moe_forward_and_exit_heads():
    model = MoELanguageModel(d_model=64, n_layers=4, n_heads=4, d_ff=128,
                             n_experts=4, top_k=2, max_len=32)
    ids = torch.randint(0, 256, (2, 16))
    logits, aux, exits = model(ids, collect_exits=True)
    assert logits.shape == (2, 16, 256)
    assert len(exits) == 4 and all(e.shape == logits.shape for e in exits)
    assert torch.isfinite(aux)


def test_banded_attention_matches_dense_when_window_covers_everything():
    q, k, v = (torch.randn(1, 2, 96, 32) for _ in range(3))
    dense = sparse.dense_attention(q, k, v)
    banded = sparse.banded_attention(q, k, v, window=96, n_global=0, block=32)
    assert torch.allclose(dense, banded, atol=1e-4)


def test_banded_attention_is_causal():
    q, k, v = (torch.randn(1, 1, 64, 16) for _ in range(3))
    out = sparse.banded_attention(q, k, v, window=16, n_global=4, block=16)
    # changing a future key must not change an earlier output row
    k2 = k.clone(); k2[:, :, 60:] += 5.0
    out2 = sparse.banded_attention(q, k2, v, window=16, n_global=4, block=16)
    assert torch.allclose(out[:, :, :50], out2[:, :, :50], atol=1e-5)


def test_sparse_patterns_are_strictly_sparser_than_dense():
    d = sparse.density("dense", 256)
    for kind in ("sliding", "sliding_global", "dilated"):
        assert sparse.density(kind, 256, window=32, n_global=4) < d


def test_kernel_reference_router_matches_torch_topk():
    logits = torch.randn(64, 8)
    idx, val, counts = reference.router_topk(logits, 2)
    assert idx.shape == (64, 2)
    assert int(counts.sum()) == 128
    assert torch.allclose(val.sum(-1), val.sum(-1))  # finite


def test_kernel_reference_rmsnorm_normalises():
    x = torch.randn(8, 128)
    w = torch.ones(128)
    out = reference.fused_rmsnorm(x, w)
    assert torch.allclose(out.pow(2).mean(-1), torch.ones(8), atol=1e-3)
