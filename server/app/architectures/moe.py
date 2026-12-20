"""Mixture of Experts, built from scratch, with expert offloading.

Two things make an MoE layer work and both are easy to get wrong:

1. **Load balance.** A top-k router left alone collapses: a few experts win
   early, get all the gradient, and win harder. The Switch Transformer
   auxiliary loss fixes it by penalising the dot product of the fraction of
   tokens routed to each expert and the mean router probability for that
   expert. Minimising it pushes both toward uniform.

       aux = N * sum_i ( f_i * P_i )

   where f_i is the token fraction and P_i the mean gate probability.
   It is N (not 1) at perfect balance, so the loss floor is 1.0 after scaling.

2. **Memory.** An MoE trades memory for compute: 8 experts cost 8x the FFN
   parameters but each token still only touches k of them. On a 4 GB card that
   is the wrong way round, so `ExpertOffloadCache` keeps the cold experts in
   pinned host memory and streams the hot ones over PCIe on demand, LRU
   evicted. That is the technique that makes a large MoE fit on a small GPU,
   and it turns the FFN into a bandwidth problem over PCIe instead of VRAM.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Expert offloading
# --------------------------------------------------------------------------
@dataclass
class TransferStats:
    hits: int = 0
    misses: int = 0
    bytes_moved: int = 0
    seconds: float = 0.0

    def as_dict(self) -> dict:
        total = self.hits + self.misses
        gbps = (self.bytes_moved / self.seconds / 1e9) if self.seconds > 0 else 0.0
        return {
            "hits": self.hits, "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
            "mb_moved": round(self.bytes_moved / 2**20, 1),
            "transfer_s": round(self.seconds, 3),
            "pcie_gbps": round(gbps, 2),
        }


class ExpertOffloadCache:
    """Keeps `resident` experts on the GPU; the rest live in pinned host RAM.

    Pinned memory is the point: pageable host memory forces the driver to stage
    the copy through a bounce buffer, which roughly halves effective PCIe
    bandwidth and blocks the stream. Pinned pages can be DMA'd directly and
    asynchronously.
    """

    def __init__(self, experts: nn.ModuleList, resident: int, device: torch.device):
        self.experts = experts
        self.resident = max(1, resident)
        self.device = device
        self.order: list[int] = []          # LRU, most recent last
        self.stats = TransferStats()
        self.enabled = device.type == "cuda" and resident < len(experts)
        if self.enabled:
            for e in experts:
                e.to("cpu")
                for p in e.parameters():
                    p.data = p.data.pin_memory()

    def bring_in(self, idx: int) -> nn.Module:
        expert = self.experts[idx]
        if not self.enabled:
            return expert
        if idx in self.order:
            self.stats.hits += 1
            self.order.remove(idx)
            self.order.append(idx)
            return expert

        self.stats.misses += 1
        while len(self.order) >= self.resident:
            evict = self.order.pop(0)
            self.experts[evict].to("cpu", non_blocking=True)
        t0 = time.perf_counter()
        expert.to(self.device, non_blocking=True)
        torch.cuda.synchronize()
        self.stats.seconds += time.perf_counter() - t0
        self.stats.bytes_moved += sum(p.numel() * p.element_size()
                                      for p in expert.parameters())
        self.order.append(idx)
        return expert

    def reset(self) -> None:
        self.stats = TransferStats()


# --------------------------------------------------------------------------
# Router and experts
# --------------------------------------------------------------------------
class Expert(nn.Module):
    """SwiGLU feed-forward, the same shape modern dense models use."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


@dataclass
class RouterTrace:
    counts: list[int] = field(default_factory=list)
    mean_prob: list[float] = field(default_factory=list)
    aux_loss: float = 0.0
    dropped: int = 0
    tokens: int = 0

    def as_dict(self) -> dict:
        n = len(self.counts) or 1
        total = sum(self.counts) or 1
        share = [c / total for c in self.counts]
        # 1.0 means perfectly uniform; higher means a few experts dominate.
        imbalance = max(share) * n if share else 1.0
        return {
            "counts": self.counts,
            "share": [round(s, 4) for s in share],
            "mean_prob": [round(p, 4) for p in self.mean_prob],
            "aux_loss": round(self.aux_loss, 4),
            "imbalance": round(imbalance, 3),
            "dropped_tokens": self.dropped,
            "tokens": self.tokens,
        }


class MoELayer(nn.Module):
    """Top-k routed mixture with capacity limits and optional offloading."""

    def __init__(self, d_model: int, d_ff: int, n_experts: int = 8, top_k: int = 2,
                 capacity_factor: float = 1.25, aux_weight: float = 0.01,
                 resident: int | None = None):
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.capacity_factor, self.aux_weight = capacity_factor, aux_weight
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(Expert(d_model, d_ff) for _ in range(n_experts))
        self.cache: ExpertOffloadCache | None = None
        self.resident = resident
        self.trace = RouterTrace()

    def enable_offload(self, resident: int, device: torch.device) -> None:
        self.cache = ExpertOffloadCache(self.experts, resident, device)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        n_tok = flat.shape[0]

        logits = self.router(flat)                       # [N, E]
        probs = F.softmax(logits, dim=-1)
        top_p, top_i = probs.topk(self.top_k, dim=-1)    # [N, k]
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)  # renormalise the kept mass

        # Switch auxiliary loss, computed on all tokens and all experts.
        one_hot = F.one_hot(top_i[:, 0], self.n_experts).to(probs.dtype)
        f_i = one_hot.mean(dim=0)
        P_i = probs.mean(dim=0)
        aux = self.n_experts * torch.sum(f_i * P_i)

        capacity = int(self.capacity_factor * n_tok * self.top_k / self.n_experts) + 1
        out = torch.zeros_like(flat)
        counts, dropped = [0] * self.n_experts, 0

        for e in range(self.n_experts):
            slot = (top_i == e)                          # [N, k]
            if not slot.any():
                continue
            token_idx, k_idx = slot.nonzero(as_tuple=True)
            if token_idx.numel() > capacity:             # capacity drop
                dropped += int(token_idx.numel() - capacity)
                token_idx, k_idx = token_idx[:capacity], k_idx[:capacity]
            # Offloading mutates parameter devices in place, so it is an
            # inference-only path; training always uses resident experts.
            use_cache = self.cache is not None and not self.training
            expert = self.cache.bring_in(e) if use_cache else self.experts[e]
            weight = top_p[token_idx, k_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, expert(flat[token_idx]) * weight)
            counts[e] = int(token_idx.numel())

        self.trace = RouterTrace(counts=counts, mean_prob=P_i.detach().float().tolist(),
                                 aux_loss=float(aux.detach()), dropped=dropped,
                                 tokens=n_tok)
        return out.view(B, T, D), aux * self.aux_weight

    def offload_stats(self) -> dict:
        return self.cache.stats.as_dict() if self.cache else {"enabled": False}


# --------------------------------------------------------------------------
# A small MoE language model, so the mechanism is demonstrable end to end
# --------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, moe: bool, **moe_kw):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.norm1, self.norm2 = RMSNorm(d_model), RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.moe = MoELayer(d_model, d_ff, **moe_kw) if moe else None
        self.ffn = None if moe else Expert(d_model, d_ff)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(D, dim=-1)
        shape = lambda t: t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        att = F.scaled_dot_product_attention(shape(q), shape(k), shape(v), is_causal=True)
        x = x + self.proj(att.transpose(1, 2).reshape(B, T, D))
        if self.moe is not None:
            delta, aux = self.moe(self.norm2(x))
            return x + delta, aux
        return x + self.ffn(self.norm2(x)), x.new_zeros(())


class MoELanguageModel(nn.Module):
    """Byte-level so it needs no tokenizer and no download. Small enough to
    train to a visibly falling loss in a couple of minutes on an RTX 3050."""

    def __init__(self, vocab: int = 256, d_model: int = 256, n_layers: int = 4,
                 n_heads: int = 4, d_ff: int = 512, n_experts: int = 8,
                 top_k: int = 2, max_len: int = 256, moe_every: int = 2):
        super().__init__()
        self.max_len = max_len
        self.embed = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, d_ff, moe=(i % moe_every == 1),
                  n_experts=n_experts, top_k=top_k)
            for i in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        # Early-exit heads: one shared classifier read off each layer, trained
        # jointly. This is what makes dynamic-depth inference possible later.
        self.exit_heads = nn.ModuleList(nn.Linear(d_model, vocab, bias=False)
                                        for _ in range(n_layers))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, collect_exits: bool = False):
        B, T = idx.shape
        x = self.embed(idx) + self.pos(torch.arange(T, device=idx.device))
        aux_total = x.new_zeros(())
        exits = []
        for i, block in enumerate(self.blocks):
            x, aux = block(x)
            aux_total = aux_total + aux
            if collect_exits:
                exits.append(self.exit_heads[i](self.norm(x)))
        return self.head(self.norm(x)), aux_total, exits

    def routing_report(self) -> list[dict]:
        return [{"layer": i, **b.moe.trace.as_dict(), "offload": b.moe.offload_stats()}
                for i, b in enumerate(self.blocks) if b.moe is not None]

    def enable_offload(self, resident: int, device: torch.device) -> None:
        for b in self.blocks:
            if b.moe is not None:
                b.moe.enable_offload(resident, device)

    @torch.no_grad()
    def generate(self, prompt: bytes, n: int = 160, temperature: float = 0.8,
                 device: str = "cpu") -> str:
        idx = torch.tensor([list(prompt)], dtype=torch.long, device=device)
        for _ in range(n):
            window = idx[:, -self.max_len:]
            logits, _, _ = self(window)
            probs = F.softmax(logits[:, -1] / max(temperature, 1e-5), dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return bytes(idx[0].tolist()).decode("utf-8", errors="replace")


def param_report(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    expert = sum(p.numel() for n, p in model.named_parameters() if ".experts." in n)
    moe_layers = [b.moe for b in getattr(model, "blocks", []) if getattr(b, "moe", None)]
    k = moe_layers[0].top_k if moe_layers else 0
    e = moe_layers[0].n_experts if moe_layers else 1
    return {
        "total_params": total,
        "expert_params": expert,
        "dense_equivalent_params": total - expert + (expert * k // e if e else 0),
        "active_fraction": round(((total - expert) + expert * k / e) / total, 3) if total else 0,
        "n_experts": e, "top_k": k,
    }
