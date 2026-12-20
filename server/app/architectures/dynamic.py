"""Dynamic computation: spend layers and tokens only where they change the answer.

Three mechanisms, all measurable:

1. **Layer-wise confidence (logit lens).** Run the real model with hidden
   states, push each layer's state through the final norm and LM head, and see
   at which depth the prediction stops changing. On an instruct model a large
   share of tokens are decided well before the last layer, which is the
   empirical case for early exit.

2. **Adaptive stopping.** Generation that ends when the distribution collapses
   onto an end token rather than always burning the full budget.

3. **Early exit** on the custom MoE model, where the exit heads are trained, so
   depth can genuinely be skipped rather than only measured.

The safety angle the role asks about lives here too: dynamic compute is a
routing decision, and routing low-confidence generations to *more* computation
(or to a refusal) is the same machinery pointed the other way.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


@torch.no_grad()
def layer_confidence(text: str, max_tokens: int = 48) -> dict:
    """Logit lens over the loaded model. No training, no fine-tuning: this is
    pure measurement of where in the stack the answer settles."""
    from ..engine.loader import registry
    if not registry.ready():
        registry.load()
    tok, model = registry.tokenizer, registry.model

    prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                     tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt").to(model.device)

    t0 = time.perf_counter()
    out = model(**ids, output_hidden_states=True, use_cache=False)
    elapsed = time.perf_counter() - t0

    base = getattr(model, "model", model)
    norm = getattr(base, "norm", None) or getattr(base, "final_layernorm", None)
    head = model.get_output_embeddings()

    states = out.hidden_states                      # tuple: embeddings + L layers
    n_positions = min(ids["input_ids"].shape[-1], max_tokens)
    final = out.logits[0, -n_positions:].argmax(-1)

    layers = []
    for depth, h in enumerate(states[1:], start=1):
        h = h[0, -n_positions:]
        logits = head(norm(h) if norm is not None else h).float()
        probs = F.softmax(logits, dim=-1)
        top = probs.argmax(-1)
        conf = probs.max(-1).values
        entropy = -(probs.clamp_min(1e-9).log() * probs).sum(-1)
        layers.append({
            "layer": depth,
            "agreement": round(float((top == final).float().mean()), 4),
            "confidence": round(float(conf.mean()), 4),
            "entropy": round(float(entropy.mean()), 4),
        })

    # First depth at which 90% of positions already match the final answer.
    settle = next((l["layer"] for l in layers if l["agreement"] >= 0.90), len(layers))
    return {
        "prompt": text,
        "positions": n_positions,
        "n_layers": len(layers),
        "layers": layers,
        "settles_at": settle,
        "compute_saved_pct": round((1 - settle / len(layers)) * 100, 1) if layers else 0,
        "forward_ms": round(elapsed * 1000, 1),
        "model": registry.model_id,
    }


@torch.no_grad()
def adaptive_generate(prompt: str, max_new_tokens: int = 256,
                      entropy_floor: float = 0.35, patience: int = 6) -> dict:
    """Stop once the model has clearly finished, instead of running the budget.

    Measures tokens saved against the fixed-budget baseline, which is the only
    honest way to report an efficiency trick.
    """
    from ..engine.loader import registry
    if not registry.ready():
        registry.load()
    tok, model = registry.tokenizer, registry.model

    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    past, cur = DynamicCache(), ids["input_ids"]
    produced, calm, trace = [], 0, []

    t0 = time.perf_counter()
    for step in range(max_new_tokens):
        out = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        probs = F.softmax(out.logits[0, -1].float(), dim=-1)
        entropy = float(-(probs.clamp_min(1e-9).log() * probs).sum())
        nxt = int(probs.argmax())
        produced.append(nxt)
        trace.append(round(entropy, 3))

        if nxt in (tok.eos_token_id, tok.pad_token_id):
            break
        calm = calm + 1 if entropy < entropy_floor else 0
        if calm >= patience and tok.decode(produced).rstrip().endswith((".", "!", "?")):
            break
        cur = torch.tensor([[nxt]], device=model.device)

    elapsed = time.perf_counter() - t0
    return {
        "text": tok.decode(produced, skip_special_tokens=True),
        "tokens_used": len(produced),
        "budget": max_new_tokens,
        "tokens_saved": max_new_tokens - len(produced),
        "saved_pct": round((1 - len(produced) / max_new_tokens) * 100, 1),
        "seconds": round(elapsed, 3),
        "entropy_trace": trace[:256],
        "entropy_floor": entropy_floor,
    }


@torch.no_grad()
def early_exit_sample(model, prompt: bytes, n: int = 120, threshold: float = 0.85,
                      device: str = "cpu") -> dict:
    """Depth-adaptive decoding on the custom MoE model, using its trained exit
    heads. Each token leaves the stack as soon as an exit head is confident."""
    idx = torch.tensor([list(prompt)], dtype=torch.long, device=device)
    depths, layer_count = [], len(model.blocks)
    for _ in range(n):
        window = idx[:, -model.max_len:]
        x = model.embed(window) + model.pos(
            torch.arange(window.shape[1], device=device))
        chosen = None
        for depth, block in enumerate(model.blocks, start=1):
            x, _ = block(x)
            logits = model.exit_heads[depth - 1](model.norm(x))[:, -1]
            p = F.softmax(logits.float(), dim=-1)
            if float(p.max()) >= threshold or depth == layer_count:
                chosen, used = p, depth
                break
        depths.append(used)
        idx = torch.cat([idx, torch.multinomial(chosen, 1)], dim=1)
    return {
        "text": bytes(idx[0].tolist()).decode("utf-8", errors="replace"),
        "mean_depth": round(sum(depths) / len(depths), 2),
        "max_depth": layer_count,
        "compute_saved_pct": round((1 - sum(depths) / (len(depths) * layer_count)) * 100, 1),
        "threshold": threshold,
        "depth_histogram": [depths.count(d) for d in range(1, layer_count + 1)],
    }
