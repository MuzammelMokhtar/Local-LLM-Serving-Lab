"""Train the byte-level MoE language model.

    python -m app.architectures.train_moe --steps 1500 --experts 8 --top-k 2

Roughly two minutes on an RTX 3050. The point is not the samples it writes,
it is the three curves it prints: total loss falling, router imbalance falling
toward 1.0, and early-exit heads becoming usable. Those are what show the
mixture is routing rather than collapsing.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .moe import MoELanguageModel, param_report

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "moe"


def load_corpus() -> bytes:
    parts = []
    for p in sorted((ROOT / "data" / "corpus").glob("**/*")):
        if p.suffix.lower() in {".txt", ".md"}:
            parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    text = "\n\n".join(parts)
    if len(text) < 4000:      # repeat a tiny corpus so batches are well formed
        text = (text + "\n\n") * (4000 // max(len(text), 1) + 1)
    return text.encode("utf-8")


def batch(data: bytes, bs: int, seq: int, device: str):
    ix = torch.randint(0, len(data) - seq - 1, (bs,))
    x = torch.stack([torch.tensor(list(data[i:i + seq]), dtype=torch.long) for i in ix])
    y = torch.stack([torch.tensor(list(data[i + 1:i + seq + 1]), dtype=torch.long) for i in ix])
    return x.to(device), y.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--exit-weight", type=float, default=0.2)
    ap.add_argument("--offload-resident", type=int, default=0,
                    help="experts kept on the GPU; 0 keeps all of them resident")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_corpus()
    model = MoELanguageModel(d_model=args.d_model, n_layers=args.layers,
                             n_experts=args.experts, top_k=args.top_k,
                             max_len=args.seq).to(device)
    if args.offload_resident:
        model.enable_offload(args.offload_resident, torch.device(device))

    report = param_report(model)
    print(json.dumps(report, indent=2))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.steps, pct_start=0.1)

    history, t0 = [], time.perf_counter()
    for step in range(1, args.steps + 1):
        x, y = batch(data, args.batch, args.seq, device)
        logits, aux, exits = model(x, collect_exits=True)
        loss_lm = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        # Every exit head learns the same target, so shallow depths become
        # usable predictors instead of noise.
        loss_exit = sum(F.cross_entropy(e.reshape(-1, e.size(-1)), y.reshape(-1))
                        for e in exits) / len(exits)
        loss = loss_lm + aux + args.exit_weight * loss_exit

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0 or step == 1:
            routing = model.routing_report()
            imbalance = sum(r["imbalance"] for r in routing) / max(len(routing), 1)
            row = {"step": step, "loss": round(float(loss_lm), 4),
                   "exit_loss": round(float(loss_exit), 4),
                   "aux": round(float(aux), 4),
                   "perplexity": round(math.exp(min(float(loss_lm), 20)), 2),
                   "imbalance": round(imbalance, 3),
                   "seconds": round(time.perf_counter() - t0, 1)}
            history.append(row)
            print(f"step {step:5d}  loss {row['loss']:.4f}  ppl {row['perplexity']:8.2f}  "
                  f"exit {row['exit_loss']:.4f}  imbalance {row['imbalance']:.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "config": {"d_model": args.d_model, "n_layers": args.layers,
                           "n_experts": args.experts, "top_k": args.top_k,
                           "max_len": args.seq}}, OUT / "moe.pt")
    (OUT / "history.json").write_text(json.dumps(
        {"history": history, "params": report,
         "routing": model.routing_report()}, indent=2), encoding="utf-8")

    print("\nsample:\n" + model.generate(b"The KV cache ", n=200, device=device))
    if torch.cuda.is_available():
        print(f"\npeak VRAM: {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
