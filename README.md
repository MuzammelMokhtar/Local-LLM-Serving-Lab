# Saturate

A serving lab for large language models on one consumer GPU.

Most inference demos print tokens. This one prints tokens **and the memory traffic that
produced them**: time to first token, decode throughput, what the KV cache cost, and how
close that throughput came to the memory bandwidth ceiling of the card it is running on.

Built and measured on a laptop with an Intel i5-11th gen and an RTX 3050 (4 GB).

---

## The idea it is built around

Single-stream LLM decoding is not compute bound. Producing one token requires reading
every weight, plus the whole KV cache, out of VRAM, and the arithmetic per byte read is
tiny. So the ceiling is:

```
tokens/s_max  =  memory_bandwidth / bytes_read_per_token
bytes_read_per_token  =  weight_bytes  +  kv_bytes_per_token × sequence_length
```

On an RTX 3050 Laptop (192 GB/s) with Qwen2.5-0.5B in fp16, that is roughly
192e9 / 1.0e9 ≈ 190 tok/s before the cache is counted. Measuring achieved throughput
against that number tells you whether an optimisation has headroom left. Throughput alone
does not. Every response in this project reports that ratio.

The second consequence: the KV cache, not the weights, is what runs you out of memory
first. Qwen2.5-0.5B costs **12,288 bytes per token** in fp16 (2 × 24 layers × 2 KV heads ×
64 head_dim × 2 bytes). At 32k context that is 393 MB on a 4 GB card. Which is why
`server/app/engine/kv_cache.py` exists.

## What is in it

| Area | What was built |
|---|---|
| KV cache | `QuantizedKVCache`: per-token, per-head symmetric int8 for keys and values with an fp16 residual window over recent tokens. ~1.9x smaller, positional indexing untouched, so no accuracy cliff. Implements `crop()` so speculative decoding can rewind it. |
| Roofline | Device detection -> bandwidth table -> bytes-per-token accounting -> saturation percentage, reported per request and per benchmark row. |
| Mixture of Experts | Top-k router written from scratch with the Switch load-balancing loss, capacity factor and token dropping, plus `ExpertOffloadCache`: cold experts held in **pinned** host memory and streamed over PCIe, LRU evicted. A byte-level MoE language model trains in about two minutes and shows the router balancing instead of collapsing. |
| Sparse attention | Five patterns (sliding, sliding+global, dilated, BigBird, dense) and a real banded kernel that walks query blocks and never allocates anything of size T x T. Measured against dense for time, peak memory **and output fidelity**. |
| Dynamic computation | A logit lens over every layer of the loaded model, showing the depth at which each prediction settles; entropy-driven adaptive stopping that reports tokens saved against the fixed budget; trained early-exit heads on the MoE model for genuine depth skipping. |
| Custom kernels | Three CUDA kernels (fused RMSNorm with warp-shuffle reduction, int8 KV dequantisation, MoE top-k routing with its histogram in one pass), a Triton path for the same RMSNorm, a PyTorch reference, and a dispatcher that verifies the fast paths against the reference before trusting them. Missing toolchain degrades to the reference instead of crashing. |
| Rust | `saturate-bench`: a tokio load generator that holds N SSE streams open at once and reports p50/p95/p99 time to first token, per-stream throughput and aggregate throughput. |
| Quality evals | Fourteen fixed tasks across facts, arithmetic, domain knowledge, instruction following and refusals, run at every precision next to held-out perplexity, so a speed win that costs accuracy is visible rather than assumed. |
| Quantisation | fp16 / int8 / NF4 int4 with double quantisation, switchable at runtime from the UI. |
| Speculative decoding | Prompt-lookup drafting: n-grams copied from the prompt, verified in one pass. |
| Benchmark harness | Runs the same prompt across a configuration matrix, isolates prefill from decode with explicit CUDA synchronisation, reports peak VRAM per row. |
| Fine-tuning | QLoRA trainer sized for 4 GB (NF4 base, gradient checkpointing, accumulation 8, paged 8-bit Adam) and **runtime adapter hot-swap** - attach a LoRA without reloading the base model. |
| Retrieval | Hybrid dense + BM25 with reciprocal rank fusion, sentence-aware chunking, PDF ingest, forced citations, per-passage dense and lexical scores exposed in the UI. |
| Agents | A ReAct loop tuned for a 0.5B model: one JSON object per step, JSON repair on malformed output, four tools. The calculator walks an AST rather than calling `eval`. |
| Multimodal | Image captioning, CLIP zero-shot scoring, Whisper transcription (int8 on CPU, deliberately, to leave VRAM for the LLM), browser speech synthesis for output. |
| Serving | FastAPI with SSE streaming, WebSocket telemetry, background jobs for anything that reloads a model, lifespan-managed registry, Prometheus metrics. |
| Deployment | Docker for API and web, Nginx with `proxy_buffering off` so streaming survives the reverse proxy, GitHub Actions running CPU-only unit tests. |

## Getting it running on Windows

**Prerequisites:** Python 3.10–3.12, Node.js 18+, an NVIDIA driver recent enough for
CUDA 12.1, and about 8 GB of disk for model weights.

```powershell
git clone <your-repo-url> saturate
cd saturate
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1   # ~10 minutes
powershell -ExecutionPolicy Bypass -File scripts\run.ps1
```

Then open **http://localhost:3001**. The API reference is at http://127.0.0.1:8001/docs.

The API starts listening immediately. On the very first run it downloads
Qwen2.5-0.5B-Instruct (~1 GB) in the background; the tag in the page header reads
*loading model* until it is ready, then switches to the model name. Nothing breaks if you
open the page early.

### If something goes wrong

| Symptom | Cause and fix |
|---|---|
| Header stays on *loading model* for a long time | First-run download. Watch the API window; it prints `model ready` when done. |
| Header turns red, *model failed to load* | Download failed (offline, or Hugging Face rate limit). Fix the connection and send any chat message; it retries. |
| `CUDA out of memory` | Something else is holding VRAM. Lab tab, **Release VRAM**, or close other GPU apps. Qwen2.5-1.5B only fits at int4. |
| Port 8001 or 3001 already in use | Close the old PowerShell windows, or `Get-Process python, node \| Stop-Process`. |
| `running scripts is disabled` | Always launch with `powershell -ExecutionPolicy Bypass -File ...` as shown above. |
| Kernels tab says *needs the CUDA Toolkit* | Expected without `nvcc`. The PyTorch reference runs instead; nothing else is affected. |
| Page loads but every panel is empty | The API is not up yet. Open http://127.0.0.1:8001/healthz; it should answer within a second of starting. |

<details>
<summary>Manual setup, if you prefer to see each step</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r server\requirements.txt
cd server; python -m uvicorn app.main:app --port 8001 --reload
```

In a second terminal:

```powershell
cd web; npm install; npm run dev
```
</details>

### Fine-tune and hot-swap an adapter

```powershell
cd server
..\.venv\Scripts\python.exe -m app.training.qlora --name lab-voice --epochs 3
```

Peak VRAM during training stays near 2.5 GB. The adapter lands in `data/adapters/lab-voice`
and appears in the Lab tab; attaching it does not reload the base model.

### Train the mixture of experts

```powershell
cd server
..\.venv\Scripts\python.exe -m app.architectures.train_moe --steps 1500 --experts 8 --top-k 2
```

Two minutes on an RTX 3050. Watch the router imbalance fall toward 1.0 while the loss
falls: that is the balancing loss doing its job. The Architectures tab picks the
checkpoint up automatically.

### Optional: custom CUDA kernels and the Rust load generator

Neither is required. The project runs end to end without them and reports which backend
answered.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-native.ps1
```

CUDA kernels need the CUDA Toolkit (`nvcc`) and Visual Studio Build Tools (`cl.exe`); run
that script from an **x64 Native Tools Command Prompt** so both are on PATH. The Rust tool
needs `cargo` from https://rustup.rs. Then, with the API running:

```powershell
.\rust\saturate-bench\target\release\saturate-bench.exe --concurrency 4 --requests 20
```

Run it at concurrency 1, 2, 4 and 8. Aggregate throughput flattens while per-stream
throughput falls: that is the queue, not the model, and it is the graph that shows you
understand single-GPU serving.

### Tests

```powershell
cd server; ..\.venv\Scripts\python.exe -m pytest -q
```

Twenty-six tests, no GPU and no model download needed.

Fifteen are unit tests: cache arithmetic against a hand calculation, quantisation
round-trip error, `crop()`, the roofline, the chunker, the tool sandbox, MoE token
conservation and the auxiliary-loss floor, banded attention against dense, banded
causality, and the kernel reference maths.

Eleven are integration tests, and they are the ones that matter when a dependency
updates. They build a tiny randomly-initialised Qwen2 and run it through the **real**
transformers `generate()`, the real streaming endpoints and the real FastAPI app: the int8
cache against the fp16 cache, token and stats events, the speculative fallback, a failed
model load reaching the client as an error event, the API answering while the model is
still loading, and every architecture endpoint.

## Layout

```
server/app/
  engine/         loader · kv_cache · generate · benchmark · profiler
  architectures/  moe · sparse_attention · dynamic · train_moe
  kernels/        csrc/saturate_kernels.cu · triton_kernels · reference · dispatcher
  evals/          quality suite across precisions
  rag/            chunking, hybrid retrieval, persistence
  agents/         ReAct loop and sandboxed tools
  multimodal/     lazy-loaded vision and speech
  routers/        chat · rag · agent · lab · mm · arch
  training/       QLoRA
rust/saturate-bench/   concurrent SSE load generator
web/
  app/            layout and page
  components/     Meters · Chat · Retrieval · Agent · Architectures · Kernels · Lab · Studio
  lib/api.ts      fetch helpers, the SSE reader, the job poller
```

## Things that were deliberate

- **Embeddings run on CPU.** MiniLM would take 90 MB of VRAM that the language model
  needs more. On an i5 it is fast enough that nothing is lost.
- **int8 KV is disabled when speculative decoding is on.** Assisted decoding rewinds the
  cache when a draft is rejected; rather than let two optimisations fight over the same
  structure, the server falls back and says so in the response.
- **Vision and speech models are evictable.** Three models do not fit in 4 GB alongside an
  LLM, so each loads on first use and `POST /api/mm/unload` drops them.
- **Colour in the interface means measurement.** Blue below 60%, violet to 85%, amber to
  95%, red above. Nothing decorative is saturated, so a hot meter is visible immediately.
- **`proxy_buffering off` in the Nginx config.** Without it, streaming silently stops
  streaming in production and the whole answer arrives at once.

## Known limits

Honest ones, because they are better raised than discovered:

- The bandwidth table covers common cards; an unlisted GPU falls back to a 200 GB/s
  estimate and the UI labels it as estimated.
- The int8 cache dequantises the full cache each step. That is the correct trade for
  memory-limited hardware but it costs throughput; the benchmark sweep shows exactly how
  much on your machine.
- Benchmarks are single-stream. Batched serving is a different regime and would need a
  paged allocator rather than this cache.
- Qwen2.5-1.5B in fp16 will not fit in 4 GB. Load it at int4.
- The MoE model is byte-level and trained on a tiny corpus. It demonstrates routing,
  balancing and early exit correctly; it is not a useful language model, and the README
  would be dishonest if it implied otherwise.
- Expert offloading mutates parameter devices in place, so it is an inference path only.
  Training always keeps experts resident.
- The banded attention window is block-granular, so a query sees at least `window` keys
  and sometimes up to `window + block`. That is how real block-sparse kernels work, and
  it is why no row can be fully masked.
- The CUDA extension is JIT-compiled only when you press **Build** on the Kernels tab (status
  checks never compile), needs `nvcc` and a host compiler, and takes one to three minutes.
  Without them the dispatcher uses PyTorch and says so; nothing silently degrades. The
  Python, API and frontend layers are exercised by the test suite; the `.cu` file itself
  was written and reviewed but could only be compiled on a machine with the CUDA Toolkit.
- Prompt-lookup speculative decoding in transformers 4.46 can overshoot `max_new_tokens`
  by up to the lookahead size. The response says so rather than hiding it.

MIT licensed.
