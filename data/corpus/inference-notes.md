# Notes on LLM inference on small GPUs

## What is a KV cache?

The KV cache holds the key and value projections for every token you have already processed, one set per layer. Without it, each new token would re-read the whole prefix through attention, so decoding would be quadratic instead of linear. The bill comes due in memory: 2 x layers x kv_heads x head_dim x 2 bytes per token in fp16.

## Why is my GPU only 30 percent utilised during generation?

Because single-stream decode is memory bound, not compute bound. One token requires streaming every weight out of VRAM, and the arithmetic per byte read is tiny. The SM counter reads low because the shaders are idle waiting on memory. Either batch more requests or reduce the bytes you read per token by quantising.

## Should I use int4 or int8 for a 4 GB card?

NF4 with double quantisation, if you want headroom. It roughly quarters the weight footprint against fp16 and the quality loss on an instruct model is small. int8 sits in between and dequantises more cheaply, so it is the better pick if you already fit and want speed.

## How do I measure whether my serving stack is good?

Three numbers, not one. Time to first token tells you about prefill. Tokens per second during decode tells you about the memory path. Achieved tokens per second divided by bandwidth over bytes-per-token tells you how much of the card you are actually using, and that last one is the only one that says whether there is headroom left.

## What breaks first when context grows?

The KV cache. Weights are fixed, the cache is linear in sequence length, and at long context it overtakes them. On a 4 GB card that is what forces an out-of-memory error, so cache compression buys more context than weight quantisation does.

## Explain speculative decoding in one paragraph.

A cheap drafter proposes several tokens, and the real model verifies them in a single forward pass. Every accepted token was produced without its own weight read, so you amortise the memory traffic that dominates decode. Prompt lookup is the simplest drafter: copy n-grams from the prompt itself, which works unreasonably well for summarisation and code editing.