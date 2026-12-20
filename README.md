# SculptAttention for llama.cpp

A CUDA port of [SculptAttention](https://github.com/fsn007fsn007/sculptattention), a training-free sparse attention method, into llama.cpp. It speeds up **long-context prefill** for Muse-Glimmer-1.5-30B GGUF models. Off by default; one environment variable turns it on.

ExecuTorch version: [sculptattention-executorch](https://github.com/fsn007fsn007/sculptattention-executorch).

## Results

Muse-Glimmer-1.5-30B, `unsloth` **UD-IQ2_M** GGUF (11.4 GiB), single **RTX 4090 24 GB**, full GPU offload, f16 KV cache, flash attention on, `llama-bench`, one warm-up excluded.

| Prompt tokens | Dense (t/s) | SculptAttention (t/s) | Speed-up |
|---|---|---|---|
| 32,768 | 3,475 | 3,454 | 0.99x |
| 65,536 | 3,236 | 3,452 | 1.07x |
| 131,072 | 2,857 | 3,388 | 1.19x |
| 196,608 | 2,558 | 3,318 | 1.30x |
| 262,144 | 2,316 | 3,249 | **1.40x** |

With SculptAttention the prefill rate stays almost flat as context grows; dense keeps dropping.

At 128K, attention is about 25% of dense prefill time in llama.cpp (the rest is mostly matrix multiplies). SculptAttention cuts attention plus its selection overhead from 22.2 s to 9.0 s, so the end-to-end gain is bounded by that share.

**Correctness:** on 5 needle-retrieval prompts (25K to 98K tokens, greedy), output is identical to dense and correct in all 5. This is a small check, not a full quality evaluation; see the main repo for quality results of the method.

Raw outputs: [`results/`](results/).

## Use

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout a5377922fc65
git apply ../sculptattention-llama.cpp.patch
cmake -B build -DGGML_CUDA=ON
cmake --build build -j --target llama-server llama-cli llama-bench

LLAMA_SCULPT=1 ./build/bin/llama-server -m Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf -ngl 99 -fa on -c 262144
```

Requirements: CUDA backend, flash attention on, f16 KV cache, one sequence.

## How it works

- Applies only to the 13 global-attention layers; sliding-window layers and decode are unchanged.
- A new op (`GGML_OP_SCULPT_MASK`) selects, per KV head, a header segment, hot keys per segment, top-scoring pages (x = 0.06) and a local window, and writes the kept-key index lists consumed by llama.cpp's sparse flash-attention kernel (enabled here for head size 128).
- Segment summaries are cached across micro-batches.
- If a micro-batch would keep more than half of the cached keys (short contexts), it falls back to the normal dense kernel, so outputs below roughly 33K tokens are exactly dense.

Optional variables: `LLAMA_SCULPT_X` (default 0.06), `LLAMA_SCULPT_FORCE_SPARSE=1`, `LLAMA_SCULPT_DEBUG=1`.

## Limits

- Tested only on Muse-Glimmer-1.5-30B, IQ2_M, RTX 4090. Not tested on smaller GPUs or with CPU offload.
- CUDA only; other backends report the op as unsupported.
- SculptAttention speeds up reading the context; it does not shrink the KV cache.
- Like other sparse attention methods, hard multi-needle / multi-value retrieval is its weak spot.

## License

MIT, same as llama.cpp. SculptAttention: see the main repository.
