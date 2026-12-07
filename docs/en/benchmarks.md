# Inference benchmarks (v0.1.0, CPU only)

## Conditions (all tables)
| Item | Value |
|---|---|
| Target | GGUF converted from the 1.0B-token checkpoint (step 7630) |
| Engine | llama.cpp (ggml-org/llama.cpp, commit 845648f, **unmodified**), CPU build (`GGML_NATIVE=ON`, CUDA/Vulkan OFF) |
| CPU | Intel Core Ultra 7 265KF (8 P-cores + 12 E-cores = 20 threads, AVX2, no AVX-512) |
| Memory / OS | 96 GB / Windows 11 |
| GPU | not used |
| Speed method | `llama-bench`, mean of 3 runs. prefill = pp512 (512-token prompt), decode = tg128 (128 generated tokens), from empty context |

Results vary with power settings, background load and memory configuration even on the same CPU. **No comparison with other models has been made.**

## Summary by format
| Format | File | Max prefill (threads) | Max decode (threads) | Peak working set |
|---|---|---|---|---|
| F32 (reference, not released) | 4.23 GB | 2,347 tok/s (20) | 83 tok/s (8) | 4.18 GB |
| F16 | 2.11 GB | 2,709 (20) | 152 (16) | 2.14 GB |
| Q8_0 | 1.12 GB | 2,210 (20) | 246 (12) | 1.18 GB |
| Q6_K | 0.87 GB | 2,552 (20) | 300 (12) | 0.93 GB |
| **Q5_K_M (recommended)** | 0.75 GB | 2,662 (20) | **340 (12)** | 0.82 GB |
| **Q4_K_M (low memory)** | 0.65 GB | 2,643 (20) | 328 (16) | 1.22 GB / **0.73 GB with `--no-repack`** |

## Threads vs. speed (tok/s)
| Format | prefill at 1 / 4 / 8 / 12 / 16 / 20 threads | decode at 1 / 4 / 8 / 12 / 16 / 20 threads |
|---|---|---|
| F32 | 209 / 819 / 1528 / 1882 / 2221 / 2347 | 24 / 65 / 83 / 79 / 79 / 78 |
| F16 | 222 / 847 / 1601 / 2030 / 2462 / 2709 | 46 / 99 / 140 / 146 / 152 / 142 |
| Q8_0 | 233 / 867 / 1611 / 1640 / 2039 / 2210 | 76 / 172 / 239 / 246 / 238 / 218 |
| Q6_K | 335 / 1134 / 2128 / 2150 / 2526 / 2552 | 88 / 221 / 294 / 300 / 297 / 268 |
| Q5_K_M | 339 / 1236 / 2124 / 2277 / 2634 / 2662 | 98 / 232 / 320 / 340 / 317 / 287 |
| Q4_K_M | 321 / 1167 / 2009 / 2009 / 2517 / 2643 | 83 / 199 / 293 / 313 / 328 / 308 |

- Decode saturates at 12–16 threads and slows slightly at 20 (memory-bandwidth bound; E-cores mixed in). Prefill keeps scaling to 20 threads.
- With Top-1 MoE, generating one token reads only the active weights (~200M parameters), which is why decode speed resembles that of a small model.

## Slowdown with context length (12–16 threads)
| Format | decode: context 0 → 1,920 tokens | prefill (pp128): context 0 → 1,920 |
|---|---|---|
| Q4_K_M | 304 → 224 tok/s | 2,323 → 1,343 tok/s |
| Q8_0 | 204 → 190 | — |
| F16 | 125 → 122 | — |

## Micro-batch (`-ub`, pp512, 16 threads)
ubatch 32 / 64 / 128 / 256 / 512 → Q4_K_M 1,591 / 1,836 / 2,181 / 2,425 / 2,518 tok/s. 512 (default) was fastest.

## Runtime memory (llama-server)
Conditions: context 2,048, 12 threads, 1 slot, peak process working set (Windows peak working set) after a 1,800-token prompt + 128 generated tokens.

| Format | Peak working set | Process-private | prefill / decode tok/s (context ~1,900) |
|---|---|---|---|
| F32 | 4.18 GB | 0.13 GB | 1,070 / 71 |
| F16 | 2.14 GB | 0.12 GB | 1,360 / 121 |
| Q8_0 | 1.18 GB | 0.12 GB | 1,281 / 188 |
| Q6_K | 0.93 GB | 0.12 GB | 1,681 / 214 |
| Q5_K_M | 0.82 GB | 0.12 GB | 1,776 / 229 |
| Q4_K_M | 1.22 GB | 0.61 GB | 1,693 / 223 |
| **Q4_K_M `--no-repack`** | **0.73 GB** | 0.12 GB | 1,786 / **241** |

- Weights are memory-mapped, so most of the working set is the file size. KV cache plus compute buffers are ~0.12 GB.
- By default Q4_K_M creates a repacked copy of the weights for AVX2 (0.49 GB). On this CPU at this model size, `--no-repack` uses less memory at equal or better speed.

## Accuracy change from quantization
Conditions: `llama-perplexity --kl-divergence`, F32 GGUF as the reference, text from the validation data, ja / en 49 chunks × 512 tokens each.
Tokenization is done by llama.cpp (`gpt-4o` pre-tokenizer, ≥ 99.98% agreement with training). KLD compares all formats on the same token sequence, so tokenizer differences are not mixed in.

| Format | PPL ratio ja / en | Mean KLD ja / en | 99th-pct KLD ja / en | Next-token top-1 agreement ja / en |
|---|---|---|---|---|
| F32 | 1 (PPL 48.67 / 27.68) | — | — | — |
| F16 | 1.0002 / 1.0001 | 0.00001 / 0.00003 | 0.0001 / 0.0001 | 99.95% / 99.95% |
| Q8_0 | 1.0004 / 1.0004 | 0.0005 / 0.0007 | 0.004 / 0.005 | 98.4% / 98.5% |
| Q6_K | 1.0018 / 1.0059 | 0.0032 / 0.0042 | 0.018 / 0.020 | 96.1% / 95.6% |
| Q5_K_M | 1.0022 / 1.0062 | 0.0041 / 0.0048 | 0.022 / 0.022 | 95.5% / 95.3% |
| Q4_K_M | 1.0054 / 1.0082 | 0.0078 / 0.0081 | 0.041 / 0.040 | 93.6% / 93.9% |

PPL is per token and must not be compared across different tokenizations.

## Cross-check against the PyTorch reference (token-id input)
Conditions: 18 gen_v1 prompts, 32 greedy tokens each; token ids passed to llama-server and compared with PyTorch (f32) (`inference/compare_llamacpp.py`).

| Format | Next-token top-1 agreement | Max top-10 probability diff | Identical 32-token sequences |
|---|---|---|---|
| F32 | **100%** | 0.0013 | **18/18** |
| F16 | 100% | 0.0048 | 18/18 |
| Q8_0 | 99.7% | 0.038 | 16/18 |
| Q6_K | 98.4% | 0.142 | 12/18 |
| Q5_K_M | 98.3% | 0.138 | 13/18 |
| Q4_K_M | 97.3% | 0.184 | 8/18 |

## Re-measuring
```bash
llama-bench -m Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf -p 512 -n 128 -t 1,4,8,12,16,20 -r 3 -o json
llama-perplexity -m <F32 or F16>.gguf -f ppl_ja.txt -c 512 --kl-divergence-base base_ja.kld
llama-perplexity -m Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf -f ppl_ja.txt -c 512 --kl-divergence-base base_ja.kld --kl-divergence
python -m inference.compare_llamacpp --gguf Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf --ref model.safetensors   # set LLAMA_CPP_BIN
```
Raw measurements: `results/v0.1.0/llamacpp/`, `results/v0.1.0/llamacpp_*.json`.
