---
license: apache-2.0
language:
- ja
- en
tags:
- moe
- mixture-of-experts
- gguf
- llama.cpp
- research-preview
- pretrained-from-scratch
pipeline_tag: text-generation
datasets:
- HuggingFaceFW/fineweb-edu
- HuggingFaceFW/fineweb-2
- wikimedia/wikipedia
---

# Model Card: Sparion1-1B-A200M v0.1.0 (Research Preview, 1.0B-token checkpoint)

## Summary
| Item | Value |
|---|---|
| Type | Decoder-only Transformer, sparse MoE (Top-1 over 12 routed experts + 1 shared expert) |
| Parameters | 1,031,242,752 total (~1.03B) / 200,770,560 active (~200M, incl. 32.8M embedding) |
| Note on counts | The Hub may show ~1.06B for the GGUF files: GGUF stores the shared expert zero-padded from 1,024 to 1,536 for llama.cpp compatibility (outputs identical). The model's own parameter count is 1,031,242,752. |
| Training | Pretraining only, from random initialization (no instruction tuning, RLHF or safety tuning) |
| Training tokens | 1,000,079,360 (step 7630; 64 sequences × 2048 tokens per step) |
| LR state | Constant phase of a WSD schedule (1.5e-3); **intermediate checkpoint before decay/annealing** |
| Languages | Japanese and English (data mix 50% / 50%) |
| Context length | 2,048 tokens |
| Tokenizer | Byte-level BPE, 32,000 vocab, trained on the same ja/en corpus. EOS = id 0, no BOS |
| Version | v0.1.0 Research Preview |
| License | Apache-2.0 (code, weights, tokenizer). Training-data attribution: [licensing.md](https://github.com/ryoma-89/sparion1/blob/main/docs/en/licensing.md) |

**Important**: a development checkpoint trained to 1.415B tokens (step 10794) exists, but it is unevaluated and not included in this release.
All numbers in this card refer to the 1.0B-token checkpoint (step 7630).

## Intended use
- **Research, verification and education** on MoE architectures, small-scale pretraining, quantization and CPU inference
- A reference for running a custom architecture on llama.cpp

## Out-of-scope use (not recommended)
- Fact-finding, advice (medical, legal, financial, etc.) or decision making
- Integration into products or user-facing conversational systems
- Presenting generated text as human-written

## Known issues (stated openly)
- **Repetitive generation**: 78% of greedy generations fall into a repetition loop (gen_v1, 18 prompts × 128 tokens); 19% with temperature 0.7 / top-p 0.9.
- **Incorrect factual knowledge**: e.g. "The largest planet in the solar system is" → "the Sun"; 「富士山の高さは約」 (height of Mt. Fuji) → "100 meters"; cannot name Japan's capital (greedy outputs of this checkpoint).
- **Weak logic, arithmetic and code generation**: "12 + 35 =" → "12.56 + 35 = …"; a 3 + 4 apples word problem → "10"; repeats `"""` after a Python docstring.
- **No instruction following**: text completion only.
- May generate harmful, biased or personal content (web data; no output filtering).
Details: [Known issues and limitations](https://github.com/ryoma-89/sparion1/blob/main/docs/en/limitations.md)

## Training data
| Source | Lang | License | Mix | Tokens after cleaning (c1) |
|---|---|---|---|---|
| FineWeb-Edu (HuggingFaceFW/fineweb-edu, 2 files of sample/10BT) | en | ODC-By 1.0 + Common Crawl Terms of Use | 0.35 | 1.69B |
| FineWeb-2 (HuggingFaceFW/fineweb-2, 1 file of jpn_Jpan train) | ja | ODC-By 1.0 + Common Crawl Terms of Use | 0.35 | 1.99B |
| Japanese Wikipedia (wikimedia/wikipedia 20231101.ja, 3 files) | ja | CC BY-SA (3.0/4.0), GFDL | 0.15 | 0.50B |
| English Wikipedia (wikimedia/wikipedia 20231101.en, 2 files) | en | CC BY-SA (3.0/4.0), GFDL | 0.15 | 0.35B |

Preprocessing: NFC normalization, quality filters, script-based language identification, masking of e-mail addresses, phone numbers, card-like numbers and IPv4 addresses, exact deduplication across all sources.
Details: [Training data and setup](https://github.com/ryoma-89/sparion1/blob/main/docs/en/training.md)

## Evaluation (1.0B-token checkpoint)
| Metric | Value | Conditions |
|---|---|---|
| Validation BPC (bits per character) ja / en | 2.746 / 1.126 | dev_v1 (fixed windows from the held-out val split) |
| Held-out test BPC ja / en | 2.681 / 1.096 | final_v1 (not used during development; used once for this checkpoint) |
| Multiple-choice likelihood probe | 0.41 (28/68) | probe_v1: knowledge, arithmetic, logic, code, ja/en, 68 items; small, high variance |
| Greedy repetition-loop rate | 0.78 | gen_v1, 18 prompts × 128 tokens |
| Loop rate at t=0.7 / top-p 0.9 | 0.19 (ja 0.11) | same |
| llama.cpp F32 vs PyTorch | top-1 100%, 18/18 greedy 32-token sequences identical | token-id input, CPU |
| Quantization Q5_K_M / Q4_K_M | PPL ratio 1.002–1.006 / 1.005–1.008 | llama-perplexity vs F32, ja/en 49 × 512 tokens each |

Details and conditions: [Evaluation](https://github.com/ryoma-89/sparion1/blob/main/docs/en/evaluation.md), [Inference benchmarks](https://github.com/ryoma-89/sparion1/blob/main/docs/en/benchmarks.md)

## Inference
- Recommended: **Q5_K_M** (default), **Q4_K_M + `--no-repack`** (low memory, 0.73 GB at runtime), Q8_0 (near-lossless).
- Unmodified llama.cpp. With text input, the built-in `gpt-4o` pre-tokenizer matches the training tokenizer at
  99.99–100% (Japanese), 99.98–100% (English) and 100% (code) of tokens on our eval data. For exact training-time tokenization, encode with `tokenizer.json` and pass token ids.

## Training hardware and energy
- GPU: 1 × NVIDIA GeForce RTX 5070 Ti 16 GB (Windows 11, WDDM). Median GPU power during training 236 W, max temperature 67 °C.
- Wall-clock time of the training sessions up to 1.0B tokens: ~13.4 hours (sum of 3 sessions, excluding pauses between sessions).
- Estimated energy (GPU only, 236 W × 13.4 h): ~3.2 kWh. CPU and other components are not included.

## Citation
There is no paper. Please cite the repository URL and version (v0.1.0).

## Files
| File | Format | Notes |
|---|---|---|
| `Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf` | GGUF Q5_K_M (0.75 GB) | **Recommended default** |
| `Sparion1-1B-A200M-1.0Btok-Q4_K_M.gguf` | GGUF Q4_K_M (0.65 GB) | **Low memory**, run with `--no-repack` |
| `Sparion1-1B-A200M-1.0Btok-Q6_K.gguf` | GGUF Q6_K (0.87 GB) | |
| `Sparion1-1B-A200M-1.0Btok-Q8_0.gguf` | GGUF Q8_0 (1.12 GB) | Near-lossless |
| `Sparion1-1B-A200M-1.0Btok-F16.gguf` | GGUF F16 (2.11 GB) | |
| `model.safetensors` | PyTorch f32 (4.12 GB) | For the reference implementation in the GitHub repository |
| `tokenizer.json` / `config.json` / `SHA256SUMS` | | Tokenizer, config, SHA-256 hashes |

```bash
llama-completion -m Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf -no-cnv -p "The history of Japan" -n 128 --temp 0.7 --top-p 0.9 --top-k 0 --min-p 0
```
Code, documentation (English / 日本語) and evaluation results: https://github.com/ryoma-89/sparion1

## Training data attribution
- FineWeb-Edu (HuggingFaceFW/fineweb-edu), ODC-By 1.0, subject to Common Crawl's Terms of Use
- FineWeb-2 (HuggingFaceFW/fineweb-2), ODC-By 1.0, subject to Common Crawl's Terms of Use
- Wikipedia (wikimedia/wikipedia, 20231101.ja / 20231101.en), CC BY-SA 3.0/4.0 and GFDL, by Wikipedia contributors
