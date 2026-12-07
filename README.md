**English** | [日本語](README.ja.md)

# Sparion1-1B-A200M — v0.1.0 Research Preview

> **This is a research preview, not a usable assistant or production LLM.**
> Known issues: repetitive generation, incorrect factual knowledge, and weak logic, arithmetic and code generation ([Known issues and limitations](docs/en/limitations.md)).
> It is a mid-training, pretrain-only checkpoint with no instruction tuning, chat format or safety tuning.

A research project on a **low-active-parameter sparse Mixture-of-Experts (MoE) language model** for Japanese and English, pretrained **from random initialization**.
The goal is to measure, on a single consumer GPU and a desktop CPU, how an MoE with many total parameters but little compute per token behaves in terms of architecture, training efficiency and CPU inference efficiency.

`1B-A200M` in the name stands for ~1B total and ~200M active parameters.

## Highlights (v0.1.0 released checkpoint = after 1.0B training tokens)

| Item | Value | Conditions / target |
|---|---|---|
| Total parameters | **~1.03B** (1,031,242,752) | Analytic count (`model/config.py:count_params`), tied embedding counted once |
| Active parameters | **~200M** (200,770,560, incl. 32.8M embedding) | Weights a token passes through: embedding + attention + norms + router + shared expert + the 1 selected expert |
| MoE type | **Top-1** routing over 12 experts + 1 always-on shared expert | All 16 layers are MoE layers |
| Training | **Pretrained from scratch on a single RTX 5070 Ti (16 GB)** | Windows 11, PyTorch 2.14.1+cu130, bf16, 8-bit AdamW, gradient checkpointing |
| Training throughput | **~21K tok/s** (median 21.3K, p10–p90 19.1K–21.8K) | Same setup, seq 2048, 131,072 tokens/step, logged values for steps 21–7630 |
| CPU generation speed | **up to 340 tok/s** (Q5_K_M) | llama.cpp `llama-bench` tg128 (128 tokens from empty context), Core Ultra 7 265KF, 12 threads, no GPU |
| Runtime memory | **as low as 0.73 GB** (Q4_K_M, `--no-repack`) | llama-server, context 2048, peak working set after 1,800 prompt + 128 generated tokens (Windows) |
| llama.cpp | **Runs on unmodified llama.cpp** | Converted to the existing DeepSeek-MoE (v1) layout; text tokenization via the built-in `gpt-4o` pre-tokenizer is near-identical (see below) |
| Languages | Aims at Japanese and English | Data mix 50% Japanese / 50% English |

- **Checkpoint**: 1,000,079,360 training tokens (step 7630), constant learning-rate phase (before WSD decay).
  A later development checkpoint trained to 1.415B tokens (step 10794) exists but is **unevaluated and not part of this release**. Do not confuse the two.
- All numbers are measurements on the single machine described above. **No same-condition comparison with other models has been made, so no superiority over other models is claimed.**

## Released files (1.0B-token checkpoint)

Model files are on Hugging Face: **[ryoma-89/Sparion1-1B-A200M](https://huggingface.co/ryoma-89/Sparion1-1B-A200M)**

| File | Format | Size | Purpose |
|---|---|---|---|
| `Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf` | GGUF Q5_K_M | 0.75 GB | **Recommended default** (balance of accuracy and speed) |
| `Sparion1-1B-A200M-1.0Btok-Q4_K_M.gguf` | GGUF Q4_K_M | 0.65 GB | **Low memory** (use `--no-repack`) |
| `Sparion1-1B-A200M-1.0Btok-Q6_K.gguf` | GGUF Q6_K | 0.87 GB | |
| `Sparion1-1B-A200M-1.0Btok-Q8_0.gguf` | GGUF Q8_0 | 1.12 GB | Near-lossless (PPL +0.04% vs F32) |
| `Sparion1-1B-A200M-1.0Btok-F16.gguf` | GGUF F16 | 2.11 GB | Source for quantization / verification |
| `model.safetensors` | PyTorch f32 | 4.12 GB | For this repository's PyTorch implementation and evaluation code |
| `tokenizer.json`, `config.json`, `SHA256SUMS` | | | Tokenizer, configuration, hashes |

## Quick start (llama.cpp, CPU)

```bash
# Build llama.cpp (unmodified). On Windows you can also use scripts/build_llamacpp.ps1
llama-completion -m Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf -no-cnv -p "The history of Japan" -n 64 --temp 0.7 --top-p 0.9 --top-k 0 --min-p 0
llama-server -m Sparion1-1B-A200M-1.0Btok-Q4_K_M.gguf --no-repack --host 127.0.0.1 -c 2048
```
This is a text-completion model only (no chat template). See [Running with llama.cpp](docs/en/llamacpp.md).

## Documentation
- [Model Card](MODEL_CARD.md)
- [Architecture](docs/en/architecture.md)
- [Training data, training setup and reproduction](docs/en/training.md)
- [Inference benchmarks](docs/en/benchmarks.md)
- [Evaluation results](docs/en/evaluation.md)
- [Running with llama.cpp](docs/en/llamacpp.md)
- [Research roadmap](docs/en/roadmap.md)
- [Known issues and limitations](docs/en/limitations.md)
- [Licensing and data attribution](docs/en/licensing.md)
- [CHANGELOG](CHANGELOG.md)

## Repository layout
```
model/         Model definition (Transformer + sparse MoE), loss
training/      Training loop (train.py) and monitoring
data/          Download, cleaning, tokenization, loader (manifest.yaml lists sources)
tokenizer/     Tokenizer training code and the v1 tokenizer
inference/     PyTorch generation, GGUF export (export_gguf.py), llama.cpp cross-check, completion demo page
quantization/  PyTorch fake quantization
evaluation/    Evaluation code, fixed prompts and eval-set definitions
configs/       Training config of the released checkpoint
results/v0.1.0 Evaluation results (JSON) and generation samples of the released checkpoint
tests/         Unit tests (run on CPU)
```
Code comments and docstrings are mostly in Japanese.

## License
Source code, model weights and tokenizer are released under the **Apache License 2.0** ([LICENSE](LICENSE)).
The training data has its own licenses (ODC-By 1.0 for FineWeb-Edu / FineWeb-2, CC BY-SA and GFDL for Wikipedia); see [NOTICE](NOTICE) and
[Licensing and data attribution](docs/en/licensing.md) for attribution and caveats.
