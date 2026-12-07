# Training data, training setup and reproduction (v0.1.0)

## Training data (data version v1-c1)
| Name | Source (Hugging Face) | Files used | Lang | License | After cleaning | Tokens |
|---|---|---|---|---|---|---|
| fineweb_edu | HuggingFaceFW/fineweb-edu | `sample/10BT/000_00000.parquet`, `001_00000.parquet` | en | ODC-By 1.0 + Common Crawl ToU | 1.45M docs | 1.69B |
| fineweb2_ja | HuggingFaceFW/fineweb-2 | `data/jpn_Jpan/train/000_00000.parquet` | ja | ODC-By 1.0 + Common Crawl ToU | 2.62M docs | 1.99B |
| wiki_ja | wikimedia/wikipedia | `20231101.ja/train-0000{0,1,2}-of-00015.parquet` | ja | CC BY-SA 3.0/4.0, GFDL | 264K articles | 0.50B |
| wiki_en | wikimedia/wikipedia | `20231101.en/train-0000{0,1}-of-00041.parquet` | en | CC BY-SA 3.0/4.0, GFDL | 305K articles | 0.35B |
| (test only) fineweb2_ja_test | HuggingFaceFW/fineweb-2 | `data/jpn_Jpan/test/000_00000.parquet` | ja | ODC-By 1.0 | 24K docs | not trained on |

- Source list: `data/manifest.yaml`. ~4.53B tokens in total (train split).
- Mix (probability of picking a source): fineweb_edu 0.35 / fineweb2_ja 0.35 / wiki_ja 0.15 / wiki_en 0.15.
- The loader picks a source by mix weight and takes a 2,048-token window at a uniformly random offset (sampling with replacement).
- Expected consumption at 1.0B tokens and equivalent passes: fineweb_edu 350M (0.21 epochs), fineweb2_ja 350M (0.18), wiki_ja 150M (0.30), wiki_en 150M (0.43). **Almost no data repetition yet.**

### Preprocessing (`data/clean.py`, version c1)
1. Unicode NFC and newline normalization
2. Quality filters: drop docs < 200 or > 200,000 chars, duplicate-line ratio > 30% (docs with ≥ 5 lines), symbol ratio > 30%, 31+ repeats of one character
3. Language ID by script ratio: ja needs ≥ 30% Japanese characters; en needs ≥ 60% Latin and ≤ 5% Japanese characters
4. PII masking: e-mail → `[EMAIL]`, phone numbers (JP/international) → `[PHONE]`, card-like 16 digits → `[NUMBER]`, IPv4 → `[IP]`
5. Exact deduplication (hash of normalized text, across all sources)
6. Split: deterministic by document hash, val 0.5% / train; test is FineWeb-2's official test split (separate file)
- No near-duplicate (MinHash) removal by this project (FineWeb data is MinHash-deduplicated upstream).
- The masking is regex-based and does not remove names, addresses or other personal information completely.

### Tokenizer (`tokenizer/train_tokenizer.py`, v1)
- Byte-level BPE, vocabulary 32,000 (including 32 special tokens), trained on 100M characters from each of the 4 sources.
- The pre-tokenizer regex splits single digits, Kanji+Hiragana runs, Katakana runs, Latin-script words and symbols separately (`tokenizer/v1/meta.json`).
- EOS = id 0 (`<|endoftext|>`). Documents are concatenated with EOS separators; no BOS.
- Chat special tokens (`<|im_start|>` etc.) are reserved only and were not trained in this checkpoint.

## Training setup
| Item | Value |
|---|---|
| Sequence length | 2,048 |
| Batch | 64 sequences = 131,072 tokens/step (fixed via gradient accumulation; micro-batch 4, 2 or 3 depending on conditions) |
| Learning rate | 1.5e-3, 250 warmup steps, constant phase of a WSD schedule (**no decay at this checkpoint**), min LR ratio 0.1 (for decay) |
| Optimizer | 8-bit AdamW (bitsandbytes) |
| Precision | bf16 autocast, fp32 master weights |
| Other | Gradient checkpointing, `torch.compile`, chunked cross-entropy without materialized logits |
| Loss | Next-token cross-entropy + load balancing 0.01 + router z-loss 0.001 |
| Tokens | 1,000,079,360 (step 7630) |
| Random seed | 0 (data window offsets are reproducible from seed and step) |
| Resumption | Trained in 3 sessions (resumed from checkpoints incl. optimizer state and data position) |

`max_steps` (76,294 ≈ 10B tokens) is the planning length that keeps the WSD constant phase; actual stopping is set by token count.

## Hardware and measurements
| Item | Value |
|---|---|
| GPU | 1 × NVIDIA GeForce RTX 5070 Ti 16 GB (Windows 11, WDDM; default driver/power settings) |
| CPU / RAM | Intel Core Ultra 7 265KF / 96 GB |
| Software | Python 3.12, PyTorch 2.14.1+cu130, triton-windows 3.9, bitsandbytes 0.50.2 |
| Throughput | median 21.3K tok/s (p10 19.1K, p90 21.8K; logged values for steps 21–7630). Median 21.8K tok/s after step 6000 (micro-batch 3) |
| GPU memory | Max PyTorch reserved memory 14.3 GB (kept around 14 GB because Windows silently spills to shared memory above 16 GB VRAM, which is much slower) |
| GPU temperature / power | max 67 °C, median 236 W |
| Wall-clock | ~13.4 hours in total over 3 sessions (0 → 1.0B tokens) |

Note: desktop applications using VRAM slow training down, so some segments used micro-batch 2 (~17.5K tok/s).
"~21K tok/s" is a measurement in this environment with this setup; other GPUs/OSes will differ.

## Reproduction
Developed and verified on Windows (PowerShell). Linux should work but has not been verified.
Data and checkpoints go to `MOE_DATA_ROOT` (default: `workdir/` under the repository root).

```bash
pip install -r requirements.txt            # install a PyTorch build matching your CUDA separately
export MOE_DATA_ROOT=$PWD/workdir           # PowerShell: $env:MOE_DATA_ROOT="$PWD\workdir"

python -m data.download --set phase1        # ~13 GB from Hugging Face (files in manifest.yaml)
python -m data.prepare clean --set phase1   # cleaning → workdir/clean/c1
python -m tokenizer.train_tokenizer --out tokenizer/v1 --chars-per-source 100000000   # not needed if you use the bundled tokenizer/v1
python -m data.tokenize_corpus --tokenizer tokenizer/v1   # → workdir/tok/v1-c1 (uint16 token streams)
python -m training.train --config configs/moe_1b_main_top1.yaml train.stop_at_tokens=1000000000
#   resume after interruption: same command with --resume; change micro-batch with train.micro_batch=2 etc. (global batch 64 stays fixed)
```

- Even with the same seed and data windows, GPU non-determinism prevents bit-identical results.
- For evaluation and GGUF conversion see [evaluation.md](evaluation.md) and [llamacpp.md](llamacpp.md).
