# Licensing and data attribution (v0.1.0)

> **Decided (2026-12-08): source code, model weights and tokenizer are released under the Apache License 2.0** ([LICENSE](../../LICENSE)).
> Training-data attribution is given in [NOTICE](../../NOTICE) and below. This page is not legal advice.

## Training data (checked against the dataset cards on 2026-12-08)
| Data | Source | License (as declared in the card) | Main conditions |
|---|---|---|---|
| FineWeb-Edu | HuggingFaceFW/fineweb-edu | ODC-By 1.0 | Attribution; use also subject to Common Crawl's Terms of Use |
| FineWeb-2 (Japanese) | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | Same; may contain PII, and the publisher provides a removal/opt-out form |
| Wikipedia (Japanese, English; 2023-11-01) | wikimedia/wikipedia | CC BY-SA 3.0 and GFDL (card metadata); current Wikipedia text is CC BY-SA 4.0 | Attribution, **share-alike** |

- **Common Crawl Terms of Use** (version of 2024-03-07): compliance with applicable law; no privacy invasion, rights infringement or harmful use, etc.
  We found no clause that categorically prohibits training or distributing models. It also notes that crawled content may be subject to its owners' own terms.
- **ODC-By 1.0**: publishing a Produced Work from the database requires attribution of the source database → FineWeb-Edu / FineWeb-2 are credited in the model card and NOTICE.
- **CC BY-SA (Wikipedia)**: whether trained weights are an adaptation of the source works is legally unsettled.
  If they are, the weights would need CC BY-SA-compatible terms. Many models trained on data including Wikipedia are released under Apache-2.0 or similar
  (e.g. OLMo, trained on Dolma which includes Wikipedia, is released under Apache-2.0).
- Article 30-4 of the Japanese Copyright Act permits use for information analysis (including machine learning) under certain conditions; distributing models or outputs is a separate question.
- The evaluation prompts in `evaluation/prompts/*.json` were written by this project and contain no items from external benchmarks.

## Third-party software
No third-party source code is vendored in this repository (used as dependencies).

| Software | Use | License |
|---|---|---|
| llama.cpp / ggml, gguf-py | GGUF conversion and inference (obtained separately) | MIT (Copyright (c) 2023-2026 The ggml authors) |
| PyTorch | Training and inference | BSD-3-Clause |
| Hugging Face tokenizers / safetensors / huggingface_hub | Tokenizer, weight format, data download | Apache-2.0 |
| bitsandbytes | 8-bit AdamW | MIT |
| NumPy / psutil | Numerics, monitoring | BSD-3-Clause |
| PyYAML | Configuration | MIT |
| PyArrow | Reading parquet | Apache-2.0 |

- The RoPE row permutation in `inference/export_gguf.py` independently implements the same computation as the permute in llama.cpp's `convert_hf_to_gguf.py` (not copied code).
- The self-reinforcement measurement is our own implementation inspired by Xu et al. (2022), "Learning to Break the Loop".

## License candidates considered before the decision
### Source code
| Candidate | Pros | Cons |
|---|---|---|
| **Apache-2.0 (recommended)** | Explicit patent grant; common for ML code; compatible with dependencies | NOTICE must be maintained |
| MIT | Simplest | No explicit patent grant |

### Model weights and tokenizer
| Candidate | Pros | Cons / risks |
|---|---|---|
| **A. Apache-2.0 + data attribution** (model card / NOTICE) | Easy research reuse; common practice | Risk of mismatch with CC BY-SA share-alike if weights are deemed an adaptation of Wikipedia |
| B. CC BY-SA 4.0 | Most conservative with respect to Wikipedia's share-alike | Restricts reuse/combination; uses a CC license for software artifacts |
| C. Research-only license (e.g. non-commercial) | Matches the research-preview intent | Not open source; not required by the data terms |

- **Decision: A — Apache-2.0 for code and for weights/tokenizer, with training-data attribution.** The open question about CC BY-SA share-alike for trained weights remains (see above).
- In all cases the model card lists data sources, licenses and attribution, and points to FineWeb's removal request process.

## Attribution (draft)
This model was trained on:
- FineWeb-Edu (HuggingFaceFW/fineweb-edu), ODC-By 1.0, subject to Common Crawl's Terms of Use
- FineWeb-2 (HuggingFaceFW/fineweb-2), ODC-By 1.0, subject to Common Crawl's Terms of Use
- Wikipedia (wikimedia/wikipedia, 20231101.ja / 20231101.en), CC BY-SA 3.0/4.0 and GFDL, by Wikipedia contributors
