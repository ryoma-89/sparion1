# Research roadmap

This roadmap is a plan, not a commitment to timing or results.
**The production model's architecture and loss function will not change** (training continues with the same setup and the changes are measured).

## 1. Continued pretraining
- Continue with the same architecture, loss and data mix to **5B tokens**, then **10B tokens**.
- Keep the constant phase of the WSD schedule and create decayed (annealed) branch checkpoints for evaluation.
- At each milestone, run the same evaluations (dev_v1, probe_v1, gen_v1 repetition metrics, quantization, llama.cpp speed/memory) and compare with v0.1.0.

## 2. Data
- Monitor how often data is reused (English Wikipedia would reach ~4.3 passes at 10B tokens).
- Add data only after checking licenses and terms, following the existing plan (web text, refreshed Wikipedia, math and code candidates).

## 3. Repetition (separate experiments)
- Experiments comparing training-side methods (DITTO, unlikelihood training) **on a small model** are prepared.
- Decisions will weigh not only loop rates but text quality, legitimate repetition (tables, code), validation loss and knowledge/reasoning.
- Even if effective, these will not be merged into production training directly; they would be **fine-tuned from an independent checkpoint**.

## 4. Inference
- Re-measure llama.cpp CPU inference (speed, memory, quantization accuracy) at each milestone.
- Consider proposing exact tokenizer support (our pre-tokenizer) to upstream llama.cpp.

## 5. Publication
- Prepare a GitHub Pages introduction site (Japanese by default, switchable to English).
- Consider releasing further-trained checkpoints evaluated under the same conditions in later versions.
