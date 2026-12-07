# Known issues and limitations (v0.1.0)

v0.1.0 is a **research preview**. It is released with the following issues known.

## Generation quality
1. **Repetitive generation**: 78% of greedy generations fall into a repetition loop (repeating the same phrase or sentence); 19% even with temperature 0.7 / top-p 0.9.
   Greedy repetition did not improve from 250M to 1.0B training tokens, and the tendency to repeat a sentence that has already been repeated (self-reinforcement) grew stronger with training.
2. **Incorrect factual knowledge**: fluent-looking but wrong content (e.g. the largest planet is "the Sun"; Mt. Fuji is "about 100 meters" high). **Do not treat outputs as facts.**
3. **Weak logic, arithmetic and code generation**: it fails at one- and two-digit addition, simple word problems and short Python functions.
   Accuracy on the 68-item likelihood probe is 0.41; logic and code items are worse than at 500M tokens (not significant).
4. **Weak topical coherence**: drifts off topic within 2–3 sentences and invents names and dates.
5. **Structured text**: often fails to keep JSON, table or code structure.

## Usage limitations
- **No instruction following or chat** (pretraining only, no chat template). Questions are not answered in an answer format.
- **No safety tuning at all.** It may generate harmful, discriminatory, inaccurate or inappropriate text. There is no output filtering.
- Context length is 2,048 tokens.
- Almost no data in languages other than Japanese and English. Japanese quality is lower than English (higher per-character loss).

## Limitations from training and data
- This is a **mid-training checkpoint** (1.0B tokens, before learning-rate decay); it does not represent final performance.
- Evaluations come from a single run (one seed) and small eval sets; probe_v1 (68 items) and needed_rep_v1 (24 items) in particular have large variance.
- Training data is web text and Wikipedia, with the biases, errors and inappropriate content of web data.
  E-mail addresses, phone numbers, etc. were masked with regexes, but names and addresses were not removed. The model may reproduce parts of its training data.
- MoE load: training repeatedly warned that expert usage in layer 0 is imbalanced (max load 3.5–4.3× the uniform level). No effect on loss or speed was observed.

## Inference and compatibility
- With text input to llama.cpp, tokenization matches training at 99.98–100% (not exactly). For exact tokenization pass ids from `tokenizer.json` ([llamacpp.md](llamacpp.md)).
- Verified only with llama.cpp commit 845648f, Windows 11 and an x86-64 (AVX2) CPU. Other versions, OSes, ARM and GPU backends are untested.
- Lower-bit formats diverge more from F32 during generation (identical 32-token greedy sequences: F16 18/18, Q8_0 16/18, Q5_K_M 13/18, Q4_K_M 8/18).
- Performance numbers (training speed, inference speed, memory) come from a single machine and will differ elsewhere. **No comparison with other models has been made.**

## Reproducibility
- Only the 1.0B-token checkpoint is released. The unevaluated 1.415B-token development checkpoint is not included.
- GPU non-determinism means retraining with the same settings does not give bit-identical weights.
- The training code was developed on Windows + PyTorch 2.14 + CUDA 13 and is unverified elsewhere.
