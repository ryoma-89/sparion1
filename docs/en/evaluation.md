# Evaluation results (v0.1.0, 1.0B-token checkpoint)

Result JSON files are in `results/v0.1.0/`, generations in `results/v0.1.0/generations/`.
For trend, values of the same run at 250M and 500M tokens are also shown (those checkpoints are not released).
**No same-condition comparison with other models has been made.**

## Evaluation sets
| Name | Content | Use |
|---|---|---|
| dev_v1 | Fixed windows from the val split of the 4 sources (not trained on) | Comparisons during development |
| final_v1 | Val windows disjoint from dev_v1 + FineWeb-2 official test split | **Final check only**; not used during development, used for this checkpoint |
| probe_v1 | 68 multiple-choice items scored by log-likelihood (knowledge, arithmetic, logic, code; ja/en) | Rough capability signal (small, high variance) |
| gen_v1 | 18 fixed completion prompts (ja/en prose, knowledge, arithmetic, code, structured) | Generation quality and repetition |
| needed_rep_v1 | 24 items of legitimate repetition (code, JSON, tables, ...) | Detecting side effects of anti-repetition methods |

BPC (bits per character) = cross-entropy per character in bits, used for tokenizer-independent comparison.

## Language-modeling loss
| Metric | 250M | 500M | **1.0B** |
|---|---|---|---|
| dev_v1 ja BPC | 3.116 | 2.896 | **2.746** |
| dev_v1 en BPC | 1.280 | 1.187 | **1.126** |
| final_v1 ja BPC (3.528 at 100M) | — | — | **2.681** |
| final_v1 en BPC (1.427 at 100M) | — | — | **1.096** |
| fineweb2_ja_test loss (nats/token; 4.784 at 100M) | — | — | **3.605** |

The improvement seen on the development set (dev_v1) is reproduced on held-out data (final_v1).

## Multiple-choice likelihood probe (probe_v1, 68 items)
| | 250M | 500M | **1.0B** |
|---|---|---|---|
| Overall accuracy | 0.41 | 0.47 | **0.41** |

- From 500M to 1.0B, 10 items changed (3 became correct, 7 became wrong); exact McNemar p = 0.34, **not significant**.
- By category (500M → 1.0B): knowledge 0.54 → 0.58 (median log-likelihood margin of the correct choice 0.34 → 0.87), logic 0.69 → 0.50, code margin median −1.20 → −1.74 (worse).
- The constant-LR phase (before decay) likely makes checkpoint-to-checkpoint variation large. Logic and code changes will continue to be tracked.

## Generation and repetition (gen_v1, 18 prompts × 128 tokens, PyTorch, CPU)
| Setting | Loop rate 250M → 500M → **1.0B** | Notes |
|---|---|---|
| greedy | 0.78 → 0.83 → **0.78** | No improvement with more training |
| temperature 0.7 / top-p 0.9 | 0.28 → 0.22 → **0.19** (ja 0.39 → 0.17 → **0.11**) | Improving |
| greedy + repetition penalty 1.2 | 0.28 → 0.39 → **0.17** | Loops start at token 41 on average |

Onset and escape are measured separately (`evaluation/loop_escape.py`, t0.7 / top-p 0.9, 250M → 500M → 1.0B):
| Metric | Value |
|---|---|
| Share of generations with at least one loop | 0.67 → 0.67 → **0.50** |
| Start of the first loop (tokens, mean) | 27 → 35 → **45** |
| Share of loops escaped naturally | 0.33 → 0.47 → **0.60** |
| Share still looping at the end of generation | 0.56 → 0.44 → **0.22** |

- Greedy escape rate: 0 → 0 → 0.21 (ja 0.31).
- In an artificial "self-reinforcement" test (simplified version of Xu et al. 2022), the probability of continuing a sentence after it was repeated 6 times
  rose from ja/en 0.83/0.80 → 0.89/0.91 → **0.93/0.91**. This is recorded as a separate phenomenon from natural escape (which improved).

## Generation samples (this checkpoint, excerpts)
The first sentence before a loop is becoming more grammatical, but content is often wrong. Full text: `results/v0.1.0/generations/`.
| Prompt | Greedy output (beginning) | Assessment |
|---|---|---|
| The capital of France is | the city of Paris. … the site of the famous Battle of the Bulge … | First sentence correct, then factual errors |
| 日本の主な島:\n1. 本州\n2. (main islands of Japan) | 四国\n3. 九州\n4. 熊本\n5. 熊本 … | 2–3 correct items, then errors and repetition |
| The largest planet in the solar system is | the Sun. The Sun is the largest planet … | Factual error |
| 12 + 35 = | 12.56 + 35 = 12.56 + 35 = … | Cannot do arithmetic |
| def fibonacci(n): + docstring | `"""""""…` | Cannot generate code |

## Quantization robustness
- PyTorch fake quantization (weights only, increase in mean loss): int8 g128 **+0.0001**, int4 g128 **+0.041** (500M: +0.031), int4 g64 +0.034, g32 +0.025.
- Per-format GGUF results with llama.cpp: [benchmarks.md](benchmarks.md).

## Running the evaluations
```bash
python -m evaluation.final_eval run --ckpt model.safetensors --tag mymodel --device cpu
python -m evaluation.dev_eval run --ckpt model.safetensors --tag mymodel --device cpu
python -m evaluation.probe_eval --ckpt model.safetensors --tag mymodel --device cpu
python -m evaluation.decode_study --ckpt model.safetensors --tag mymodel --device cpu --threads 8
python -m evaluation.loop_escape --files experiments/results/decode_study_mymodel_1000M.json --out experiments/results/loop_escape_mymodel.json
python -m evaluation.self_reinforce --ckpt model.safetensors --tag mymodel --threads 8
```
Outputs are written to `experiments/results/`. dev_v1 / final_v1 fix window positions in `evaluation/*_eval_v1.json`, so the same data (v1-c1) is required to reproduce them.
