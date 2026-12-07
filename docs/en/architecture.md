# Architecture (v0.1.0)

Implementation: `model/transformer.py`, `model/config.py`. Config: `configs/moe_1b_main_top1.yaml`.

## Overall
- Decoder-only Transformer, 16 layers, hidden size d = 1024, pre-norm (RMSNorm, eps 1e-5), no biases
- Attention: 16 heads, 4 KV heads (GQA, head dim 64), RoPE (θ = 10,000, half-split / NEOX style), context 2,048
- The FFN of all 16 layers is a sparse MoE layer
- Tied input/output embeddings, vocabulary 32,000
- Init: N(0, 0.02); residual output projections (attention out, FFN out) use 0.02/√(2L)

## MoE layer
| Element | Setting |
|---|---|
| Routed experts | 12, each SwiGLU (intermediate 1,536) |
| Selection | **Top-1**: float32 softmax over a router (Linear d→12); the single highest expert is used and its probability is the output weight |
| Shared expert | 1, always-on SwiGLU (intermediate 1,024) |
| Output | shared-expert output + selected-expert output × router probability |
| Auxiliary losses | Switch-style load-balancing loss (coef 0.01) + router z-loss (coef 0.001) |
| Token dropping | None (no capacity limit); grouped GEMM computes every token even under imbalance |

Per token, the FFN compute is "shared 1,024 + expert 1,536", about the same as a dense FFN with intermediate size 2,560,
while the total parameter count grows with the 12 experts.

## Parameter counts (analytic, `count_params`)
| Item | Value |
|---|---|
| Total parameters | 1,031,242,752 |
| Active parameters (weights a token passes through) | 200,770,560 |
| of which embedding | 32,768,000 |
| Active excluding embedding | 168,002,560 |
| Forward compute (matmuls only, per token) | 0.401 GFLOP (+ context-dependent attention, 32,768 × context FLOP) |

Definition: active = embedding + attention + norms + router + shared expert + the selected expert.
The output layer is tied to the embedding and is not double counted (its 2·V·d FLOPs are included in compute).

## Design decisions (summary)
- **MoE**: at equal active parameters (72M), equal data and equal tokens, a small MoE reached −0.10 validation loss and −0.11 held-out test loss vs. dense (1 seed).
  Dense was better for very short training.
- **Top-1**: compared at 100M tokens against a Top-2 variant with 24 experts × 768 (same total and active parameters; 1 seed, provisional).
  English loss was equal; Japanese loss was +0.03–0.05 worse for Top-1 (the gap was shrinking). Training was +9.7% faster at the same micro-batch,
  and at equal training time Top-1 had −0.044 lower loss. Top-1 also halves the expert weights read per token at inference, which favors CPU inference.
  Because the accuracy difference was small, Top-1 was chosen for inference efficiency.
- **Shared expert**: one always-on shared expert is used alongside Top-1 routing.
- These decisions come from small, single-seed comparisons and do not establish general superiority.

## Mapping to llama.cpp (GGUF export, `inference/export_gguf.py`)
The model maps onto llama.cpp's existing **DeepSeek-MoE (v1)** layout (`general.architecture = deepseek`). Differences are absorbed at conversion time:
- RoPE style (ours: NEOX half-split; DeepSeek: adjacent pairs) → q/k weight rows are permuted (identical outputs)
- Shared-expert width (1,024) is zero-padded to the expert width (1,536) (exactly identical outputs, slightly more compute)
- The tokenizer is written as gpt2-style BPE metadata with the built-in `gpt-4o` pre-tokenizer ([llamacpp.md](llamacpp.md))
Conversion correctness is confirmed by matching outputs between the F32 GGUF and PyTorch (top-1 100%, greedy 18/18).
