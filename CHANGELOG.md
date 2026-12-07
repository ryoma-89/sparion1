# Changelog

## v0.1.0 Research Preview — unreleased (prepared 2026-12-08)

First public research preview. / 初回の研究用技術プレビュー。

### Model / モデル
- 1.0B-token checkpoint (step 7630) of a 1.03B-total / 200M-active Top-1 sparse MoE, pretrained from random initialization on one RTX 5070 Ti.
  / ランダム初期化から RTX 5070 Ti 1 枚で事前学習した、総 1.03B・活性 200M の Top-1 Sparse MoE の 1.0B トークン時点のチェックポイント。
- GGUF: F16, Q8_0, Q6_K, Q5_K_M (recommended / 標準推奨), Q4_K_M (low-memory / 省メモリ); PyTorch `model.safetensors` (f32); `tokenizer.json`; `config.json`; `SHA256SUMS`.
- Not included / 含まないもの: the unevaluated 1.415B-token checkpoint (step 10794). / 未評価の 1.415B トークン版。

### Code / コード
- Model, training loop, data pipeline, tokenizer training, PyTorch inference, GGUF export for unmodified llama.cpp (DeepSeek-MoE v1 layout, `gpt-4o` pre-tokenizer), evaluation suite.
- `export_gguf.py` accepts the released `model.safetensors` in addition to training checkpoints.

### License / ライセンス
- Apache-2.0 for code, model weights and tokenizer, with training-data attribution in NOTICE. / コード・重み・トークナイザーは Apache-2.0。学習データの帰属は NOTICE に記載。

### Known issues / 既知の問題
- Repetitive generation (greedy loop rate 0.78), factual errors, weak logic/arithmetic/code. See `docs/en/limitations.md`.
