# results/v0.1.0

Evaluation outputs for the released 1.0B-token checkpoint (step 7630). / 公開チェックポイント（1.0B トークン, step 7630）の評価結果。

Internal names used in these files map to the released files as follows. / ファイル内の内部名と公開ファイルの対応:

| Internal name / 内部名 | Released file / 公開ファイル |
|---|---|
| `m1b_top1` ckpt_1000M, `m1b_top1_ckpt_1000M_f32.safetensors` | `model.safetensors` |
| `m1b_top1_1000M_f16.gguf` | `Sparion1-1B-A200M-1.0Btok-F16.gguf` |
| `m1b_top1_1000M_Q8_0.gguf` | `Sparion1-1B-A200M-1.0Btok-Q8_0.gguf` |
| `m1b_top1_1000M_Q6_K.gguf` | `Sparion1-1B-A200M-1.0Btok-Q6_K.gguf` |
| `m1b_top1_1000M_Q5_K_M.gguf` | `Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf` |
| `m1b_top1_1000M_Q4_K_M.gguf` | `Sparion1-1B-A200M-1.0Btok-Q4_K_M.gguf` |
| `m1b_top1_1000M_f32.gguf` | not released (reference for KLD) / 非公開（KLD の基準） |

The GGUF files are byte-identical to the evaluated files (same SHA-256). / GGUF は評価したファイルと同一です（SHA-256 一致）。
`workdir/` paths are placeholders for the local data directory. / `workdir/` はローカルのデータディレクトリを表します。

- `generations/`: raw generation samples (unfiltered model output; may contain wrong or inappropriate text). / 生成例（フィルタなしの出力。誤り・不適切な内容を含む可能性）
- `llamacpp/`: raw `llama-bench` JSON. / `llama-bench` の生データ
