# アーキテクチャ解説（v0.1.0）

実装: `model/transformer.py`, `model/config.py`。設定: `configs/moe_1b_main_top1.yaml`。

## 全体構造
- Decoder-only Transformer、16 層、隠れ次元 d = 1024、pre-norm（RMSNorm, eps 1e-5）、バイアスなし
- Attention: 16 ヘッド、KV 4 ヘッド（GQA, ヘッド次元 64）、RoPE（θ = 10,000, 前半/後半ペア = NEOX 型）、文脈長 2,048
- 全 16 層の FFN が Sparse MoE 層
- 入出力埋め込みを共有（weight tying）、語彙 32,000
- 初期化: N(0, 0.02)、残差出力の射影（attention 出力・FFN 出力）は 0.02/√(2L)

## MoE 層
| 要素 | 設定 |
|---|---|
| routed expert | 12 個、各 SwiGLU（中間次元 1,536） |
| 選択 | **Top-1**: router（Linear d→12）の float32 softmax で最大の 1 個を選び、その確率をそのまま出力の重みにする |
| 共有 expert | 1 個、常時活性の SwiGLU（中間次元 1,024） |
| 出力 | 共有 expert の出力 + 選ばれた expert の出力 × router 確率 |
| 補助損失 | Switch 型の負荷分散損失（係数 0.01）+ router z-loss（係数 0.001） |
| トークンの破棄 | なし（capacity 制限なし）。grouped GEMM で不均衡でも全トークンを計算 |

1 トークンあたりの FFN 計算は「共有 1,024 + expert 1,536」で、dense FFN（中間 2,560 相当）とほぼ同じです。
一方、総パラメータは 12 個の expert 分だけ大きくなります。

## パラメータ数（解析値, `count_params`）
| 区分 | 値 |
|---|---|
| 総パラメータ | 1,031,242,752 |
| 活性パラメータ（1 トークンが通る重み） | 200,770,560 |
| うち埋め込み | 32,768,000 |
| 活性（埋め込み除く） | 168,002,560 |
| 前向き計算（行列積のみ, トークンあたり） | 0.401 GFLOP（+ attention の文脈長依存分 32,768 × 文脈長 FLOP） |

定義: 活性パラメータ = 埋め込み + attention + norm + router + 共有 expert + 選ばれた 1 expert。
出力層は埋め込みと共有なので二重に数えません（計算量には 2·V·d を含みます）。

## 設計判断の経緯（要約）
- **MoE を採用**: 同じ活性パラメータ（72M）・同じデータ・同じトークン数の小規模比較で、MoE は dense より検証損失 −0.10、独立テスト −0.11（1 seed）。
  短時間の学習では dense が有利でした。
- **Top-1 を採用**: 24 expert × 中間 768 の Top-2（総・活性パラメータは同一）と 100M トークンで比較（1 seed, 暫定）。
  英語の損失は同等、日本語は Top-1 が +0.03〜0.05 悪い（差は学習とともに縮小）。学習速度は +9.7%（同じマイクロバッチ）、
  同じ学習時間では Top-1 の損失が −0.044 低い。推論時に読み込む expert の重みが半分になるため CPU 推論で有利。
  精度差が小さいことから、推論効率を重視して Top-1 を選びました。
- **共有 expert**: 常時活性の共有 expert を 1 個置き、Top-1 の不安定さを緩和する構成としました。
- いずれも小規模・1 seed の比較に基づく判断で、一般的な優劣を主張するものではありません。

## llama.cpp への対応（GGUF 変換, `inference/export_gguf.py`）
llama.cpp に既にある **DeepSeek-MoE（v1）形式**（`general.architecture = deepseek`）でそのまま表現できます。差異は変換時に吸収します。
- RoPE の型の違い（本モデル NEOX 型 ↔ DeepSeek の隣接ペア型）→ q/k の重みの行を並べ替え（出力は同一）
- 共有 expert の幅（1,024）を expert 幅（1,536）までゼロで埋める（出力は厳密に同一、計算はわずかに増える）
- トークナイザーは gpt2 型 BPE のメタデータとして書き、事前分割は組み込みの `gpt-4o` を指定（[llamacpp.md](llamacpp.md)）
変換の正しさは、F32 の GGUF と PyTorch の出力が一致すること（top-1 100%, greedy 18/18）で確認しています。
