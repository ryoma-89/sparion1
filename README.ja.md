[English](README.md) | **日本語**

# Sparion1-1B-A200M — v0.1.0 Research Preview

> **研究用の技術プレビューです。実用的な LLM ではありません。**
> 文章の反復、誤った事実知識、低い論理・算術・コード生成能力という既知の問題があります（[既知の問題と制限事項](docs/ja/limitations.md)）。
> 指示追従・対話・安全性の調整は一切していない、事前学習途中のモデルです。

ランダム初期化からゼロで事前学習した、日本語・英語を目指す**低活性 Sparse MoE（Mixture of Experts）言語モデル**の研究プロジェクトです。
目的は「総パラメータは大きく、1 トークンあたりの計算は小さい」MoE のアーキテクチャ・学習効率・CPU 推論効率を、
単一のコンシューマー GPU とデスクトップ CPU で実測し検証することです。

名称の `1B-A200M` は総パラメータ約 1B・活性パラメータ約 200M を表します。

## 特徴（v0.1.0 公開チェックポイント = 1.0B トークン学習時点）

| 項目 | 値 | 条件・対象 |
|---|---|---|
| 総パラメータ | **約 1.03B**（1,031,242,752） | `model/config.py:count_params` による解析値（埋め込み共有を 1 回で計上） |
| 活性パラメータ | **約 200M**（200,770,560, うち埋め込み 32.8M） | 1 トークンが通る重み = 埋め込み + attention + norm + router + 共有 expert + 選ばれた 1 expert |
| MoE 方式 | **Top-1** routing（12 expert）+ 常時活性の共有 expert 1 個 | 全 16 層が MoE 層 |
| 学習 | **RTX 5070 Ti（16GB）1 枚でゼロから事前学習** | Windows 11, PyTorch 2.14.1+cu130, bf16, 8bit AdamW, 勾配チェックポイント |
| 学習速度 | **約 21K tok/s**（中央値 21.3K, p10–p90: 19.1K–21.8K） | 同上, seq 2048, 1 step = 131,072 トークン, step 21–7630 のログの値 |
| CPU 生成速度 | **最大 340 tok/s**（Q5_K_M） | llama.cpp `llama-bench` tg128（文脈 0 から 128 トークン生成）, Core Ultra 7 265KF, 12 スレッド, GPU 不使用 |
| 実行時メモリ | **最小 0.73GB**（Q4_K_M, `--no-repack`） | llama-server, 文脈 2048, 1,800 トークン入力 + 128 生成後の最大ワーキングセット（Windows） |
| llama.cpp | **本体を改造せずに動作** | 既存の DeepSeek-MoE（v1）形式に変換。トークン分割は組み込みの `gpt-4o` 方式でほぼ一致（後述） |
| 言語 | 日本語・英語を目指す | 学習データは日本語 50%・英語 50%（混合比） |

- **対象チェックポイント**: 学習 1,000,079,360 トークン（step 7630）時点。学習率は一定区間（WSD の減衰前）。
  開発中には 1.415B トークン（step 10794）まで学習したチェックポイントもありますが、**未評価のため公開対象外**です。混同しないでください。
- 性能値はすべて上記の 1 台の環境での実測です。**他のモデルとの同条件比較は行っていないため、優位性は主張しません。**

## 公開ファイル（1.0B トークン版）

モデルファイルは Hugging Face で公開しています: **[ryoma-89/Sparion1-1B-A200M](https://huggingface.co/ryoma-89/Sparion1-1B-A200M)**

| ファイル | 形式 | サイズ | 用途 |
|---|---|---|---|
| `Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf` | GGUF Q5_K_M | 0.75GB | **標準推奨**（精度と速度のバランス） |
| `Sparion1-1B-A200M-1.0Btok-Q4_K_M.gguf` | GGUF Q4_K_M | 0.65GB | **省メモリ**（`--no-repack` 推奨） |
| `Sparion1-1B-A200M-1.0Btok-Q6_K.gguf` | GGUF Q6_K | 0.87GB | |
| `Sparion1-1B-A200M-1.0Btok-Q8_0.gguf` | GGUF Q8_0 | 1.12GB | ほぼ無損失（F32 比 PPL +0.04%） |
| `Sparion1-1B-A200M-1.0Btok-F16.gguf` | GGUF F16 | 2.11GB | 量子化の元・検証用 |
| `model.safetensors` | PyTorch f32 | 4.12GB | 本リポジトリの PyTorch 実装・評価コード用 |
| `tokenizer.json`, `config.json`, `SHA256SUMS` | | | トークナイザー・設定・ハッシュ値 |

## クイックスタート（llama.cpp, CPU）

```bash
# llama.cpp をビルド（無改造）。Windows は scripts/build_llamacpp.ps1 も使えます
llama-completion -m Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf -no-cnv -p "富士山は" -n 64 --temp 0.7 --top-p 0.9 --top-k 0 --min-p 0
llama-server -m Sparion1-1B-A200M-1.0Btok-Q4_K_M.gguf --no-repack --host 127.0.0.1 -c 2048
```
文章補完専用のモデルです（チャットテンプレートはありません）。詳細は [llama.cpp での実行方法](docs/ja/llamacpp.md)。

## ドキュメント
- [Model Card](MODEL_CARD.ja.md)
- [アーキテクチャ解説](docs/ja/architecture.md)
- [学習データと学習条件・再現手順](docs/ja/training.md)
- [推論ベンチマーク](docs/ja/benchmarks.md)
- [評価結果](docs/ja/evaluation.md)
- [llama.cpp での実行方法](docs/ja/llamacpp.md)
- [研究ロードマップ](docs/ja/roadmap.md)
- [既知の問題と制限事項](docs/ja/limitations.md)
- [ライセンスとデータの帰属](docs/ja/licensing.md)
- [CHANGELOG](CHANGELOG.md)

## リポジトリ構成
```
model/         モデル定義（Transformer + Sparse MoE）, 損失
training/      学習ループ（train.py）と監視
data/          データ取得・クリーニング・トークン化・ローダー（manifest.yaml が台帳）
tokenizer/     トークナイザー学習コードと v1 トークナイザー
inference/     PyTorch 生成, GGUF 変換（export_gguf.py）, llama.cpp との照合, 補完デモページ
quantization/  PyTorch 側の疑似量子化
evaluation/    評価コードと固定プロンプト・評価セット定義
configs/       公開チェックポイントの学習設定
results/v0.1.0 公開チェックポイントの評価結果（JSON）と生成例
tests/         単体テスト（CPU で実行可）
```

## ライセンス
ソースコード・モデルの重み・トークナイザーは **Apache License 2.0** で公開します（[LICENSE](LICENSE)）。
学習データにはそれぞれのライセンス（FineWeb-Edu / FineWeb-2 は ODC-By 1.0、Wikipedia は CC BY-SA と GFDL）があります。帰属表示と注意事項は [NOTICE](NOTICE) と [ライセンスとデータの帰属](docs/ja/licensing.md) を参照してください。
