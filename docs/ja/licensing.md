# ライセンスとデータの帰属（v0.1.0）

> **決定（2026-12-08）: ソースコード・モデルの重み・トークナイザーは Apache License 2.0 で公開します**（[LICENSE](../../LICENSE)）。
> 学習データの帰属表示は [NOTICE](../../NOTICE) と下記に記載します。本ページは法的助言ではありません。

## 学習データ（2026-12-08 に各配布元のデータセットカードで確認）
| データ | 配布元 | ライセンス（カードの記載） | 主な条件 |
|---|---|---|---|
| FineWeb-Edu | HuggingFaceFW/fineweb-edu | ODC-By 1.0 | 帰属表示。利用は Common Crawl の利用規約にも従う |
| FineWeb-2（日本語） | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | 同上。個人情報を含む可能性があり、配布元が削除依頼フォームを用意 |
| Wikipedia（日本語・英語, 2023-11-01 版） | wikimedia/wikipedia | CC BY-SA 3.0 と GFDL（カードのメタデータ）。現在の Wikipedia 本文は CC BY-SA 4.0 | 帰属表示、**継承（share-alike）** |

- **Common Crawl 利用規約**（2024-03-07 版）: 適用法の遵守、プライバシー侵害・権利侵害・有害な用途の禁止などを定めています。
  モデルの学習や配布を一律に禁止する条項は見当たりませんでした。なお、クロールされた各ページには、それぞれの権利者の条件が付く場合があるとも記載されています。
- **ODC-By 1.0**: データベースから作られた成果物（Produced Work）を公開する場合、元のデータベースの帰属表示を求めています。
  → Model Card と NOTICE に FineWeb-Edu / FineWeb-2 の帰属を記載します。
- **CC BY-SA（Wikipedia）**: 学習済みの重みが、元の著作物の「翻案物」に当たるかどうかは、法的に確定していない論点です。
  当たると解釈した場合は、重みにも CC BY-SA 互換の条件が必要になります。
  一方で、Wikipedia を含むデータで学習したモデルを Apache-2.0 等で公開している例は多くあります（例: OLMo は Wikipedia を含む Dolma で学習し、Apache-2.0 で公開）。
- 日本の著作権法 30 条の 4 は、情報解析（機械学習）のための利用を一定の条件で認めています。ただし、生成物の配布やモデル配布の扱いは別の論点です。
- 本プロジェクトの評価用プロンプト（`evaluation/prompts/*.json`）は本プロジェクトで作成したもので、外部のベンチマークの問題は含みません。

## 第三者のソフトウェア
リポジトリに第三者のソースコードは同梱していません（依存ライブラリとして利用）。

| ソフトウェア | 用途 | ライセンス |
|---|---|---|
| llama.cpp / ggml, gguf-py | GGUF 変換・推論（別途取得） | MIT（Copyright (c) 2023-2026 The ggml authors） |
| PyTorch | 学習・推論 | BSD-3-Clause |
| Hugging Face tokenizers / safetensors / huggingface_hub | トークナイザー・重み形式・データ取得 | Apache-2.0 |
| bitsandbytes | 8bit AdamW | MIT |
| NumPy / psutil | 数値計算・監視 | BSD-3-Clause |
| PyYAML | 設定 | MIT |
| PyArrow | parquet の読み込み | Apache-2.0 |

- `inference/export_gguf.py` の RoPE 用の行の並べ替えは、llama.cpp の `convert_hf_to_gguf.py` の permute と同じ計算を独自に実装したものです（コードの複写ではありません）。
- 反復の自己強化の測定は Xu et al. (2022) "Learning to Break the Loop" の方法を参考にした独自実装です。

## 決定前に検討した候補
### ソースコード
| 候補 | 長所 | 短所 |
|---|---|---|
| **Apache-2.0（推奨）** | 特許条項があり、ML のコードで一般的。依存ライブラリと両立 | NOTICE の維持が必要 |
| MIT | 最も簡潔 | 特許の明示的な許諾がない |

### モデルの重み・トークナイザー
| 候補 | 長所 | 短所・リスク |
|---|---|---|
| **A. Apache-2.0 + データの帰属表示**（Model Card / NOTICE） | 研究・再利用しやすい。類似の公開例が多い | 重みを Wikipedia の翻案物とみなす解釈を取った場合、CC BY-SA の継承条件と整合しないリスク |
| B. CC BY-SA 4.0 | Wikipedia の継承条件を最も保守的に満たす | 再利用（他ライセンスとの組み合わせ）を制約する。ソフトウェアに CC を使う形になる |
| C. 研究目的に限るライセンス（例: 非商用） | 研究プレビューの趣旨と合う | オープンソースの定義に当たらない。データ由来の制約ではないので必要性は低い |

- **決定: A — コード・重み・トークナイザーとも Apache-2.0、学習データの帰属表示を付ける。** 学習済みの重みへの CC BY-SA 継承条件の適用は、上記のとおり未確定の論点として残ります。
- いずれの場合も、Model Card に学習データの出典・ライセンス・帰属を記載し、FineWeb の削除依頼の窓口を案内します。

## 帰属表示（案）
本モデルは以下のデータで学習しました。
- FineWeb-Edu（HuggingFaceFW/fineweb-edu）, ODC-By 1.0, Common Crawl 利用規約に従う
- FineWeb-2（HuggingFaceFW/fineweb-2）, ODC-By 1.0, Common Crawl 利用規約に従う
- Wikipedia（wikimedia/wikipedia, 20231101.ja / 20231101.en）, CC BY-SA 3.0/4.0 および GFDL, Wikipedia の執筆者による
