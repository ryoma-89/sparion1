# 学習データと学習条件・再現手順（v0.1.0）

## 学習データ（データ版 v1-c1）
| 名前 | 取得元（Hugging Face） | 使用ファイル | 言語 | ライセンス | クリーニング後 | トークン数 |
|---|---|---|---|---|---|---|
| fineweb_edu | HuggingFaceFW/fineweb-edu | `sample/10BT/000_00000.parquet`, `001_00000.parquet` | en | ODC-By 1.0 + Common Crawl 利用規約 | 1.45M 文書 | 1.69B |
| fineweb2_ja | HuggingFaceFW/fineweb-2 | `data/jpn_Jpan/train/000_00000.parquet` | ja | ODC-By 1.0 + Common Crawl 利用規約 | 2.62M 文書 | 1.99B |
| wiki_ja | wikimedia/wikipedia | `20231101.ja/train-0000{0,1,2}-of-00015.parquet` | ja | CC BY-SA 3.0/4.0, GFDL | 264K 記事 | 0.50B |
| wiki_en | wikimedia/wikipedia | `20231101.en/train-0000{0,1}-of-00041.parquet` | en | CC BY-SA 3.0/4.0, GFDL | 305K 記事 | 0.35B |
| （テスト専用）fineweb2_ja_test | HuggingFaceFW/fineweb-2 | `data/jpn_Jpan/test/000_00000.parquet` | ja | ODC-By 1.0 | 24K 文書 | 学習に不使用 |

- 台帳: `data/manifest.yaml`。合計約 4.53B トークン（train 分割）。
- 混合比（ソースを選ぶ確率）: fineweb_edu 0.35 / fineweb2_ja 0.35 / wiki_ja 0.15 / wiki_en 0.15。
- ローダーは混合比でソースを選び、そのソースのトークン列から 2,048 トークンの窓を一様な位置で取り出します（復元抽出）。
- 1.0B トークン時点の各ソースの消費量（期待値）と、何周分に当たるか: fineweb_edu 350M（0.21 周）、fineweb2_ja 350M（0.18 周）、
  wiki_ja 150M（0.30 周）、wiki_en 150M（0.43 周）。**データの繰り返しはほぼない段階**です。

### 前処理（`data/clean.py`, 版 c1）
1. Unicode NFC 正規化・改行の正規化
2. 品質フィルタ: 200 字未満・20 万字超の除外、重複行率 30% 超（5 行以上の文書）、記号率 30% 超、同一文字の 31 連続以上を除外
3. 言語判定（文字種の比率）: ja は日本語文字 30% 以上、en はラテン文字 60% 以上かつ日本語文字 5% 以下
4. 個人情報のマスク: メールアドレス → `[EMAIL]`、電話番号（日本・国際形式）→ `[PHONE]`、カード番号様の 16 桁 → `[NUMBER]`、IPv4 → `[IP]`
5. 完全重複の除去（正規化後テキストのハッシュ, 全ソース横断）
6. 分割: 文書ハッシュで決定的に val 0.5% / train。テストは fineweb-2 公式の test 分割（別ファイル）
- 近似重複除去（MinHash）は本プロジェクトでは未実施（FineWeb 系は配布元で実施済み）。
- マスクは正規表現による簡易なもので、住所・氏名などの個人情報を完全には除去できません。

### トークナイザー（`tokenizer/train_tokenizer.py`, v1）
- byte-level BPE、語彙 32,000（特殊トークン 32 個を含む）。上記 4 ソースから各 1 億文字を使って学習。
- 事前分割の正規表現で、数字は 1 桁ずつ、漢字+ひらがな、カタカナ、ラテン文字の単語、記号をそれぞれ分けます（`tokenizer/v1/meta.json`）。
- EOS = ID 0（`<|endoftext|>`）。文書は EOS で区切って連結し、BOS は使いません。
- チャット用の特殊トークン（`<|im_start|>` 等）は予約のみで、本チェックポイントでは学習していません。

## 学習条件
| 項目 | 値 |
|---|---|
| 系列長 | 2,048 |
| バッチ | 64 系列 = 131,072 トークン / step（勾配累積で固定。マイクロバッチ 4・2・3 を状況に応じて切り替え） |
| 学習率 | 1.5e-3、warmup 250 step、WSD スケジュールの一定区間（**本チェックポイントでは減衰なし**）、最小 LR 比 0.1（減衰時用） |
| オプティマイザ | 8bit AdamW（bitsandbytes） |
| 精度 | bf16 autocast、fp32 のマスター重み |
| その他 | 勾配チェックポイント、`torch.compile`、logits を保持しない分割 CE 損失 |
| 損失 | 次トークン交差エントロピー + 負荷分散損失 0.01 + router z-loss 0.001 |
| 学習量 | 1,000,079,360 トークン（step 7630） |
| 乱数シード | 0（データ窓の位置は seed・step から決定的に再現）|
| 再開 | 3 セッションに分けて学習（チェックポイントからの再開, オプティマイザ状態・データ位置を含む） |

`max_steps`（76,294 = 10B トークン相当）は WSD の一定区間を保つための計画上の長さで、実際の学習終了はトークン数で指定しています。

## 学習環境と実測
| 項目 | 値 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti 16GB × 1（Windows 11, WDDM, ドライバ設定・電力制限は既定のまま） |
| CPU / RAM | Intel Core Ultra 7 265KF / 96GB |
| ソフトウェア | Python 3.12, PyTorch 2.14.1+cu130, triton-windows 3.9, bitsandbytes 0.50.2 |
| 学習速度 | 中央値 21.3K tok/s（p10 19.1K, p90 21.8K; step 21–7630 の記録値）。後半（step 6000 以降, マイクロバッチ 3）の中央値 21.8K tok/s |
| GPU メモリ | PyTorch の予約メモリ最大 14.3GB（16GB の VRAM を超えると Windows が共有メモリへ退避して大幅に遅くなるため、14GB 前後に抑えて運用） |
| GPU 温度・電力 | 最高 67℃、電力の中央値 236W |
| 壁時計時間 | 3 セッション合計 約 13.4 時間（0 → 1.0B トークン） |

速度の注意: 学習中にデスクトップ側のアプリが VRAM を使うと速度が低下するため、一部区間はマイクロバッチ 2（約 17.5K tok/s）で学習しました。
「約 21K tok/s」はこの環境・この設定での実測値で、他の GPU・OS では異なります。

## 再現手順
Windows（PowerShell）で開発・検証しています。Linux でも動く想定ですが未確認です。
データとチェックポイントの保存先は環境変数 `MOE_DATA_ROOT`（既定はリポジトリ直下の `workdir/`）です。

```bash
pip install -r requirements.txt            # PyTorch は環境に合う CUDA 版を別途インストール
export MOE_DATA_ROOT=$PWD/workdir           # PowerShell: $env:MOE_DATA_ROOT="$PWD\workdir"

python -m data.download --set phase1        # 約 13GB（Hugging Face から, manifest.yaml のファイル）
python -m data.prepare clean --set phase1   # クリーニング → workdir/clean/c1
python -m tokenizer.train_tokenizer --out tokenizer/v1 --chars-per-source 100000000   # 公開版は同梱の tokenizer/v1 を使えば不要
python -m data.tokenize_corpus --tokenizer tokenizer/v1   # → workdir/tok/v1-c1（uint16 トークン列）
python -m training.train --config configs/moe_1b_main_top1.yaml train.stop_at_tokens=1000000000
#   中断後の再開: 同じコマンドに --resume。マイクロバッチは train.micro_batch=2 等（global_batch 64 は固定）
```

- 学習は乱数シードやデータ窓の位置まで同じでも、GPU の非決定的な演算により完全には一致しません。
- 評価・GGUF 変換の手順は [evaluation.md](evaluation.md)、[llamacpp.md](llamacpp.md) を参照してください。
