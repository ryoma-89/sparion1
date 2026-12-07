# 評価結果（v0.1.0, 1.0B トークン チェックポイント）

結果の JSON は `results/v0.1.0/`、生成文は `results/v0.1.0/generations/` にあります。
比較用に同じ学習の 250M・500M トークン時点の値も載せます（これらのチェックポイントは公開しません）。
**他のモデルとの同条件比較は行っていません。**

## 評価セット
| 名前 | 内容 | 用途 |
|---|---|---|
| dev_v1 | 4 ソースの val 分割（学習に不使用）から固定位置の窓 | 開発中の比較 |
| final_v1 | val 分割の dev_v1 と重ならない窓 + fineweb-2 公式 test 分割 | **最終確認用**。開発中は使わず、本チェックポイントで使用 |
| probe_v1 | 選択肢の対数尤度を比べる 68 問（知識・算数・論理・コード, 日英） | 能力の目安（項目が少なく誤差が大きい） |
| gen_v1 | 文章補完の固定プロンプト 18 個（日英の文章・知識・算数・コード・構造化） | 生成品質・反復の測定 |
| needed_rep_v1 | 正当な反復（コード・JSON・表など）24 項目 | 反復抑制による副作用の検出用 |

BPC（bits per character）= 文字あたりの交差エントロピー（ビット）。トークナイザーに依存しない比較のため文字単位にしています。

## 言語モデルとしての損失
| 指標 | 250M | 500M | **1.0B** |
|---|---|---|---|
| dev_v1 ja BPC | 3.116 | 2.896 | **2.746** |
| dev_v1 en BPC | 1.280 | 1.187 | **1.126** |
| final_v1 ja BPC（100M 時点 3.528） | — | — | **2.681** |
| final_v1 en BPC（100M 時点 1.427） | — | — | **1.096** |
| fineweb2_ja_test の損失（nat/トークン, 100M 時点 4.784） | — | — | **3.605** |

開発用セット（dev_v1）での改善は、独立データ（final_v1）でも同じ傾向で確認できました。

## 選択肢尤度プローブ（probe_v1, 68 問）
| | 250M | 500M | **1.0B** |
|---|---|---|---|
| 全体の正答率 | 0.41 | 0.47 | **0.41** |

- 500M → 1.0B で正誤が変わったのは 10 問（正 3, 誤 7）。正確 McNemar 検定 p = 0.34 で、**有意な差ではありません**。
- 分野別（500M → 1.0B）: 知識 0.54 → 0.58（正解選択肢の対数尤度の差の中央値 0.34 → 0.87 と改善）、論理 0.69 → 0.50、コードは対数尤度の差の中央値 −1.20 → −1.74 と悪化。
- 学習率が一定（減衰前）の区間のため、チェックポイント間のばらつきが大きいと考えています。論理・コードの変化は今後も継続して記録します。

## 生成と反復（gen_v1, 18 プロンプト × 128 トークン, PyTorch, CPU）
| 設定 | 反復ループ率 250M → 500M → **1.0B** | 備考 |
|---|---|---|
| greedy | 0.78 → 0.83 → **0.78** | 学習量では改善していない |
| temperature 0.7 / top-p 0.9 | 0.28 → 0.22 → **0.19**（ja 0.39 → 0.17 → **0.11**） | 改善 |
| greedy + 反復ペナルティ 1.2 | 0.28 → 0.39 → **0.17** | 反復開始は平均 41 トークン目 |

反復の発生と、発生後に抜け出せるかを分けて測定しています（`evaluation/loop_escape.py`, t0.7 / top-p 0.9, 250M → 500M → 1.0B）:
| 指標 | 値 |
|---|---|
| 反復が 1 回以上起きた生成の割合 | 0.67 → 0.67 → **0.50** |
| 最初の反復の開始位置（トークン, 平均） | 27 → 35 → **45** |
| 反復から自然に抜け出した割合 | 0.33 → 0.47 → **0.60** |
| 生成の終わりまで反復が続いた割合 | 0.56 → 0.44 → **0.22** |

- greedy での脱出率は 0 → 0 → 0.21（ja 0.31）。
- 人為的に同じ文を繰り返して与える「自己強化」テスト（Xu et al. 2022 の方法の簡易版）では、6 回繰り返した後に同じ文を続ける確率が
  ja/en 0.83/0.80 → 0.89/0.91 → **0.93/0.91** と学習とともに強まっています。これは自然な生成での脱出（改善）とは別の現象として記録しています。

## 生成例（本チェックポイント, 抜粋）
反復が始まる前の 1 文目は文法的に自然になってきていますが、内容は誤りが多いです。全文は `results/v0.1.0/generations/`。
| プロンプト | 生成（greedy, 冒頭） | 評価 |
|---|---|---|
| The capital of France is | the city of Paris. … the site of the famous Battle of the Bulge … | 1 文目は正しいが、続きは事実誤り |
| 日本の主な島:\n1. 本州\n2. | 四国\n3. 九州\n4. 熊本\n5. 熊本 … | 2–3 項目は正しく、その後に誤りと反復 |
| The largest planet in the solar system is | the Sun. The Sun is the largest planet … | 事実誤り |
| 12 + 35 = | 12.56 + 35 = 12.56 + 35 = … | 算術できない |
| def fibonacci(n): + docstring | `"""""""…` | コードを生成できない |

## 量子化耐性
- PyTorch の疑似量子化（重みのみ, 平均損失の増分）: int8 g128 **+0.0001**、int4 g128 **+0.041**（500M: +0.031）、int4 g64 +0.034、g32 +0.025。
- llama.cpp の GGUF 形式ごとの結果は [benchmarks.md](benchmarks.md)。

## 評価の実行
```bash
python -m evaluation.final_eval run --ckpt model.safetensors --tag mymodel --device cpu
python -m evaluation.dev_eval run --ckpt model.safetensors --tag mymodel --device cpu
python -m evaluation.probe_eval --ckpt model.safetensors --tag mymodel --device cpu
python -m evaluation.decode_study --ckpt model.safetensors --tag mymodel --device cpu --threads 8
python -m evaluation.loop_escape --files experiments/results/decode_study_mymodel_1000M.json --out experiments/results/loop_escape_mymodel.json
python -m evaluation.self_reinforce --ckpt model.safetensors --tag mymodel --threads 8
```
出力は `experiments/results/` に保存されます。dev_v1 / final_v1 は窓の位置を `evaluation/*_eval_v1.json` で固定しているため、同じ評価には同じデータ（v1-c1）が必要です。
