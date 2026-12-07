# llama.cpp での実行方法（v0.1.0）

本モデルは **llama.cpp 本体を改造せずに** 動きます（既存の DeepSeek-MoE v1 形式に変換済み）。CPU のみで実行できます。
動作確認: llama.cpp コミット 845648f（Windows 11, CPU ビルド）。それ以外の版は未確認です。
GGUF のメタデータ `general.name` は開発時の内部名 `m1b_top1` です（評価したファイルと同一に保つため変更していません）。

## 1. llama.cpp のビルド
```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_NATIVE=ON
cmake --build build --config Release -j --target llama-completion llama-server llama-bench llama-perplexity llama-tokenize
```
Windows で Visual Studio 同梱の CMake を使う場合: `scripts/build_llamacpp.ps1 -Src <llama.cpp のパス>`（管理者権限不要）。

## 2. 文章の補完（推奨: `llama-completion`）
本モデルは**事前学習のみ**で、チャットテンプレートも指示追従もありません。プロンプトの続きを書く使い方をしてください。
最近の llama.cpp では `llama-cli` が対話モード専用になったため、文章補完には `llama-completion` を使います。

```bash
# 標準推奨: Q5_K_M
llama-completion -m Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf -no-cnv -t 12 \
  -p "雨の降る夜、古い喫茶店の扉を開けると、" -n 128 --temp 0.7 --top-p 0.9 --top-k 0 --min-p 0

# 省メモリ: Q4_K_M（--no-repack で実行時メモリ約 0.73GB）
llama-completion -m Sparion1-1B-A200M-1.0Btok-Q4_K_M.gguf --no-repack -no-cnv -t 12 \
  -p "The old lighthouse keeper looked out at the sea and" -n 128 --temp 0.7 --top-p 0.9 --top-k 0 --min-p 0
```

### 推奨する生成設定
| 設定 | 推奨値 | 理由 |
|---|---|---|
| temperature / top-p | 0.7 / 0.9 | 評価で使った設定。greedy（`--temp 0`）は 78% が反復ループに入る |
| 反復ペナルティ | 必要に応じて `--repeat-penalty 1.2`（既定 1.0） | 評価では greedy + 1.2 で反復ループ率 0.78 → 0.17。ただし正当な反復（表・コード）も抑えられる |
| スレッド数 | decode は P コア数前後（この評価環境では 12）、prefill は全スレッド | [benchmarks.md](benchmarks.md) |
| 文脈長 | 最大 2,048（`-c 2048`） | 学習時の系列長 |

## 3. サーバー（HTTP API）
```bash
llama-server -m Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf --host 127.0.0.1 --port 8080 -c 2048 -t 12
curl http://127.0.0.1:8080/completion -d '{"prompt": "The capital of France is", "n_predict": 64, "temperature": 0.7, "top_p": 0.9}'
```
- Windows のコマンドラインで日本語を直接 `curl -d` に書くと UTF-8 として送られず、エラーになることがあります。
  日本語のプロンプトは UTF-8 で保存した JSON ファイルを `curl -d @req.json` で送るか、下記の Python の例を使ってください。
- `--host 127.0.0.1` のままにしてください（外部に公開する想定はありません）。
- 文章補完用の簡単なページ: `llama-server ... --path inference/demo` を起動して `http://127.0.0.1:8080/` を開きます。
- llama-server 付属のチャット画面は、チャットテンプレートが無いため本モデルには適しません。

## 4. トークナイザーの互換性（重要）
llama.cpp はテキストの事前分割（pre-tokenizer）を、GGUF の `tokenizer.ggml.pre` の名前で選ぶ組み込み実装しか持ちません。
本モデルの事前分割（文字種別: 漢字+ひらがな / カタカナ / ラテン文字 などで分ける）と完全に同じものはないため、
組み込みの 12 種類を比較し、最も一致する **`gpt-4o`** を指定しています。

| データ（既存の評価データ） | トークン一致率 | トークン数の比 | BPC（llama.cpp の分割 / 学習時の分割） |
|---|---|---|---|
| 日本語 Web（fineweb2_ja, 48 文書） | 100% | 1.000 | 2.680 / 2.680 |
| 日本語 Wikipedia（48 文書） | 99.99% | 1.000 | 2.701 / 2.701 |
| 英語 Web（fineweb_edu, 48 文書） | 100% | 1.000 | 1.119 / 1.119 |
| 英語 Wikipedia（48 文書） | 99.98% | 1.0002 | 1.089 / 1.088 |
| コード・構造化テキスト（29 件） | 100% | 1.000 | 2.245 / 2.245 |

- 一致しない例（192 文書中 3 文書）: 漢字とカタカナの境目（学習時は「公式|サイト」と分けるが、gpt-4o は連結）、
  英単語の中の大文字・小文字の境目（O'Doherty, McCurdy など）。モデルの性能（BPC）への影響は 0.0004 以下です。
- 参考: `default` の分割を指定すると一致率は 81–98% に下がり、BPC は日本語・英語で 4–10%、コードで 15% 悪化しました。
  **GGUF を自分で変換する場合は必ず `--pre gpt-4o`（`inference/export_gguf.py` の既定値）を使ってください。**

### 学習時と厳密に同じトークン列で使う方法
`tokenizer.json`（Hugging Face tokenizers）でトークン ID 列を作り、llama-server の `prompt` に ID の配列として渡します。
F32 ではこの方法で PyTorch 実装と 100% 一致することを確認しています。
```python
from tokenizers import Tokenizer
import json, urllib.request
tok = Tokenizer.from_file("tokenizer.json")
ids = tok.encode("富士山は").ids
body = {"prompt": ids, "n_predict": 64, "temperature": 0.7, "top_p": 0.9, "return_tokens": True}
req = urllib.request.Request("http://127.0.0.1:8080/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
out = json.loads(urllib.request.urlopen(req).read())
print(tok.decode(ids + out["tokens"]))
```

### llama.cpp 本体での完全対応について
完全に一致させるには、llama.cpp に新しい pre の種類（文字種別で分割する専用関数, C++ で 200〜300 行程度とテスト）の追加が必要です。
現在の差は 0.02% 程度のトークンに限られ、性能への影響も小さいため、v0.1.0 では本体を改造せず、将来 upstream への提案を検討します。

## 5. GGUF への変換（自分で学習したチェックポイントから）
```bash
export GGUF_PY=<llama.cpp>/gguf-py        # または pip install gguf
python -m inference.export_gguf --ckpt model.safetensors --out model-f32.gguf --dtype f32   # 学習用チェックポイント（.pt）も可
llama-quantize model-f32.gguf model-Q5_K_M.gguf Q5_K_M
```
- 対応する構成: 共有 expert 1 個（幅 ≤ expert 幅）、Top-1（または norm_topk_prob なしの Top-k）、埋め込み共有。
- 変換の確認: `python -m inference.compare_llamacpp --gguf model-f32.gguf --ref <safetensors または ckpt>`（`LLAMA_CPP_BIN` に llama.cpp の bin を指定）。
