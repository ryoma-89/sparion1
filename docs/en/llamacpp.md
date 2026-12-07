# Running with llama.cpp (v0.1.0)

The model runs on **unmodified llama.cpp** (it is converted to the existing DeepSeek-MoE v1 layout) and works CPU-only.
Verified with llama.cpp commit 845648f (Windows 11, CPU build). Other versions are untested.
The GGUF metadata `general.name` is the internal development name `m1b_top1` (kept so the files stay identical to the evaluated ones).

## 1. Build llama.cpp
```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_NATIVE=ON
cmake --build build --config Release -j --target llama-completion llama-server llama-bench llama-perplexity llama-tokenize
```
On Windows with the CMake bundled with Visual Studio: `scripts/build_llamacpp.ps1 -Src <path to llama.cpp>` (no admin rights needed).

## 2. Text completion (recommended: `llama-completion`)
The model is **pretrain-only**: no chat template and no instruction following. Use it to continue a prompt.
In recent llama.cpp, `llama-cli` is conversation-only, so use `llama-completion` for plain completion.

```bash
# Recommended default: Q5_K_M
llama-completion -m Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf -no-cnv -t 12 \
  -p "The old lighthouse keeper looked out at the sea and" -n 128 --temp 0.7 --top-p 0.9 --top-k 0 --min-p 0

# Low memory: Q4_K_M (with --no-repack, ~0.73 GB at runtime)
llama-completion -m Sparion1-1B-A200M-1.0Btok-Q4_K_M.gguf --no-repack -no-cnv -t 12 \
  -p "雨の降る夜、古い喫茶店の扉を開けると、" -n 128 --temp 0.7 --top-p 0.9 --top-k 0 --min-p 0
```

### Recommended sampling
| Setting | Value | Why |
|---|---|---|
| temperature / top-p | 0.7 / 0.9 | Used in our evaluation; greedy (`--temp 0`) loops in 78% of generations |
| repetition penalty | `--repeat-penalty 1.2` if needed (default 1.0) | Greedy + 1.2 reduced the loop rate 0.78 → 0.17, but it also suppresses legitimate repetition (tables, code) |
| threads | decode: around the number of P-cores (12 was best here); prefill: all threads | [benchmarks.md](benchmarks.md) |
| context | up to 2,048 (`-c 2048`) | Training sequence length |

## 3. Server (HTTP API)
```bash
llama-server -m Sparion1-1B-A200M-1.0Btok-Q5_K_M.gguf --host 127.0.0.1 --port 8080 -c 2048 -t 12
curl http://127.0.0.1:8080/completion -d '{"prompt": "The capital of France is", "n_predict": 64, "temperature": 0.7, "top_p": 0.9}'
```
- On the Windows command line, non-ASCII text written directly in `curl -d` may not be sent as UTF-8; use a UTF-8 JSON file (`curl -d @req.json`) or the Python example below.
- Keep `--host 127.0.0.1` (exposing the server to a network is not intended).
- A minimal completion page: start `llama-server ... --path inference/demo` and open `http://127.0.0.1:8080/`.
- llama-server's built-in chat UI is not suitable because the model has no chat template.

## 4. Tokenizer compatibility (important)
llama.cpp only has built-in pre-tokenizers selected by name via `tokenizer.ggml.pre` in the GGUF.
None reproduces our pre-tokenizer exactly (it splits by script: Kanji+Hiragana / Katakana / Latin, etc.),
so we compared the 12 built-in candidates and use the closest, **`gpt-4o`**.

| Data (existing eval data) | Token agreement | Token-count ratio | BPC (llama.cpp split / training split) |
|---|---|---|---|
| Japanese web (fineweb2_ja, 48 docs) | 100% | 1.000 | 2.680 / 2.680 |
| Japanese Wikipedia (48 docs) | 99.99% | 1.000 | 2.701 / 2.701 |
| English web (fineweb_edu, 48 docs) | 100% | 1.000 | 1.119 / 1.119 |
| English Wikipedia (48 docs) | 99.98% | 1.0002 | 1.089 / 1.088 |
| Code / structured text (29 items) | 100% | 1.000 | 2.245 / 2.245 |

- Mismatches (3 of 192 documents): Kanji–Katakana boundaries (training splits 「公式|サイト」, gpt-4o merges them) and case changes inside English words (O'Doherty, McCurdy). Effect on BPC ≤ 0.0004.
- For reference, the `default` pre-tokenizer gave 81–98% agreement and 4–10% worse BPC for Japanese/English and 15% worse for code.
  **If you convert a GGUF yourself, always use `--pre gpt-4o` (the default of `inference/export_gguf.py`).**

### Exact training-time tokenization
Encode with `tokenizer.json` (Hugging Face tokenizers) and pass the token ids as an array in llama-server's `prompt`.
With F32 this matches the PyTorch implementation 100%.
```python
from tokenizers import Tokenizer
import json, urllib.request
tok = Tokenizer.from_file("tokenizer.json")
ids = tok.encode("The capital of France is").ids
body = {"prompt": ids, "n_predict": 64, "temperature": 0.7, "top_p": 0.9, "return_tokens": True}
req = urllib.request.Request("http://127.0.0.1:8080/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
out = json.loads(urllib.request.urlopen(req).read())
print(tok.decode(ids + out["tokens"]))
```

### Full support inside llama.cpp
Exact matching would require adding a new pre-tokenizer type to llama.cpp (a dedicated script-class splitter: roughly 200–300 lines of C++ plus tests).
Because the remaining difference affects ~0.02% of tokens with negligible effect on quality, v0.1.0 does not modify llama.cpp; an upstream proposal may follow.

## 5. Converting to GGUF (from your own checkpoint)
```bash
export GGUF_PY=<llama.cpp>/gguf-py        # or: pip install gguf
python -m inference.export_gguf --ckpt model.safetensors --out model-f32.gguf --dtype f32   # or a training checkpoint (.pt)
llama-quantize model-f32.gguf model-Q5_K_M.gguf Q5_K_M
```
- Supported configurations: 1 shared expert (width ≤ expert width), Top-1 (or Top-k without norm_topk_prob), tied embeddings.
- Verify a conversion: `python -m inference.compare_llamacpp --gguf model-f32.gguf --ref <safetensors or ckpt>` (set `LLAMA_CPP_BIN` to llama.cpp's bin directory).
