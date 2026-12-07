"""本モデルのトークナイザー（HF tokenizers, 独自の事前分割）と llama.cpp のトークン化の互換性（CPU のみ, llama.cpp 本体は無改造）。

llama.cpp は事前分割（pre-tokenizer）を GGUF の tokenizer.ggml.pre の名前で選ぶ組み込み実装のみ持ち、本モデルの正規表現
（\\p{Han}\\p{Hiragana} / \\p{Katakana} / \\p{Latin} 等の文字種別）をそのまま再現する種類は無い。
→ 既存の pre 種類ごとに、重みなし GGUF（export_gguf --vocab-only）と llama-tokenize で同じテキストを分割し比較する。

データ（既存の評価データのみ）: val の文書（fineweb2_ja / wiki_ja / fineweb_edu / wiki_en, 各 --n-docs 文書・先頭 --max-tok トークン）,
code（probe_v1 の code 問題 = 問題文 + 正解, needed_rep_v1 の code/json/table, gen_v1・showcase_v1 の code プロンプト）。
指標:
- doc_exact: 文書全体でトークン列が完全一致した割合
- token_agree: 本モデルのトークンのうち、llama.cpp 側に同じバイト区間のトークンがある割合（トークン単位の一致率）
- count_ratio: llama.cpp のトークン数 / 本モデルのトークン数
- （--nll）モデルへの影響: 同じテキストを 2 通りに分割し PyTorch（f32）で文字あたりのビット数（BPC）を比較
python -m evaluation.tokenizer_compat --pres default,qwen35,kimi-k2 [--nll default,<best>]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LLAMA_BIN = os.environ.get("LLAMA_CPP_BIN", "llama.cpp/build/bin")  # llama.cpp のビルド出力（bin）ディレクトリ
TOKENIZE = os.path.join(LLAMA_BIN, "llama-tokenize" + (".exe" if os.name == "nt" else ""))
VOCAB = os.environ.get("VOCAB_GGUF", "workdir/gguf/vocab/vocab_{pre}.gguf")  # export_gguf --vocab-only の出力


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def spans(ids, id2bytes):
    out, pos = [], 0
    for i in ids:
        ln = id2bytes[i]
        out.append((pos, pos + ln))
        pos += ln
    return out


def llama_ids(text, pre, tmpdir):
    p = os.path.join(tmpdir, "t.txt")
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    r = subprocess.run([TOKENIZE, "-m", VOCAB.format(pre=pre), "-f", p, "--ids", "--log-disable", "--no-escape"],
                       capture_output=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"llama-tokenize failed ({pre}): {r.stderr.decode(errors='replace')[-500:]}")
    line = [x for x in r.stdout.decode().strip().splitlines() if x.startswith("[")][-1]
    return json.loads(line)


def load_texts(tok, n_docs, max_tok):
    from data.loader import TokenSource
    import yaml
    td = yaml.safe_load(open("configs/moe_1b_main_top1.yaml", encoding="utf-8"))["data"]["tok_dir"]
    out = {}
    for name in ("fineweb2_ja", "wiki_ja", "fineweb_edu", "wiki_en"):
        arr = np.asarray(TokenSource(os.path.join(td, f"{name}.val.bin")).data)
        eos = np.nonzero(arr == 0)[0]
        docs = []
        for s, e in zip(eos[:-1], eos[1:]):
            ids = arr[s + 1:e].astype(np.int64).tolist()
            if len(ids) < 32:
                continue
            docs.append(tok.decode(ids[:max_tok]))
            if len(docs) >= n_docs:
                break
        out[name] = docs
    code = []
    for it in json.load(open("evaluation/prompts/probe_v1.json", encoding="utf-8"))["items"]:
        if it.get("cat") == "code":
            code.append(it["prompt"] + it["choices"][it["answer"]])
    for it in json.load(open("evaluation/prompts/needed_rep_v1.json", encoding="utf-8"))["items"]:
        if it["cat"] in ("code", "json", "table"):
            code.append(it["prompt"] + it["continuation"])
    for f in ("gen_v1", "showcase_v1"):
        for p in json.load(open(f"evaluation/prompts/{f}.json", encoding="utf-8"))["prompts"]:
            if p.get("cat") in ("code", "structured"):
                code.append(p["text"])
    out["code"] = code
    return out


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--pres", default="default")
    ap.add_argument("--n-docs", type=int, default=48)
    ap.add_argument("--max-tok", type=int, default=512)
    ap.add_argument("--nll", default="", help="BPC への影響を測る pre（カンマ区切り）")
    ap.add_argument("--ref", default="workdir/ckpt/m1b_top1_ckpt_1000M_f32.safetensors")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--out", default="experiments/results/tokenizer_compat_m1b_top1.json")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    bd = byte_decoder()
    vocab = tok.get_vocab()
    id2bytes = {i: len(bytes(bd[c] for c in t)) if all(c in bd for c in t) else len(t.encode()) for t, i in vocab.items()}
    texts = load_texts(tok, a.n_docs, a.max_tok)
    res = {"n_docs": {k: len(v) for k, v in texts.items()}, "max_tok": a.max_tok, "pres": {}, "examples": {}}
    cache = {}
    with tempfile.TemporaryDirectory() as td:
        for pre in a.pres.split(","):
            r = {}
            for cat, docs in texts.items():
                ex = agree = n_ours = n_ll = 0
                for j, t in enumerate(docs):
                    ours = tok.encode(t).ids
                    ll = llama_ids(t, pre, td)
                    cache[(pre, cat, j)] = ll
                    ex += int(ours == ll)
                    so = spans(ours, id2bytes)
                    sl = set(spans(ll, id2bytes))
                    agree += sum(s in sl for s in so)
                    n_ours += len(ours)
                    n_ll += len(ll)
                    if j == 0 and pre == a.pres.split(",")[0] and ours != ll:
                        k = next(i for i in range(min(len(ours), len(ll))) if ours[i] != ll[i]) if any(
                            x != y for x, y in zip(ours, ll)) else min(len(ours), len(ll))
                        res["examples"][cat] = {"ours": [tok.id_to_token(i) for i in ours[max(0, k - 3):k + 6]],
                                                "llama": [tok.id_to_token(i) for i in ll[max(0, k - 3):k + 6]]}
                r[cat] = {"doc_exact": round(ex / len(docs), 3), "token_agree": round(agree / n_ours, 4),
                          "count_ratio": round(n_ll / n_ours, 4), "n_tokens_ours": n_ours}
            res["pres"][pre] = r
            print(pre, json.dumps(r, ensure_ascii=False), flush=True)
    if a.nll:
        import torch

        from inference.generate import load_model
        torch.set_num_threads(a.threads)
        model, _ = load_model(a.ref, "cpu", torch.float32)

        def bits(ids):
            x = torch.tensor([[0] + ids])  # 文書の先頭として EOS(0) の後に置く（学習時の packing と同じ）
            with torch.no_grad():
                lp = model(x[:, :-1])[0].log_softmax(-1)
            return float(-lp.gather(1, x[0, 1:, None]).sum()) / math.log(2)

        res["bpc"] = {}
        for cat, docs in texts.items():
            nch = sum(len(t) for t in docs)
            row = {"ours": round(sum(bits(tok.encode(t).ids) for t in docs) / nch, 4)}
            for pre in a.nll.split(","):
                row[pre] = round(sum(bits(cache[(pre, cat, j)]) for j in range(len(docs))) / nch, 4)
            res["bpc"][cat] = row
            print("bpc", cat, row, flush=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
