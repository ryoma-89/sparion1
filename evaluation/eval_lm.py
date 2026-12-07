"""チェックポイントの言語モデル評価: source 別 loss / PPL / bits-per-byte + 固定プロンプト生成。

python -m evaluation.eval_lm --ckpt workdir/runs/dense_75m/ckpt_latest.pt [--split val|test] [--out result.json]
BPB はトークナイザー非依存の指標（他モデルとの比較用）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loader import fixed_eval_batches, load_meta  # noqa: E402
from inference.generate import generate, load_model  # noqa: E402

PROMPTS = [
    "日本の首都は",
    "人工知能の研究は、",
    "昔々、ある村に",
    "光合成とは、植物が",
    "The capital of France is",
    "In mathematics, a prime number is",
    "Once upon a time, there was a",
    "def fibonacci(n):",
]


@torch.no_grad()
def eval_sources(model, tok_dir, sources, split, seq_len, n_batches, bs, device="cuda"):
    meta = load_meta(tok_dir)
    res = {}
    for name in sources:
        try:
            batches = fixed_eval_batches(tok_dir, name, split, seq_len, n_batches, bs)
        except FileNotFoundError:
            continue
        tot = 0.0
        for x, y in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                tot += model(x.to(device), y.to(device)).item()
        l = tot / len(batches)
        bpt = meta.get(f"{name}.{split}", {}).get("bytes_per_token")
        res[name] = {"loss": round(l, 4), "ppl": round(math.exp(l), 2),
                     "bpb": round(l / math.log(2) / bpt, 4) if bpt else None}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", default=None)
    ap.add_argument("--n-batches", type=int, default=20)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--max-new", type=int, default=60)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    model, ck = load_model(a.ckpt, a.device, torch.float32)
    tok_dir = ck["config"]["data"]["tok_dir"]
    if a.sources:
        sources = a.sources.split(",")
    elif a.split == "test":
        sources = ["fineweb2_ja_test"]
    else:
        sources = list(ck["config"]["data"]["mix"].keys())
    split = "test" if a.split == "test" else a.split
    res = {"ckpt": a.ckpt, "step": ck["step"], "tokens": ck["tokens"],
           "lm": eval_sources(model, tok_dir, sources, split, a.seq, a.n_batches, a.bs, a.device)}
    tok = Tokenizer.from_file(a.tokenizer)
    if a.device == "cuda":
        model = model.to(torch.bfloat16)
    samples = []
    for p in PROMPTS:
        out, st = generate(model, tok.encode(p).ids, a.max_new, temperature=0.0)
        samples.append({"prompt": p, "greedy": tok.decode(out), "decode_tok_s": round(st["decode_tok_s"], 1)})
    res["samples"] = samples
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
