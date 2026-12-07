"""固定プロンプトによる生成記録（事前学習モデルの定性的評価）。

同じプロンプト・同じ設定（貪欲 + 固定 seed のサンプリング）で、チェックポイントごとの生成を保存し、
学習トークン数（100M, 500M, 1B, 5B, ...）の間で比較できるようにする。
python -m evaluation.gen_suite --ckpt workdir/runs/m1b_top2/ckpt_763.pt --tag m1b_top2 --device cpu
出力: experiments/generations/<tag>_<tokens>M_<prompts版>.json と .md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SETTINGS = [
    {"name": "greedy", "temperature": 0.0, "top_p": 1.0, "seed": 0},
    {"name": "sample_t0.7", "temperature": 0.7, "top_p": 0.9, "seed": 1234},
]


def main():
    import torch
    from tokenizers import Tokenizer

    from inference.generate import generate, load_model
    from evaluation.gen_metrics import summarize, text_metrics
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompts", default="evaluation/prompts/gen_v1.json")
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--outdir", default="experiments/generations")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dtype = torch.float32 if a.device == "cpu" else torch.bfloat16
    tok = Tokenizer.from_file(a.tokenizer)
    model, ck = load_model(a.ckpt, a.device, dtype)
    P = json.load(open(a.prompts, encoding="utf-8"))
    tokens_m = round(ck.get("tokens", 0) / 1e6)
    res = {"ckpt": a.ckpt, "tag": a.tag, "step": ck.get("step"), "tokens": ck.get("tokens"),
           "prompts_version": P["version"], "settings": SETTINGS, "max_new": a.max_new, "device": a.device,
           "outputs": []}
    t0 = time.time()
    for p in P["prompts"]:
        ids = tok.encode(p["text"]).ids
        row = {"id": p["id"], "cat": p["cat"], "prompt": p["text"]}
        for s in SETTINGS:
            out, _ = generate(model, ids, max_new=a.max_new, temperature=s["temperature"], top_p=s["top_p"],
                              eos_id=0, seed=s["seed"])
            row[s["name"]] = tok.decode(out)
            row[s["name"] + "_metrics"] = text_metrics(tok, row[s["name"]], p["text"], p["cat"])
        res["outputs"].append(row)
    res["elapsed_s"] = time.time() - t0
    res["repetition_summary"] = summarize(res["outputs"], [s["name"] for s in SETTINGS])
    print("repetition", res["repetition_summary"])
    os.makedirs(a.outdir, exist_ok=True)
    base = os.path.join(a.outdir, f"{a.tag}_{tokens_m}M_{P['version']}")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(f"# 生成記録 {a.tag} / {tokens_m}M トークン（step {ck.get('step')}）/ {P['version']}\n\n")
        f.write("事前学習のみのモデル（指示学習なし）。プロンプトは文章補完形式。\n\n")
        for r in res["outputs"]:
            f.write(f"## {r['id']} ({r['cat']})\n**prompt:** `{r['prompt']!r}`\n\n")
            for s in SETTINGS:
                f.write(f"- {s['name']}: `{r[s['name']]!r}`\n")
            f.write("\n")
    print(f"saved {base}.json ({res['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
