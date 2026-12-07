"""必要な反復の評価（E-017）: 反復抑制学習が、構造的・正当な反復（JSON・コード・箇条書き・表・算術・固有名詞のコピー）まで壊していないか。

各項目の正解 continuation について:
- nll: 正解の平均 NLL（トークンあたり）
- nll_copy / nll_novel: 正解トークンのうち、それ以前（プロンプト + 正解の前方）に出た 4-gram を完成させる「コピー」トークンと、それ以外
  → 反復抑制で copy の NLL だけが大きく上がれば、必要な反復まで抑制している
- greedy_match: greedy 生成が正解の先頭何トークンと一致したか（割合）
arm 間の比較は CE 追加学習（対照群）との差で見る。

python -m evaluation.needed_rep_eval --ckpt workdir/runs/e17_ditto/ckpt_latest.pt --tag e17_ditto --threads 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def copy_flags(ids: list[int], start: int, n: int = 4) -> list[bool]:
    """ids[start:] の各トークンが、それ以前に出た n-gram を完成させるか。"""
    seen, flags = set(), []
    for t in range(len(ids)):
        g = tuple(ids[t - n + 1:t + 1]) if t >= n - 1 else None
        if t >= start:
            flags.append(g is not None and g in seen)
        if g is not None:
            seen.add(g)
    return flags


def score_item(model, tok, item, device):
    import torch

    from inference.generate import generate
    p = tok.encode(item["prompt"]).ids
    full = tok.encode(item["prompt"] + item["continuation"]).ids
    # 境界でトークンが結合する場合に備え、共通接頭辞までをプロンプトとする
    k = 0
    while k < min(len(p), len(full)) and p[k] == full[k]:
        k += 1
    k = max(1, k)
    x = torch.tensor([full], device=device)
    with torch.no_grad():
        lp = model(x[:, :-1])[0].float().log_softmax(-1)
    nll = -lp.gather(1, x[0, 1:, None])[:, 0].cpu().numpy()[k - 1:]
    cf = np.array(copy_flags(full, k))
    out, _ = generate(model, full[:k], max_new=len(full) - k, temperature=0.0, eos_id=0)
    ref = full[k:]
    m = 0
    while m < min(len(out), len(ref)) and out[m] == ref[m]:
        m += 1
    return {"id": item["id"], "cat": item["cat"], "lang": item["lang"], "n_tokens": len(ref),
            "nll": float(nll.mean()), "nll_copy": float(nll[cf].mean()) if cf.any() else None,
            "nll_novel": float(nll[~cf].mean()) if (~cf).any() else None, "n_copy": int(cf.sum()),
            "greedy_match": m / len(ref), "greedy_text": tok.decode(out)}


def main():
    import torch
    from tokenizers import Tokenizer

    from inference.generate import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--set", default="evaluation/prompts/needed_rep_v1.json")
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(a.tokenizer)
    model, ck = load_model(a.ckpt, a.device, torch.float32 if a.device == "cpu" else torch.bfloat16)
    S = json.load(open(a.set, encoding="utf-8"))
    rows = [score_item(model, tok, it, a.device) for it in S["items"]]

    def agg(rs):
        def m(k):
            v = [r[k] for r in rs if r[k] is not None]
            return round(float(np.mean(v)), 4) if v else None
        return {"n": len(rs), "nll": m("nll"), "nll_copy": m("nll_copy"), "nll_novel": m("nll_novel"),
                "greedy_match": m("greedy_match")}
    summary = {"all": agg(rows)}
    for c in sorted({r["cat"] for r in rows}):
        summary[c] = agg([r for r in rows if r["cat"] == c])
    for lg in ("ja", "en"):
        summary["lang_" + lg] = agg([r for r in rows if r["lang"] == lg])
    for k, v in summary.items():
        print(f"{k:12s} {v}", flush=True)
    res = {"ckpt": a.ckpt, "tag": a.tag, "tokens": ck.get("tokens"), "set": S["version"], "summary": summary, "items": rows}
    out = a.out or f"experiments/results/needed_rep_{a.tag}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", out)


if __name__ == "__main__":
    main()
