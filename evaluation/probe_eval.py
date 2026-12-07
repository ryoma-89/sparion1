"""選択肢尤度プローブ（probe_v1: 基本的な知識・数学・論理・コード, 日英）。

各項目について「プロンプト + 選択肢」の選択肢部分の対数尤度を計算し、正解の尤度が最大なら正答とする。
- acc: 合計対数尤度で比較 / acc_norm: 文字数あたりの対数尤度で比較（長さの偏りを除く）
- margin: 正解 − 最良の誤答（合計対数尤度, nats）。正答率がチャンス付近でも学習の進み具合を連続値で追える
多肢選択（mc_eval）よりも短い補完形式で、小さいモデルでも差が出やすいことを狙う。開発用（final ではない）。

python -m evaluation.probe_eval --ckpt <ckpt> --tag m1b_top1 [--device cpu --threads 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def choice_logprob(model, tok, prompt: str, choice: str, device: str):
    import torch
    enc = tok.encode(prompt + choice)
    ids = enc.ids
    # 選択肢部分 = 文字オフセットがプロンプト長以上から始まるトークン（境界をまたぐトークンも含める）
    start = next((i for i, (s, e) in enumerate(enc.offsets) if e > len(prompt)), len(ids) - 1)
    start = max(1, start)
    x = torch.tensor([ids[:-1]], device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        logits = model(x)[0].float()
    lp = logits.log_softmax(-1)
    tgt = torch.tensor(ids[1:], device=device)
    tok_lp = lp.gather(1, tgt[:, None])[:, 0]
    return float(tok_lp[start - 1:].sum())


def main():
    import torch
    from tokenizers import Tokenizer

    from inference.generate import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--probes", default="evaluation/prompts/probe_v1.json")
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(a.tokenizer)
    model, ck = load_model(a.ckpt, a.device, torch.bfloat16 if a.device == "cuda" else torch.float32)
    model.eval()
    P = json.load(open(a.probes, encoding="utf-8"))
    rows = []
    groups = defaultdict(list)
    for it in P["items"]:
        lps = [choice_logprob(model, tok, it["prompt"], c, a.device) for c in it["choices"]]
        norm = [lp / max(1, len(c.strip())) for lp, c in zip(lps, it["choices"])]
        ans = it["answer"]
        wrong = max(lp for i, lp in enumerate(lps) if i != ans)
        r = {"cat": it["cat"], "lang": it["lang"], "prompt": it["prompt"], "lps": [round(v, 3) for v in lps],
             "correct": int(max(range(len(lps)), key=lambda i: lps[i]) == ans),
             "correct_norm": int(max(range(len(norm)), key=lambda i: norm[i]) == ans),
             "margin": round(lps[ans] - wrong, 3), "chance": 1 / len(lps)}
        rows.append(r)
        groups[f"{it['cat']}_{it['lang']}"].append(r)
        groups[it["cat"]].append(r)
        groups["all"].append(r)
    summ = {k: {"n": len(v), "acc": round(sum(r["correct"] for r in v) / len(v), 3),
                "acc_norm": round(sum(r["correct_norm"] for r in v) / len(v), 3),
                "chance": round(sum(r["chance"] for r in v) / len(v), 3),
                "margin_mean": round(sum(r["margin"] for r in v) / len(v), 3)} for k, v in sorted(groups.items())}
    res = {"ckpt": a.ckpt, "tag": a.tag, "step": ck.get("step"), "tokens": ck.get("tokens"),
           "probes": P["version"], "summary": summ, "items": rows}
    out = a.out or f"experiments/results/probe_v1_{a.tag}_{round((ck.get('tokens') or 0) / 1e6)}M.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    for k, v in summ.items():
        print(f"{k:16s} n={v['n']:2d} acc {v['acc']:.3f} norm {v['acc_norm']:.3f} chance {v['chance']:.3f} margin {v['margin_mean']:+.3f}")
    print("saved", out)


if __name__ == "__main__":
    main()
