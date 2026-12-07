"""コピー傾向の較正（反復生成の原因の切り分け, E-016）: 実テキストで「直前の n-gram が以前にも出ていた」位置について、
モデルがその続き（前回の続きと同じトークン）に与える確率と、実際にそのトークンが来る割合を比べる。

- emp_copy_rate: 実テキストで、前回の続きが実際に再現される割合
- model_copy_prob: モデルが前回の続きに与える平均確率
- overcopy = model_copy_prob / emp_copy_rate（> 1 ならモデルはコピーを過大評価 → 生成でループに入りやすい）
- 比較用に、文脈 n-gram が初出の位置での平均確率の基準も出す
dev_v1 の窓を使う（開発用）。
python -m evaluation.copy_bias --ckpt <ckpt> --tag m1b_top1 [--n 3] [--windows 8] [--threads 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def copy_positions(seq: np.ndarray, n: int):
    """位置 t（予測対象 seq[t]）で、直前の n-gram seq[t-n:t] が以前にも出現していたもの: (t, 前回の続きのトークン)。"""
    last = {}
    out = []
    for t in range(n, len(seq)):
        key = tuple(seq[t - n:t])
        if key in last:
            out.append((t, int(seq[last[key]])))
        last[key] = t
    return out


def main():
    import torch

    from data.loader import TokenSource
    from evaluation.dev_eval import MANIFEST
    from inference.generate import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    man = json.load(open(MANIFEST, encoding="utf-8"))
    model, ck = load_model(a.ckpt, a.device, torch.float32 if a.device == "cpu" else torch.bfloat16)
    res = {"ckpt": a.ckpt, "tag": a.tag, "tokens": ck.get("tokens"), "n": a.n, "sources": {}}
    for name, s in man["sources"].items():
        src = TokenSource(os.path.join(man["tok_dir"], f"{name}.{s['split']}.bin"))
        hit, pm, cnt, base_p = 0, 0.0, 0, []
        for o in s["offsets"][:a.windows]:
            seq = src.data[o:o + a.seq + 1].astype(np.int64)
            pos = copy_positions(seq, a.n)
            if not pos:
                continue
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(a.device == "cuda")):
                lg = model(torch.from_numpy(seq[:-1])[None].to(a.device))[0].float()
            pr = lg.softmax(-1).cpu().numpy()
            for t, x in pos:
                pm += pr[t - 1, x]
                hit += int(seq[t] == x)
                cnt += 1
            # 基準: 全位置で実際の次トークンに与える平均確率
            base_p.append(float(pr[np.arange(len(seq) - 1), seq[1:]].mean()))
        emp, mp = hit / max(cnt, 1), pm / max(cnt, 1)
        res["sources"][name] = {"positions": cnt, "emp_copy_rate": round(emp, 4), "model_copy_prob": round(float(mp), 4),
                                "overcopy": round(float(mp) / max(emp, 1e-9), 3), "mean_p_actual_all": round(float(np.mean(base_p)), 4)}
        print(name, res["sources"][name], flush=True)
    out = a.out or f"experiments/results/copy_bias_{a.tag}_{round((ck.get('tokens') or 0) / 1e6)}M.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
