"""反復の「開始頻度」と「開始後の脱出困難性」を分けて測る（decode_study の保存済み生成文を再トークン化して解析, モデル不要・CPU 軽量）。

反復エピソード: ある周期 p（1–32 トークン）で ids[i] == ids[i-p] が連続する区間のうち、長さ ≥ max(8, p)（= 周期を 2 回以上なぞる）。
- 発生率: エピソードが 1 回以上ある生成の割合（反復の「開始頻度」）
- 初回開始位置: 最初のエピソードの開始トークン位置
- 脱出率: エピソードのうち、生成末尾（最後の 4 トークン）より前に終わったものの割合（反復に入った後に自力で抜けたか）
- 末尾ロック率: 生成の最後がエピソードの中で終わる割合
注意: 生成時のトークン列ではなく、保存テキストの再トークン化で近似する（境界で数トークンずれうる）。
python -m evaluation.loop_escape --tag m1b_top1 --milestones 250 500 1000
python -m evaluation.loop_escape --files experiments/results/e17_decode_<tag>.json --out experiments/results/e17_loop_escape_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def episodes(ids: list[int], pmax: int = 32, minlen: int = 8):
    n = len(ids)
    eps = []
    for p in range(1, pmax + 1):
        i = p
        while i < n:
            if ids[i] == ids[i - p]:
                j = i
                while j < n and ids[j] == ids[j - p]:
                    j += 1
                if j - i >= max(minlen, p):
                    eps.append((i - p, j))  # 周期の最初の 1 回分を含めた区間
                i = j + 1
            else:
                i += 1
    eps.sort()
    merged = []
    for s, e in eps:  # 重なる区間をまとめる
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None)
    ap.add_argument("--files", nargs="+", default=None, help="decode_study の出力 JSON を直接指定（ラベル = ファイル名）")
    ap.add_argument("--milestones", type=int, nargs="+", default=[250, 500, 1000])
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    res = {}
    if a.files:
        targets = [(os.path.splitext(os.path.basename(p))[0], p) for p in a.files]
    else:
        targets = [(f"{m}M", f"experiments/results/decode_study_{a.tag}_{m}M.json") for m in a.milestones]
    for label, p in targets:
        if not os.path.exists(p):
            if a.files:
                raise SystemExit(f"not found: {p}")
            continue
        d = json.load(open(p, encoding="utf-8"))
        langs = {x["id"]: ("en" if x["id"].startswith(("en_", "struct_table")) else "ja") for x in d["samples"]}
        by = {}
        for s in d["samples"]:
            for key in (s["setting"], f"{s['setting']}|{langs[s['id']]}"):
                by.setdefault(key, []).append(s)
        out = {}
        for key, ss in by.items():
            occ, onset, n_ep, n_esc, locked, cover = [], [], 0, 0, [], []
            for s in ss:
                ids = tok.encode(s["text"]).ids
                n = len(ids)
                ep = episodes(ids)
                occ.append(bool(ep))
                if ep:
                    onset.append(ep[0][0])
                n_ep += len(ep)
                n_esc += sum(e < n - 4 for _, e in ep)
                locked.append(bool(ep) and ep[-1][1] >= n - 4)
                cover.append(sum(e - s0 for s0, e in ep) / max(n, 1))
            out[key] = {"n": len(ss), "occurrence": round(float(np.mean(occ)), 3),
                        "first_onset": round(float(np.mean(onset)), 1) if onset else None,
                        "episodes": n_ep, "escape_rate": round(n_esc / n_ep, 3) if n_ep else None,
                        "locked_at_end": round(float(np.mean(locked)), 3), "loop_coverage": round(float(np.mean(cover)), 3)}
        res[label] = out
    o = a.out or f"experiments/results/loop_escape_{a.tag}.json"
    json.dump(res, open(o, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for m, out in res.items():
        for key in ("greedy", "greedy|ja", "greedy|en", "t0.7_p0.9", "t0.7_p0.9|ja", "t0.7_p0.9|en", "greedy_rp1.2", "t1.0"):
            if key in out:
                print(m, key, out[key])
    print("saved", o)


if __name__ == "__main__":
    main()
