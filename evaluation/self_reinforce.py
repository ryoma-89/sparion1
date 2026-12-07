"""反復の自己強化の測定（Xu et al. 2022 "Learning to Break the Loop" の方法の簡易版, E-016）。

実テキストから文 S を取り、「S を k 回繰り返した文脈」の後でもう一度 S を出す確率（S のトークンの平均確率 TP）を k = 1..K で測る。
k とともに TP が上がるほど、モデルは自分の出した反復に引き込まれやすい（生成ループの原因）。実テキストでのコピー較正（copy_bias）と対で見る。
python -m evaluation.self_reinforce --ckpt <ckpt> --tag m1b_top1 [--k 6] [--n-sent 40]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sentences(text: str, lang: str):
    parts = re.split(r"(?<=。)" if lang == "ja" else r"(?<=\. )", text)
    return [p.strip() for p in parts if 15 <= len(p.strip()) <= 80 and "\n" not in p.strip()]


def main():
    import torch
    from tokenizers import Tokenizer

    from data.loader import TokenSource
    from evaluation.dev_eval import LANG, MANIFEST
    from inference.generate import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--n-sent", type=int, default=40)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(a.tokenizer)
    man = json.load(open(MANIFEST, encoding="utf-8"))
    model, ck = load_model(a.ckpt, "cpu", torch.float32)
    res = {"ckpt": a.ckpt, "tag": a.tag, "tokens": ck.get("tokens"), "k": a.k, "langs": {}}
    for lang in ("ja", "en"):
        sents = []
        for name, s in man["sources"].items():
            if LANG[name] != lang:
                continue
            src = TokenSource(os.path.join(man["tok_dir"], f"{name}.{s['split']}.bin"))
            for o in s["offsets"]:
                sents += sentences(tok.decode(src.data[o:o + 2048].astype(np.int64).tolist()), lang)[1:3]
        sents = sents[:a.n_sent]
        tp = np.zeros(a.k + 1)
        ip = np.zeros(a.k + 1)   # Xu et al. の IP: 初回より確率が上がったトークンの割合
        wr = np.zeros(a.k + 1)   # WR: 上がり、かつ argmax（greedy で選ばれる）トークンの割合
        for st in sents:
            ids = tok.encode(st if lang == "ja" else " " + st).ids
            sep = tok.encode("\n").ids
            seq = []
            starts = []
            for _ in range(a.k + 1):
                starts.append(len(seq))
                seq += ids + sep
            with torch.no_grad():
                lp = model(torch.tensor([seq[:-1]]))[0].float().log_softmax(-1)
            p = lp.gather(1, torch.tensor(seq[1:])[:, None])[:, 0].exp().numpy()
            am = (lp.argmax(-1) == torch.tensor(seq[1:])).numpy()
            L = len(ids)
            for r, s0 in enumerate(starts):
                lo = max(s0, 1)
                tp[r] += p[lo - 1:s0 + L - 1].mean()
                if r >= 1:
                    pr, prev0 = p[s0 - 1:s0 + L - 1], p[0:L - 1]
                    pr = pr[1:]  # 初回は先頭トークンの確率が無いので 2 番目以降で揃える
                    up = pr > prev0
                    ip[r] += up.mean()
                    wr[r] += (up & am[s0:s0 + L - 1]).mean()
        tp /= max(1, len(sents))
        ip /= max(1, len(sents))
        wr /= max(1, len(sents))
        res["langs"][lang] = {"n": len(sents), "tp_by_repeat": [round(float(v), 4) for v in tp],
                              "ip_by_repeat": [round(float(v), 4) for v in ip], "wr_by_repeat": [round(float(v), 4) for v in wr]}
        print(lang, res["langs"][lang], flush=True)
    out = a.out or f"experiments/results/self_reinforce_{a.tag}_{round((ck.get('tokens') or 0) / 1e6)}M.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
