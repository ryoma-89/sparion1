"""Expert の専門化分析: source（言語・ドメイン）ごとの expert 使用分布。

指標:
- load_cv: 各層の expert 負荷の変動係数（0 = 完全均等）
- specialization: 各層で「source 別分布」と「全体分布」の KL の平均（大きいほど source ごとに使う expert が異なる）
- ja_en_tv: 日本語 source と英語 source の分布間の全変動距離（0..1）
- top_tokens: 層ごと・expert ごとに最も多くルーティングされたトークン（定性的確認）
python -m evaluation.expert_analysis --ckpt workdir/runs/p2_moe_small/ckpt_latest.pt [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loader import fixed_eval_batches  # noqa: E402
from inference.generate import load_model  # noqa: E402

LANG = {"fineweb_edu": "en", "wiki_en": "en", "fineweb2_ja": "ja", "wiki_ja": "ja"}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-batches", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4, help="CPU 実行時のスレッド数（学習中は 4 以下）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    model, ck = load_model(a.ckpt, a.device, torch.float32)
    tok = Tokenizer.from_file(a.tokenizer)
    tok_dir = ck["config"]["data"]["tok_dir"]
    moes = model.moe_layers()
    E = moes[0].m.n_experts
    k = moes[0].m.top_k
    # forward hook で top-k を記録
    records = {}

    def make_hook(li):
        def hook(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            probs = mod.router(x).float().softmax(-1)
            if mod.m.balance == "bias":
                topi = (probs + mod.route_bias).topk(k, -1).indices
            else:
                topi = probs.topk(k, -1).indices
            records[li] = topi
        return hook

    hs = [m.register_forward_hook(make_hook(i)) for i, m in enumerate(moes)]
    dist = {}  # source -> (L, E)
    tok_by_expert = [[Counter() for _ in range(E)] for _ in moes]
    for src in LANG:
        cnt = torch.zeros(len(moes), E)
        for x, _ in fixed_eval_batches(tok_dir, src, "val", 1024, a.n_batches, a.bs):
            model(x.to(a.device))
            ids = x.reshape(-1)
            for li, topi in records.items():
                cnt[li] += torch.bincount(topi.reshape(-1).cpu(), minlength=E).float()
                if li in (0, len(moes) // 2, len(moes) - 1):
                    for e in range(E):
                        sel = (topi == e).any(-1).cpu()
                        tok_by_expert[li][e].update(ids[sel][:2000].tolist())
        dist[src] = cnt / cnt.sum(1, keepdim=True)
    for h in hs:
        h.remove()
    allp = sum(dist.values()) / len(dist)
    kl = lambda p, q: (p * ((p + 1e-9) / (q + 1e-9)).log()).sum(1)  # noqa: E731
    ja = (dist["fineweb2_ja"] + dist["wiki_ja"]) / 2
    en = (dist["fineweb_edu"] + dist["wiki_en"]) / 2
    res = {
        "ckpt": a.ckpt, "experts": E, "top_k": k,
        "load_cv_per_layer": [round(float(v), 3) for v in (allp.std(1) / allp.mean(1))],
        "specialization_kl_per_layer": [round(float(v), 4) for v in sum(kl(d, allp) for d in dist.values()) / len(dist)],
        "ja_en_tv_per_layer": [round(float(v), 3) for v in 0.5 * (ja - en).abs().sum(1)],
        "ja_preferring_experts_layer_mid": [int(e) for e in ((ja - en)[len(moes) // 2] > 0.03).nonzero().flatten()],
        "top_tokens": {},
    }
    for li in (0, len(moes) // 2, len(moes) - 1):
        res["top_tokens"][f"layer{li}"] = {e: [tok.decode([t]) for t, _ in tok_by_expert[li][e].most_common(8)]
                                           for e in range(E)}
    print(json.dumps({k2: v for k2, v in res.items() if k2 != "top_tokens"}, indent=1, ensure_ascii=False))
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
