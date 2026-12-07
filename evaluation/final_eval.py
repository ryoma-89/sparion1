"""最終評価用の固定データ（final_v1）: 節目（250M/500M/1B/…）だけで使い、日常の評価・判断には使わない。

評価データの繰り返し使用による「評価セットへの過適合」（設定選択のバイアス）を避けるため、
日常評価（学習中の eval: 8×{2,4} 系列, eval_lm: 20×{4,8} 系列, seq 1024/2048）が使う窓と **重ならない** 窓を
val split から選び、オフセットを evaluation/final_eval_v1.json に凍結する。
fineweb2_ja_test（学習にも日常評価にも使っていない別シャード）も含める。
指標: loss, bits/byte（BPB）, bits/char（BPC, 窓をデコードした文字数で換算）— トークナイザー非依存の比較用。

python -m evaluation.final_eval build                       # マニフェスト作成（1 回だけ）
python -m evaluation.final_eval run --ckpt <ckpt> --tag m1b_top1 [--device cuda|cpu]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loader import TokenSource  # noqa: E402

ROOT = os.environ.get("MOE_DATA_ROOT", "workdir")
TOK_DIR = os.path.join(ROOT, "tok", "v1-c1")
MANIFEST = "evaluation/final_eval_v1.json"
SOURCES = {"fineweb2_ja": "val", "wiki_ja": "val", "fineweb_edu": "val", "wiki_en": "val", "fineweb2_ja_test": "test"}
SEQ = 2048
N_FINAL = 48  # source あたりの窓数（48 × 2048 ≈ 98K トークン）


def routine_offsets(n_tokens: int):
    """これまで/今後の日常評価が使う窓 [start, end) の一覧（data.loader.fixed_eval_batches と同じ式）。"""
    out = []
    for seq in (1024, 2048):
        L = seq + 1
        for n in (8 * 2, 8 * 4, 8 * 8, 8 * 16, 20 * 2, 20 * 4, 20 * 8, 20 * 16, 2 * 8, 2 * 4):
            stride = max(L, (n_tokens - L) // max(1, n))
            out += [(min(i * stride, n_tokens - L), min(i * stride, n_tokens - L) + L) for i in range(n)]
    return out


def build():
    man = {"version": "final_v1", "seq_len": SEQ, "tok_dir": TOK_DIR, "sources": {}}
    for name, split in SOURCES.items():
        src = TokenSource(os.path.join(TOK_DIR, f"{name}.{split}.bin"))
        N = len(src)
        L = SEQ + 1
        bad = sorted(routine_offsets(N)) if split == "val" else []
        cand = np.linspace(L, N - 2 * L, N_FINAL * 4).astype(np.int64)
        chosen = []
        for c in cand:
            s, e = int(c), int(c) + L
            if any(not (e <= bs or s >= be) for bs, be in bad):
                continue
            if chosen and s < chosen[-1] + L:
                continue
            chosen.append(s)
        idx = np.linspace(0, len(chosen) - 1, min(N_FINAL, len(chosen))).astype(int)
        offs = [chosen[i] for i in idx]
        man["sources"][name] = {"split": split, "n_tokens": N, "offsets": offs}
        print(name, split, N, "windows", len(offs))
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)


def run(a):
    import torch
    from tokenizers import Tokenizer

    from inference.generate import load_model
    from data.loader import load_meta
    man = json.load(open(MANIFEST, encoding="utf-8"))
    tok = Tokenizer.from_file(a.tokenizer)
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    model, ck = load_model(a.ckpt, a.device, dtype)
    model.eval()
    meta = load_meta(man["tok_dir"])
    L = man["seq_len"] + 1
    res = {"ckpt": a.ckpt, "tag": a.tag, "step": ck.get("step"), "tokens": ck.get("tokens"),
           "manifest": man["version"], "device": a.device, "sources": {}}
    for name, s in man["sources"].items():
        src = TokenSource(os.path.join(man["tok_dir"], f"{name}.{s['split']}.bin"))
        arr = np.stack([src.data[o:o + L] for o in s["offsets"]]).astype(np.int64)
        tot, n = 0.0, 0
        chars = sum(len(tok.decode(r[1:].tolist())) for r in arr)
        with torch.no_grad():
            for i in range(0, len(arr), a.bs):
                t = torch.from_numpy(arr[i:i + a.bs])
                x, y = t[:, :-1].to(a.device), t[:, 1:].to(a.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(a.device == "cuda")):
                    tot += model(x, y).item() * len(t)
                n += len(t)
        l = tot / n
        ntok = n * (L - 1)
        bpt = meta.get(f"{name}.{s['split']}", {}).get("bytes_per_token")
        res["sources"][name] = {"loss": round(l, 4), "bpb": round(l / math.log(2) / bpt, 4) if bpt else None,
                                "bpc": round(l / math.log(2) * ntok / chars, 4), "chars_per_token": round(chars / ntok, 3),
                                "windows": n}
        print(name, res["sources"][name], flush=True)
    ja = [v["bpc"] for k, v in res["sources"].items() if "ja" in k]
    en = [v["bpc"] for k, v in res["sources"].items() if "ja" not in k]
    res["mean_loss"] = round(sum(v["loss"] for v in res["sources"].values()) / len(res["sources"]), 4)
    res["ja_bpc_mean"], res["en_bpc_mean"] = round(sum(ja) / len(ja), 4), round(sum(en) / len(en), 4)
    out = a.out or f"experiments/results/final_v1_{a.tag}_{round((ck.get('tokens') or 0) / 1e6)}M.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--ckpt")
    ap.add_argument("--tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build() if a.cmd == "build" else run(a)


if __name__ == "__main__":
    main()
