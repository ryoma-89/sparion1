"""開発用の固定評価セット（dev_v1）: 節目（250M/500M/1B…）や設定比較で繰り返し使ってよい評価。

最終確認用の final_v1（evaluation/final_eval.py）とは窓が重ならない。final_v1 は最終確認専用（DECISIONS D-017/D-018）。
dev_v1 の窓は val split から、日常評価（学習中 eval / eval_lm）と final_v1 のどちらとも重ならない位置を選び、
evaluation/dev_eval_v1.json に凍結する（4 source × 32 窓 × 2048 トークン ≈ 262K トークン）。

出力（source ごと）:
- loss / BPB / BPC
- 文字種別の損失: 予測対象トークンの文字種（ひらがな・カタカナ・漢字・ラテン文字・数字・空白・記号）ごとの平均損失と割合
  → top-1 の日本語劣化がどの文字種で起きているかの分析用
- Router: 層ごとの expert 負荷分布（source 別）, 負荷の変動係数, 日英の分布間の全変動距離, Router エントロピー

python -m evaluation.dev_eval build                 # マニフェスト作成（1 回だけ）
python -m evaluation.dev_eval run --ckpt <ckpt> --tag m1b_top1 [--device cuda|cpu] [--threads 4]
--tok-dir workdir/tok/v1-c2 : 同じ窓位置を別版のトークン列（例: c2 の val, 文書の split は c1 と同一）に適用する（E-012 用）。
  窓の中身は c1 と異なるため、c1 の dev_v1 の値とは直接比較しない（同じ tok-dir で評価したモデル同士で比較する）。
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
MANIFEST = "evaluation/dev_eval_v1.json"
FINAL_MANIFEST = "evaluation/final_eval_v1.json"
SOURCES = {"fineweb2_ja": "val", "wiki_ja": "val", "fineweb_edu": "val", "wiki_en": "val"}
LANG = {"fineweb2_ja": "ja", "wiki_ja": "ja", "fineweb_edu": "en", "wiki_en": "en"}
SEQ = 2048
N_DEV = 32
CLASSES = ["hira", "kata", "kanji", "latin", "digit", "space", "punct_ja", "punct", "other"]


def char_class(s: str) -> str:
    """トークン文字列の文字種（先頭の空白を除いた最初の文字で判定。空白のみなら space）。"""
    t = s.lstrip(" \n\t\u3000")
    if not t:
        return "space"
    c = t[0]
    o = ord(c)
    if 0x3040 <= o <= 0x309F:
        return "hira"
    if 0x30A0 <= o <= 0x30FF or 0xFF66 <= o <= 0xFF9F:
        return "kata"
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or c in "々〆":
        return "kanji"
    if c.isascii() and c.isalpha() or 0xFF21 <= o <= 0xFF5A:
        return "latin"
    if c.isdigit():
        return "digit"
    if 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF:
        return "punct_ja"
    if c.isascii():
        return "punct"
    return "other"


def build():
    from evaluation.final_eval import routine_offsets
    final = json.load(open(FINAL_MANIFEST, encoding="utf-8"))
    man = {"version": "dev_v1", "seq_len": SEQ, "tok_dir": TOK_DIR, "sources": {},
           "note": "開発用。日常評価・final_v1 の窓と重ならない。"}
    L = SEQ + 1
    for name, split in SOURCES.items():
        src = TokenSource(os.path.join(TOK_DIR, f"{name}.{split}.bin"))
        N = len(src)
        bad = routine_offsets(N) + [(o, o + L) for o in final["sources"][name]["offsets"]]
        # final_v1（linspace(L, N-2L)）と位相をずらした候補
        cand = (np.linspace(L, N - 2 * L, N_DEV * 8) + L // 2).astype(np.int64)
        chosen = []
        for c in cand:
            s, e = int(c), int(c) + L
            if e > N or any(not (e <= bs or s >= be) for bs, be in bad):
                continue
            if chosen and s < chosen[-1] + L:
                continue
            chosen.append(s)
        idx = np.linspace(0, len(chosen) - 1, min(N_DEV, len(chosen))).astype(int)
        offs = [chosen[i] for i in idx]
        man["sources"][name] = {"split": split, "n_tokens": N, "offsets": offs}
        print(name, split, N, "windows", len(offs))
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)


def run(a):
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer

    from data.loader import load_meta
    from inference.generate import load_model
    torch.set_num_threads(a.threads)
    man = json.load(open(MANIFEST, encoding="utf-8"))
    tok = Tokenizer.from_file(a.tokenizer)
    vocab_cls = np.array([CLASSES.index(char_class(tok.decode([i]))) for i in range(tok.get_vocab_size())])
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    model, ck = load_model(a.ckpt, a.device, dtype)
    model.eval()
    moes = model.moe_layers()
    tok_dir = a.tok_dir or man["tok_dir"]
    meta = load_meta(tok_dir)
    L = (a.seq or man["seq_len"]) + 1  # --seq: 窓の先頭だけを使う（学習系列長が短いモデル用, 例 1024）
    res = {"ckpt": a.ckpt, "tag": a.tag, "step": ck.get("step"), "tokens": ck.get("tokens"),
           "manifest": man["version"], "seq": L - 1, "tok_dir": tok_dir, "device": a.device, "sources": {}, "router": {}}
    dist = {}
    for name, s in man["sources"].items():
        src = TokenSource(os.path.join(tok_dir, f"{name}.{s['split']}.bin"))
        offs = [min(o, len(src) - L) for o in s["offsets"]]
        arr = np.stack([src.data[o:o + L] for o in offs]).astype(np.int64)
        chars = sum(len(tok.decode(r[1:].tolist())) for r in arr)
        cls_sum = np.zeros(len(CLASSES))
        cls_n = np.zeros(len(CLASSES))
        tot = 0.0
        counts = np.zeros((len(moes), moes[0].m.n_experts)) if moes else None
        ent = np.zeros(len(moes)) if moes else None
        nb = 0
        with torch.no_grad():
            for i in range(0, len(arr), a.bs):
                t = torch.from_numpy(arr[i:i + a.bs])
                x, y = t[:, :-1].to(a.device), t[:, 1:].to(a.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(a.device == "cuda")):
                    logits = model(x)
                nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
                nll = nll.cpu().numpy()
                c = vocab_cls[y.reshape(-1).cpu().numpy()]
                np.add.at(cls_sum, c, nll)
                np.add.at(cls_n, c, 1)
                tot += nll.sum()
                for li, m in enumerate(moes):
                    counts[li] += m.last_counts.cpu().numpy()
                    ent[li] += float(m.last_entropy)
                nb += 1
        ntok = arr.shape[0] * (L - 1)
        l = tot / ntok
        bpt = meta.get(f"{name}.{s['split']}", {}).get("bytes_per_token")
        res["sources"][name] = {
            "loss": round(float(l), 4), "ppl": round(math.exp(float(l)), 2), "bpb": round(float(l) / math.log(2) / bpt, 4) if bpt else None,
            "bpc": round(float(l) / math.log(2) * ntok / chars, 4), "chars_per_token": round(chars / ntok, 3),
            "windows": int(arr.shape[0]),
            "by_class": {CLASSES[k]: {"loss": round(float(cls_sum[k] / cls_n[k]), 4), "frac": round(float(cls_n[k] / ntok), 4),
                                      "nll_share": round(float(cls_sum[k] / tot), 4)}
                         for k in range(len(CLASSES)) if cls_n[k] > 0}}
        if moes:
            dist[name] = counts / counts.sum(1, keepdims=True)
            res["router"][name] = {"entropy_mean": round(float(ent.mean() / nb), 4)}
        print(name, {k: v for k, v in res["sources"][name].items() if k != "by_class"}, flush=True)
    if moes:
        E = moes[0].m.n_experts
        ja = np.mean([dist[n] for n in dist if LANG[n] == "ja"], 0)
        en = np.mean([dist[n] for n in dist if LANG[n] == "en"], 0)
        allm = (ja + en) / 2
        res["router"]["per_layer"] = [{
            "layer": li, "load_cv": round(float(allm[li].std() / allm[li].mean()), 4),
            "max_load_x_uniform": round(float(allm[li].max() * E), 3),
            "ja_en_tv": round(float(0.5 * np.abs(ja[li] - en[li]).sum()), 4),
            "ja_dist": [round(float(v), 4) for v in ja[li]], "en_dist": [round(float(v), 4) for v in en[li]]}
            for li in range(len(moes))]
        res["router"]["ja_en_tv_mean"] = round(float(np.mean([r["ja_en_tv"] for r in res["router"]["per_layer"]])), 4)
        res["router"]["load_cv_mean"] = round(float(np.mean([r["load_cv"] for r in res["router"]["per_layer"]])), 4)
    ja_bpc = [v["bpc"] for k, v in res["sources"].items() if LANG[k] == "ja"]
    en_bpc = [v["bpc"] for k, v in res["sources"].items() if LANG[k] == "en"]
    res["mean_loss"] = round(sum(v["loss"] for v in res["sources"].values()) / len(res["sources"]), 4)
    res["ja_bpc_mean"], res["en_bpc_mean"] = round(sum(ja_bpc) / len(ja_bpc), 4), round(sum(en_bpc) / len(en_bpc), 4)
    out = a.out or f"experiments/results/dev_v1_{a.tag}_{round((ck.get('tokens') or 0) / 1e6)}M.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("mean", res["mean_loss"], "ja_bpc", res["ja_bpc_mean"], "en_bpc", res["en_bpc_mean"],
          "router tv", res["router"].get("ja_en_tv_mean"), "saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--ckpt")
    ap.add_argument("--tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tok-dir", default=None)
    ap.add_argument("--seq", type=int, default=None, help="窓の先頭 seq トークンだけ評価（学習 seq_len < 2048 のモデル）")
    a = ap.parse_args()
    build() if a.cmd == "build" else run(a)


if __name__ == "__main__":
    main()
