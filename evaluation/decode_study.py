"""生成アルゴリズムの比較（固定プロンプト gen_v1）: モデル自体の能力と、デコード方法による見かけの改善を区別する。

設定: greedy / greedy + 反復抑制 / temperature（0.7, 1.0, top-p なし）/ top-p 0.9（t=0.7）/ top-p + 反復抑制。
サンプリングは seed 3 本の平均。反復抑制（repetition_penalty, CTRL 型）は比較条件としてのみ使い、既定の生成には入れない。

指標（設定ごと）:
- rep4 / distinct2 / loop_rate / lang_mix（evaluation/gen_metrics）
- loop_onset: 生成内で最初に 4-gram が再出現した位置（トークン, 反復が無ければ max_new）→ 反復が始まるまでの長さ
- self_nll: 生成トークンのモデル自身による平均負対数尤度（反復抑制なしの分布で評価）。
  反復ループは self_nll が極端に低く、反復抑制で押し出された出力は self_nll が高くなる（モデルが本来選ばないトークン）
解釈: モデルの能力の推移は「greedy の loop_onset・loop_rate」と dev_v1 の BPC で追い、反復抑制あり/なしの差は「アルゴリズムの効果」として別に記録する。
python -m evaluation.decode_study --ckpt workdir/runs/m1b_top1/ckpt_250M.pt --tag m1b_top1 --device cpu --threads 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SETTINGS = [
    {"name": "greedy", "temperature": 0.0, "top_p": 1.0, "rp": 1.0},
    {"name": "greedy_rp1.2", "temperature": 0.0, "top_p": 1.0, "rp": 1.2},
    {"name": "t0.7", "temperature": 0.7, "top_p": 1.0, "rp": 1.0},
    {"name": "t1.0", "temperature": 1.0, "top_p": 1.0, "rp": 1.0},
    {"name": "t0.7_p0.9", "temperature": 0.7, "top_p": 0.9, "rp": 1.0},
    {"name": "t0.7_p0.9_rp1.1", "temperature": 0.7, "top_p": 0.9, "rp": 1.1},
]
SEEDS = [1234, 1235, 1236]


def loop_onset(ids: list[int], n: int = 4) -> int:
    seen = set()
    for i in range(len(ids) - n + 1):
        g = tuple(ids[i:i + n])
        if g in seen:
            return i
        seen.add(g)
    return len(ids)


def gen_scores(model, prompt_ids, gen_ids, device, eos_id=0):
    """生成トークンごとの NLL と、各生成位置での EOS の予測確率（反復抑制なしのモデル分布で評価）。"""
    import torch
    if not gen_ids:
        return None, None
    x = torch.tensor([prompt_ids + gen_ids], device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        lg = model(x[:, :-1])[0].float()
    lp = lg.log_softmax(-1)
    tgt = x[0, 1:]
    tl = -lp.gather(1, tgt[:, None])[:, 0]
    k = len(prompt_ids) - 1
    return tl[k:].cpu().numpy(), lp[k:, eos_id].exp().cpu().numpy()


def self_nll(model, prompt_ids, gen_ids, device):
    nll, _ = gen_scores(model, prompt_ids, gen_ids, device)
    return None if nll is None else float(nll.mean())


def main():
    import numpy as np
    import torch
    from tokenizers import Tokenizer

    from evaluation.gen_metrics import text_metrics
    from inference.generate import generate, load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--prompts", default="evaluation/prompts/gen_v1.json")
    ap.add_argument("--tokenizer", default="tokenizer/v1/tokenizer.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(a.tokenizer)
    model, ck = load_model(a.ckpt, a.device, torch.float32 if a.device == "cpu" else torch.bfloat16)
    P = json.load(open(a.prompts, encoding="utf-8"))
    t0 = time.time()
    rows = {s["name"]: [] for s in SETTINGS}
    samples = []
    for p in P["prompts"]:
        ids = tok.encode(p["text"]).ids
        for s in SETTINGS:
            seeds = [0] if s["temperature"] <= 0 else SEEDS
            for sd in seeds:
                out, _ = generate(model, ids, max_new=a.max_new, temperature=s["temperature"], top_p=s["top_p"],
                                  eos_id=0, seed=sd, repetition_penalty=s["rp"])
                text = tok.decode(out)
                m = text_metrics(tok, text, "", p["cat"])
                m["lang"] = None
                from evaluation.gen_metrics import lang_mix, prompt_lang
                lg = prompt_lang(p["text"], p["cat"])
                m["lang"], m["lang_mix"] = lg, lang_mix(text, lg)
                m["loop_onset"] = loop_onset(out)
                nll, peos = gen_scores(model, ids, out, a.device)
                m["self_nll"] = None if nll is None else float(nll.mean())
                if nll is not None:
                    on = m["loop_onset"]
                    # 確信度: 反復開始前（正常な生成）と反復開始後の平均トークン確率
                    m["conf_before_loop"] = float(np.exp(-nll[:max(on, 1)]).mean())
                    m["conf_in_loop"] = float(np.exp(-nll[on:]).mean()) if on < len(nll) else None
                    m["p_eos_mean"] = float(peos.mean())
                    m["p_eos_max"] = float(peos.max())
                rows[s["name"]].append(m)
                if sd in (0, SEEDS[0]):
                    samples.append({"id": p["id"], "setting": s["name"], "text": text[:300]})
    summary = {}
    for name, ms in rows.items():
        def avg(k):
            v = [m[k] for m in ms if m.get(k) is not None]
            return round(float(np.mean(v)), 4) if v else None
        by_lang = {}
        for lg in ("ja", "en"):
            sub = [m for m in ms if m["lang"] == lg]
            if sub:
                by_lang[lg] = {"rep4": round(float(np.mean([m["rep4"] for m in sub])), 4),
                               "loop_rate": round(float(np.mean([m["loop"] for m in sub])), 4),
                               "loop_onset": round(float(np.mean([m["loop_onset"] for m in sub])), 2),
                               "self_nll": round(float(np.mean([m["self_nll"] for m in sub if m["self_nll"] is not None])), 4)}
        summary[name] = {"n": len(ms), "rep4": avg("rep4"), "distinct2": avg("distinct2"),
                         "conf_before_loop": avg("conf_before_loop"), "conf_in_loop": avg("conf_in_loop"),
                         "p_eos_mean": avg("p_eos_mean"), "p_eos_max": avg("p_eos_max"), "by_lang": by_lang,
                         "loop_rate": round(float(np.mean([m["loop"] for m in ms])), 4),
                         "loop_onset": avg("loop_onset"), "self_nll": avg("self_nll"),
                         "lang_mix_ja": round(float(np.mean([m["lang_mix"] for m in ms if m["lang"] == "ja"])), 4),
                         "lang_mix_en": round(float(np.mean([m["lang_mix"] for m in ms if m["lang"] == "en"])), 4)}
        print(f"{name:18s} {summary[name]}", flush=True)
    res = {"ckpt": a.ckpt, "tag": a.tag, "step": ck.get("step"), "tokens": ck.get("tokens"), "prompts": P["version"],
           "max_new": a.max_new, "settings": SETTINGS, "seeds": SEEDS, "summary": summary, "samples": samples,
           "elapsed_s": round(time.time() - t0, 1)}
    out = a.out or f"experiments/results/decode_study_{a.tag}_{round((ck.get('tokens') or 0) / 1e6)}M.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", out, f"({res['elapsed_s']}s)")


if __name__ == "__main__":
    main()
