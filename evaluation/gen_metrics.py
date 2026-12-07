"""生成文の反復指標（事前学習モデルの生成品質の定量化, gen_suite の出力に付与）。

- rep4: 4-gram のうち、それ以前に既出の 4-gram の割合（0 = 反復なし, 1 に近いほどループ）
- distinct1 / distinct2: 異なる 1/2-gram の割合
- loop: 後半 50% が周期 ≤ 32 トークンの繰り返しになっているか
- lang_mix: 言語混入率。日本語プロンプトの生成ではラテン文字の割合、英語プロンプトでは日本語文字（かな・漢字）の割合
  （文字数ベース, 数字・記号・空白は数えない）。コード・算術などプロンプトの言語が決まらないものは None
トークン列はトークナイザーで再符号化して数える（デコード文字列からでも計算可能にするため）。
python -m evaluation.gen_metrics experiments/generations/*_gen_v1.json   # 既存ファイルに後付けで指標を追記
"""
from __future__ import annotations

import json
import sys


def repetition_stats(ids: list[int]) -> dict:
    n = len(ids)
    if n < 4:
        return {"n": n, "rep4": 0.0, "distinct1": 1.0, "distinct2": 1.0, "loop": False}
    grams = [tuple(ids[i:i + 4]) for i in range(n - 3)]
    seen, rep = set(), 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    d1 = len(set(ids)) / n
    bi = [tuple(ids[i:i + 2]) for i in range(n - 1)]
    d2 = len(set(bi)) / len(bi)
    half = ids[n // 2:]
    loop = False
    for p in range(1, min(32, len(half) // 2) + 1):
        if all(half[i] == half[i + p] for i in range(len(half) - p)):
            loop = True
            break
    return {"n": n, "rep4": round(rep / len(grams), 4), "distinct1": round(d1, 4), "distinct2": round(d2, 4), "loop": loop}


def _ja_latin(text: str):
    ja = sum(1 for c in text if 0x3040 <= ord(c) <= 0x30FF or 0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF)
    la = sum(1 for c in text if c.isascii() and c.isalpha())
    return ja, la


def prompt_lang(prompt: str, cat: str = ""):
    """プロンプトの言語（ja / en / None）。コード・算術・構造化はその性質上混在が正常なので None。"""
    if cat in ("code", "arithmetic", "structured"):
        return None
    ja, la = _ja_latin(prompt)
    if ja >= 2 and ja >= la:
        return "ja"
    if la >= 5 and ja == 0:
        return "en"
    return None


def lang_mix(text: str, lang):
    if lang is None:
        return None
    ja, la = _ja_latin(text)
    if ja + la == 0:
        return 0.0
    return round((la if lang == "ja" else ja) / (ja + la), 4)


def summarize(rows: list[dict], settings: list[str]) -> dict:
    out = {}
    for s in settings:
        ms = [r[f"{s}_metrics"] for r in rows if f"{s}_metrics" in r]
        if not ms:
            continue
        out[s] = {"rep4": round(sum(m["rep4"] for m in ms) / len(ms), 4),
                  "distinct2": round(sum(m["distinct2"] for m in ms) / len(ms), 4),
                  "loop_rate": round(sum(m["loop"] for m in ms) / len(ms), 4), "n": len(ms)}
        for lg in ("ja", "en"):
            mx = [m["lang_mix"] for m in ms if m.get("lang") == lg and m.get("lang_mix") is not None]
            if mx:
                out[s][f"lang_mix_{lg}"] = round(sum(mx) / len(mx), 4)
    return out


def text_metrics(tok, text: str, prompt: str, cat: str = "") -> dict:
    """生成文（プロンプトを含む場合は除いて）の反復指標 + 言語混入率。"""
    gen = text[len(prompt):] if prompt and text.startswith(prompt) else text
    m = repetition_stats(tok.encode(gen).ids)
    lg = prompt_lang(prompt, cat)
    m["lang"] = lg
    m["lang_mix"] = lang_mix(gen, lg)
    return m


def annotate(path: str, tok) -> dict:
    res = json.load(open(path, encoding="utf-8"))
    names = [s["name"] for s in res["settings"]]
    for r in res["outputs"]:
        for s in names:
            r[f"{s}_metrics"] = text_metrics(tok, r[s], r.get("prompt", ""), r.get("cat", ""))
    res["repetition_summary"] = summarize(res["outputs"], names)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return res["repetition_summary"]


if __name__ == "__main__":
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("tokenizer/v1/tokenizer.json")
    for p in sys.argv[1:]:
        print(p, annotate(p, tok))
