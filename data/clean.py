"""テキストのクリーニング・品質フィルタ・言語判定・PII マスク。

すべて純粋関数。閾値は docs/DATA_PIPELINE.md に記載し、変更時は data version を上げること。
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

CLEAN_VERSION = "c1"

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_JP = re.compile(r"(?<!\d)0\d{1,4}[-‐ー−(（]\d{1,4}[-‐ー−)）]\d{3,4}(?!\d)")
_PHONE_INTL = re.compile(r"(?<!\d)\+\d{1,3}[ \-]?\(?\d{1,4}\)?[ \-]?\d{2,4}[ \-]?\d{3,4}(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d{4}[ \-]){3}\d{4}(?!\d)")
_IPV4 = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")

_JA = re.compile(r"[぀-ヿ㐀-䶿一-鿿ｦ-ﾟ]")
_LATIN = re.compile(r"[A-Za-z]")


def mask_pii(t: str) -> str:
    t = _EMAIL.sub("[EMAIL]", t)
    t = _CARD.sub("[NUMBER]", t)
    t = _PHONE_INTL.sub("[PHONE]", t)
    t = _PHONE_JP.sub("[PHONE]", t)
    t = _IPV4.sub("[IP]", t)
    return t


def normalize(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def lang_scores(t: str) -> tuple[float, float]:
    """(日本語文字比率, ラテン文字比率) を非空白文字に対して返す。"""
    n = sum(1 for c in t if not c.isspace()) or 1
    return len(_JA.findall(t)) / n, len(_LATIN.findall(t)) / n


def quality_ok(t: str, lang: str) -> tuple[bool, str]:
    if len(t) < 200:
        return False, "short"
    if len(t) > 200_000:
        return False, "long"
    ja, la = lang_scores(t)
    if lang == "ja" and ja < 0.3:
        return False, "lang"
    if lang == "en" and (la < 0.6 or ja > 0.05):
        return False, "lang"
    lines = [l for l in t.split("\n") if l.strip()]
    if lines:
        uniq = len(set(lines)) / len(lines)
        if len(lines) >= 5 and uniq < 0.7:
            return False, "dup_lines"
    # 記号過多 / 文字種の偏り
    n = len(t)
    sym = sum(1 for c in t if unicodedata.category(c)[0] in "SP") / n
    if sym > 0.3:
        return False, "symbols"
    # 同一文字の極端な反復
    if re.search(r"(.)\1{30,}", t):
        return False, "char_repeat"
    return True, "ok"


def doc_hash(t: str) -> bytes:
    return hashlib.blake2b(t.encode("utf-8"), digest_size=12).digest()


def split_of(h: bytes, val_per_mille: int = 5) -> str:
    """文書ハッシュから決定的に train/val を割り当てる。"""
    return "val" if int.from_bytes(h[:4], "little") % 1000 < val_per_mille else "train"


def process(t: str, lang: str):
    t = normalize(t)
    ok, why = quality_ok(t, lang)
    if not ok:
        return None, why
    return mask_pii(t), "ok"
