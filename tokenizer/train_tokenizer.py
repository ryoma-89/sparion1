"""日英 byte-level BPE トークナイザーの学習。

仕様 (docs/SPEC_TOKENIZER.md):
- 事前分割: 数字は 1 桁ずつ / 漢字+ひらがな連続 / カタカナ連続 / ラテン単語(先頭空白込み) / 記号 / 空白
- ByteLevel で未知文字なし。語彙 32000 (uint16 に収まる)。
- 特殊トークンは先頭 ID に固定。
使い方: python -m tokenizer.train_tokenizer --out tokenizer/v1 --chars-per-source 300000000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

ROOT = os.environ.get("MOE_DATA_ROOT", "workdir")

SPECIAL_TOKENS = [
    "<|endoftext|>",  # 0: 文書境界 (EOS/BOS 兼用)
    "<|pad|>",        # 1
    "<|im_start|>",   # 2: 会話ターン開始
    "<|im_end|>",     # 3
    "<|tool_call|>",  # 4
    "<|tool_result|>",  # 5
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",  # 6-8
] + [f"<|reserved_{i}|>" for i in range(23)]  # 9-31

SPLIT_PATTERN = (
    r"\p{N}"
    r"|[\p{Han}\p{Hiragana}々〆ヵヶ]+"
    r"|[\p{Katakana}ーｦ-ﾟ]+"
    r"| ?[\p{Latin}\p{Greek}\p{Cyrillic}]+(?:'[\p{Latin}]+)?"
    r"| ?\p{L}+"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def iter_texts(sources, chars_per_source, seed=0):
    rng = random.Random(seed)
    for name in sources:
        files = sorted(glob.glob(os.path.join(ROOT, "clean", "c1", name, "*.parquet")))
        rng.shuffle(files)
        n = 0
        for f in files:
            tab = pq.read_table(f, columns=["text", "split"])
            texts = [t for t, s in zip(tab.column("text").to_pylist(), tab.column("split").to_pylist()) if s == "train"]
            rng.shuffle(texts)
            for t in texts:
                yield t[:20000]
                n += min(len(t), 20000)
                if n >= chars_per_source:
                    break
            if n >= chars_per_source:
                break
        print(f"tokenizer corpus: {name} {n:,} chars", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tokenizer/v1")
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--chars-per-source", type=int, default=150_000_000)
    ap.add_argument("--sources", default="fineweb2_ja,wiki_ja,fineweb_edu,wiki_en")
    a = ap.parse_args()
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=a.vocab, min_frequency=5, special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True,
        max_token_length=16,
    )
    tok.train_from_iterator(iter_texts(a.sources.split(","), a.chars_per_source), trainer=trainer)
    os.makedirs(a.out, exist_ok=True)
    tok.save(os.path.join(a.out, "tokenizer.json"))
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"vocab_size": tok.get_vocab_size(), "special_tokens": SPECIAL_TOKENS,
                   "split_pattern": SPLIT_PATTERN, "sources": a.sources,
                   "chars_per_source": a.chars_per_source, "eos_id": 0, "pad_id": 1}, f, indent=2, ensure_ascii=False)
    print("vocab", tok.get_vocab_size())


if __name__ == "__main__":
    main()
