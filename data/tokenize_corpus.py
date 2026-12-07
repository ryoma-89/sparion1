"""clean parquet -> uint16 トークン列 (.bin)。文書末尾に <|endoftext|>(0) を付与。

出力: $ROOT/tok/<tok_name>-<CLEAN_VERSION>/<source>.<split>.bin と meta.json
使い方: python -m data.tokenize_corpus --tokenizer tokenizer/v1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from data.clean import CLEAN_VERSION

ROOT = os.environ.get("MOE_DATA_ROOT", "workdir")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="tokenizer/v1")
    ap.add_argument("--sources", default="fineweb_edu,fineweb2_ja,fineweb2_ja_test,wiki_ja,wiki_en")
    ap.add_argument("--clean-version", default=CLEAN_VERSION, help="c1 / c2 など（clean/<版>/ を読む）")
    a = ap.parse_args()
    tok = Tokenizer.from_file(os.path.join(a.tokenizer, "tokenizer.json"))
    assert tok.get_vocab_size() <= 65535
    eos = tok.token_to_id("<|endoftext|>")
    tname = os.path.basename(os.path.normpath(a.tokenizer))
    out_dir = os.path.join(ROOT, "tok", f"{tname}-{a.clean_version}")
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    for name in a.sources.split(","):
        files = sorted(glob.glob(os.path.join(ROOT, "clean", a.clean_version, name, "*.parquet")))
        if not files:
            print("no files for", name)
            continue
        outs, stats = {}, {}
        t0 = time.time()
        for f in files:
            tab = pq.read_table(f)
            texts = tab.column("text").to_pylist()
            splits = tab.column("split").to_pylist()
            for sp in set(splits):
                sel = [t for t, s in zip(texts, splits) if s == sp]
                if sp not in outs:
                    outs[sp] = open(os.path.join(out_dir, f"{name}.{sp}.bin"), "wb")
                    stats[sp] = {"tokens": 0, "bytes": 0, "docs": 0}
                for i in range(0, len(sel), 4096):
                    chunk = sel[i:i + 4096]
                    enc = tok.encode_batch_fast(chunk) if hasattr(tok, "encode_batch_fast") else tok.encode_batch(chunk)
                    arr = np.concatenate([np.append(np.asarray(e.ids, dtype=np.uint16), np.uint16(eos)) for e in enc])
                    outs[sp].write(arr.tobytes())
                    stats[sp]["tokens"] += int(arr.size)
                    stats[sp]["bytes"] += sum(len(t.encode("utf-8")) for t in chunk)
                    stats[sp]["docs"] += len(chunk)
            print(f"[{name}] {os.path.basename(f)} {stats} {time.time() - t0:.0f}s", flush=True)
        for fo in outs.values():
            fo.close()
        for sp, st in stats.items():
            st["bytes_per_token"] = st["bytes"] / max(1, st["tokens"])
            meta[f"{name}.{sp}"] = st
        with open(meta_path, "w", encoding="utf-8") as fo:
            json.dump(meta, fo, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
