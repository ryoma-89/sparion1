"""raw parquet -> clean parquet (品質フィルタ・PII・完全重複除去・train/val 分割)。

使い方: python -m data.prepare clean --set phase1
出力: $ROOT/clean/<CLEAN_VERSION>/<source>/<n>.parquet  (columns: text, split)
      $ROOT/clean/<CLEAN_VERSION>/stats.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from data.clean import CLEAN_VERSION, doc_hash, process, split_of

ROOT = os.environ.get("MOE_DATA_ROOT", "workdir")


def _work(args):
    path, rg, field, lang, role = args
    pf = pq.ParquetFile(path)
    col = pf.read_row_group(rg, columns=[field]).column(0).to_pylist()
    texts, hashes, splits = [], [], []
    stats = Counter()
    for t in col:
        if not t:
            stats["empty"] += 1
            continue
        out, why = process(t, lang)
        stats[why] += 1
        if out is None:
            continue
        h = doc_hash(out)
        texts.append(out)
        hashes.append(h)
        splits.append("test" if role == "test" else split_of(h))
    return texts, hashes, splits, stats


def clean(set_name: str, workers: int):
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "manifest.yaml"), encoding="utf-8") as f:
        man = yaml.safe_load(f)
    out_root = os.path.join(ROOT, "clean", CLEAN_VERSION)
    os.makedirs(out_root, exist_ok=True)
    seen: set[bytes] = set()
    all_stats = {}
    with ProcessPoolExecutor(workers) as ex:
        for src in man["sources"]:
            if set_name not in src.get("sets", []):
                continue
            name = src["name"]
            out_dir = os.path.join(out_root, name)
            os.makedirs(out_dir, exist_ok=True)
            jobs = []
            for fn in src["files"]:
                path = os.path.join(ROOT, "raw", name, fn)
                n_rg = pq.ParquetFile(path).num_row_groups
                jobs += [(path, r, src["text_field"], src["lang"], src.get("role", "train")) for r in range(n_rg)]
            stats = Counter()
            t0 = time.time()
            buf_t, buf_s, part = [], [], 0
            for i, (texts, hashes, splits, st) in enumerate(ex.map(_work, jobs, chunksize=1)):
                stats.update(st)
                for t, h, s in zip(texts, hashes, splits):
                    if h in seen:
                        stats["exact_dup"] += 1
                        continue
                    seen.add(h)
                    buf_t.append(t)
                    buf_s.append(s)
                    stats["kept_" + s] += 1
                    stats["chars_" + s] += len(t)
                if len(buf_t) >= 200_000 or i == len(jobs) - 1:
                    if buf_t:
                        pq.write_table(pa.table({"text": buf_t, "split": buf_s}),
                                       os.path.join(out_dir, f"{part:05d}.parquet"), compression="zstd")
                        part += 1
                    buf_t, buf_s = [], []
                if i % 20 == 0:
                    print(f"[{name}] rg {i + 1}/{len(jobs)} {dict(stats)} {time.time() - t0:.0f}s", flush=True)
            print(f"[{name}] done {dict(stats)}", flush=True)
            all_stats[name] = dict(stats)
            with open(os.path.join(out_root, "stats.json"), "w", encoding="utf-8") as f:
                json.dump(all_stats, f, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["clean"])
    ap.add_argument("--set", default="phase1")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    a = ap.parse_args()
    if a.cmd == "clean":
        clean(a.set, a.workers)


if __name__ == "__main__":
    main()
