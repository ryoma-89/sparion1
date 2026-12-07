"""生データ (parquet) を HF Hub から取得する。対象は data/manifest.yaml で管理。

使い方: python -m data.download --set phase1
保存先: $MOE_DATA_ROOT/raw (既定 workdir/raw)。HF キャッシュも同ドライブに置く。
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml

ROOT = os.environ.get("MOE_DATA_ROOT", "workdir")
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "hf_home"))

from huggingface_hub import hf_hub_download  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="phase1")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "manifest.yaml"), encoding="utf-8") as f:
        man = yaml.safe_load(f)
    for src in man["sources"]:
        if args.set not in src.get("sets", []):
            continue
        for fn in src["files"]:
            dst_dir = os.path.join(ROOT, "raw", src["name"])
            target = os.path.join(dst_dir, fn)
            if os.path.exists(target):
                print("skip", target, flush=True)
                continue
            print("download", src["repo"], fn, flush=True)
            hf_hub_download(src["repo"], fn, repo_type="dataset", local_dir=dst_dir)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
