"""量子化による品質劣化の測定: bf16/fp32 vs int8 vs int4 (g128/g64/g32) の検証損失と推定容量。

python -m evaluation.eval_quant --ckpt ... [--device cpu] [--n-batches 4]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loader import fixed_eval_batches  # noqa: E402
from inference.generate import load_model  # noqa: E402
from quantization.quantize import fake_quantize  # noqa: E402


@torch.no_grad()
def val_loss(model, batches, device):
    tot = 0.0
    for x, y in batches:
        tot += model(x.to(device), y.to(device)).item()
    return tot / len(batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-batches", type=int, default=4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=4, help="学習と並行するときは 4 以下（2026-12-07: CPU の半分を使うと学習 -15〜25%%）")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    base, ck = load_model(a.ckpt, a.device, torch.float32)
    tok_dir = ck["config"]["data"]["tok_dir"]
    sources = list(ck["config"]["data"]["mix"].keys())
    batches = {s: fixed_eval_batches(tok_dir, s, "val", a.seq, a.n_batches, a.bs) for s in sources}
    res = {}
    for name, bits, group in [("fp32", 32, 0), ("int8_g128", 8, 128), ("int4_g128", 4, 128), ("int4_g64", 4, 64),
                              ("int4_g32", 4, 32)]:
        m = base if bits == 32 else copy.deepcopy(base)
        st = fake_quantize(m, bits, group) if bits < 32 else {"size_mb": sum(p.numel() for p in m.parameters()) * 2 / 1e6}
        losses = {s: round(val_loss(m, b, a.device), 4) for s, b in batches.items()}
        res[name] = {"mean_loss": round(sum(losses.values()) / len(losses), 4), "size_mb": round(st["size_mb"], 1),
                     **losses}
        print(name, json.dumps(res[name]), flush=True)
        if m is not base:
            del m
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
