"""weight-only グループ量子化 (対称, int8 / int4) と safetensors 出力。

- 2 次元以上の重み (Linear, expert 重み, 埋め込み) を最後の次元に沿ってグループ化して量子化
- `fake_quantize` は量子化→逆量子化した重みでモデルを置き換え、品質劣化を測るためのもの
- 容量はパック後 (int4 は 2 値/byte) + fp16 scale で算出
python -m quantization.quantize --ckpt .../ckpt_latest.pt --bits 4 --group 64 --out workdir/export/x-q4.safetensors
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def quantize_tensor(w: torch.Tensor, bits: int, group: int):
    """戻り値: (q int8 tensor [..., n_groups, group], scale fp16 [..., n_groups, 1])"""
    shape = w.shape
    last = shape[-1]
    assert last % group == 0, (shape, group)
    wg = w.float().reshape(*shape[:-1], last // group, group)
    qmax = 2 ** (bits - 1) - 1
    scale = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.round(wg / scale).clamp(-qmax - 1, qmax).to(torch.int8)
    return q, scale.half()


def dequantize(q, scale, shape):
    return (q.float() * scale.float()).reshape(shape)


def should_quantize(name: str, p: torch.Tensor, skip_embed: bool) -> bool:
    if p.dim() < 2:
        return False
    if "router" in name:  # router は小さく精度が重要
        return False
    if skip_embed and "embed" in name:
        return False
    return True


def pick_group(n: int, group: int) -> int:
    g = group
    while n % g:
        g //= 2
    return g


@torch.no_grad()
def fake_quantize(model, bits: int, group: int, skip_embed: bool = False):
    stats = {"quantized_params": 0, "fp_params": 0, "bytes": 0}
    for name, p in model.named_parameters():
        if should_quantize(name, p, skip_embed):
            g = pick_group(p.shape[-1], group)
            q, s = quantize_tensor(p.data, bits, g)
            p.data.copy_(dequantize(q, s, p.shape).to(p.dtype))
            stats["quantized_params"] += p.numel()
            stats["bytes"] += p.numel() * bits / 8 + s.numel() * 2
        else:
            stats["fp_params"] += p.numel()
            stats["bytes"] += p.numel() * 2  # fp16/bf16 保持
    stats["size_mb"] = stats["bytes"] / 1e6
    return stats


def export_safetensors(model, path: str, bits: int, group: int, cfg: dict, skip_embed=False):
    from safetensors.torch import save_file
    tensors, meta = {}, {"format": "moe-llm-q", "bits": str(bits), "group": str(group), "config": json.dumps(cfg)}
    for name, p in model.named_parameters():
        if bits < 16 and should_quantize(name, p, skip_embed):
            g = pick_group(p.shape[-1], group)
            q, s = quantize_tensor(p.data, bits, g)
            if bits == 4:  # 2 値を 1 byte にパック
                qf = (q.reshape(-1) + 8).to(torch.uint8)
                q = (qf[0::2] | (qf[1::2] << 4)).contiguous()
            tensors[name + ".q"] = q.contiguous()
            tensors[name + ".scale"] = s.contiguous()
            meta[name + ".shape"] = json.dumps(list(p.shape)) + f"|g{g}"
        else:
            tensors[name] = p.data.half().contiguous()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_file(tensors, path, metadata=meta)
    return os.path.getsize(path)


def main():
    from inference.generate import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, ck = load_model(a.ckpt, "cpu", torch.float32)
    size = export_safetensors(model, a.out, a.bits, a.group, ck["config"]["model"])
    print(f"wrote {a.out} {size/1e6:.1f}MB")


if __name__ == "__main__":
    main()
