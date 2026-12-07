"""uint16 トークン列からの決定的ランダムウィンドウ・サンプラー。

バッチは (seed, step, micro_step) だけで決まるため、学習再開時に追加状態なしで同一データ列を再現できる。
混合比は source ごとの重みで指定 (行単位でサンプリング)。
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch


class TokenSource:
    def __init__(self, path: str):
        self.path = path
        self.data = np.memmap(path, dtype=np.uint16, mode="r")

    def __len__(self):
        return self.data.shape[0]


class MixtureSampler:
    def __init__(self, tok_dir: str, mix: dict[str, float], split: str, seq_len: int, seed: int = 0,
                 source_dirs: dict[str, str] | None = None):
        """source_dirs: 名前ごとに tok_dir と別のディレクトリを指定 (例: 合成算術データ)。"""
        self.sources, self.weights, self.names = [], [], []
        for name, w in mix.items():
            if w <= 0:
                continue
            p = os.path.join((source_dirs or {}).get(name, tok_dir), f"{name}.{split}.bin")
            if not os.path.exists(p):
                raise FileNotFoundError(p)
            self.sources.append(TokenSource(p))
            self.weights.append(w)
            self.names.append(name)
        self.weights = np.asarray(self.weights, dtype=np.float64)
        self.weights /= self.weights.sum()
        self.seq_len = seq_len
        self.seed = seed

    def batch(self, step: int, micro: int, batch_size: int, device="cuda"):
        rng = np.random.default_rng([self.seed, step, micro])
        src_idx = rng.choice(len(self.sources), size=batch_size, p=self.weights)
        L = self.seq_len + 1
        buf = np.empty((batch_size, L), dtype=np.int64)
        for i, s in enumerate(src_idx):
            data = self.sources[s].data
            off = int(rng.integers(0, len(data) - L))
            buf[i] = data[off:off + L]
        t = torch.from_numpy(buf)
        if device != "cpu":
            t = t.pin_memory().to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:], src_idx


def fixed_eval_batches(tok_dir: str, name: str, split: str, seq_len: int, n_batches: int, batch_size: int, seed=1234):
    """評価用: 単一 source から固定位置のウィンドウを取る (非重複・等間隔)。"""
    src = TokenSource(os.path.join(tok_dir, f"{name}.{split}.bin"))
    L = seq_len + 1
    n = n_batches * batch_size
    stride = max(L, (len(src) - L) // max(1, n))
    offs = [min(i * stride, len(src) - L) for i in range(n)]
    out = []
    for b in range(n_batches):
        arr = np.stack([src.data[o:o + L] for o in offs[b * batch_size:(b + 1) * batch_size]]).astype(np.int64)
        t = torch.from_numpy(arr)
        out.append((t[:, :-1], t[:, 1:]))
    return out


def load_meta(tok_dir: str) -> dict:
    p = os.path.join(tok_dir, "meta.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
