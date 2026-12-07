"""メモリ効率の良い lm_head + cross entropy。

logits (N x V, float32) を保持せず、backward で chunk ごとに再計算する。
語彙 32K・32K トークン/マイクロバッチでは通常実装比で 4GB 以上の VRAM を節約する。
"""
from __future__ import annotations

import torch


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, t, chunk: int, cdtype):
        N = x.shape[0]
        xc, wc = x.to(cdtype), w.to(cdtype)
        lse = torch.empty(N, device=x.device, dtype=torch.float32)
        valid = t >= 0
        n_valid = valid.sum().clamp(min=1)
        total = torch.zeros((), device=x.device, dtype=torch.float32)
        tt = t.clamp(min=0)
        for s in range(0, N, chunk):
            lg = (xc[s:s + chunk] @ wc.t()).float()
            l = torch.logsumexp(lg, dim=-1)
            lse[s:s + chunk] = l
            tgt = lg.gather(1, tt[s:s + chunk, None]).squeeze(1)
            total += ((l - tgt) * valid[s:s + chunk]).sum()
        ctx.save_for_backward(x, w, t, lse, n_valid)
        ctx.chunk, ctx.cdtype = chunk, cdtype
        return total / n_valid

    @staticmethod
    def backward(ctx, g):
        x, w, t, lse, n_valid = ctx.saved_tensors
        chunk, cdtype = ctx.chunk, ctx.cdtype
        xc, wc = x.to(cdtype), w.to(cdtype)
        N = x.shape[0]
        dx = torch.empty_like(x)
        dw = torch.zeros(w.shape, device=w.device, dtype=torch.float32)
        scale = g / n_valid
        tt = t.clamp(min=0)
        for s in range(0, N, chunk):
            xs = xc[s:s + chunk]
            p = torch.exp((xs @ wc.t()).float() - lse[s:s + chunk, None])
            p.scatter_add_(1, tt[s:s + chunk, None], -torch.ones_like(p[:, :1]))
            p *= (scale * (t[s:s + chunk] >= 0)).unsqueeze(1)
            pc = p.to(cdtype)
            dx[s:s + chunk] = (pc @ wc).to(x.dtype)
            dw += (pc.t() @ xs).float()
        return dx, dw.to(w.dtype), None, None, None


def linear_cross_entropy(x: torch.Tensor, w: torch.Tensor, targets: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """x: (..., d), w: (V, d), targets: (...) with -1 = ignore。平均 CE を返す。"""
    cdtype = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x.dtype
    x2 = x.reshape(-1, x.shape[-1])
    with torch.autocast("cuda", enabled=False):
        return _LinearCE.apply(x2, w, targets.reshape(-1), chunk, cdtype)
