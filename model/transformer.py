"""Decoder-only Transformer (Dense / Sparse MoE)。

構成: RMSNorm(pre-norm) + RoPE + GQA(SDPA) + SwiGLU / MoE(top-k, shared expert) + tied embedding。
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig, MoEConfig
from .losses import linear_cross_entropy


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def rope_cache(seq_len: int, head_dim: int, theta: float, device=None):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)  # (T, hd/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, hd); 前半/後半ペア方式 (GPT-NeoX/LLaMA HF 互換)
    hd2 = x.shape[-1] // 2
    x1, x2 = x[..., :hd2], x[..., hd2:]
    cos = cos[None, None].to(x.dtype)
    sin = sin[None, None].to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.n_heads, self.n_kv = cfg.n_heads, cfg.n_kv_heads
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.wo = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=False)
        if cfg.qk_norm:
            self.q_norm = RMSNorm(hd, cfg.norm_eps)
            self.k_norm = RMSNorm(hd, cfg.norm_eps)
        else:
            self.q_norm = self.k_norm = None
        self.n_local = cfg.digit_local_heads
        if self.n_local:
            g = cfg.n_heads // cfg.n_kv_heads
            assert self.n_local % g == 0, "digit_local_heads は GQA グループ単位で指定"
            self.local_bias = nn.Parameter(torch.zeros(self.n_local, 2 * cfg.digit_local_R + 1))

    def _local_mask(self, lm, dtype):
        """lm = (allowed (B,T,T) bool, ri (B,T,T) long, biasable (B,T,T) bool) -> (B,H,T,T) 加算マスク。"""
        allowed, ri, biasable = lm
        B, T, _ = allowed.shape
        neg = torch.finfo(dtype).min
        causal = torch.ones(T, T, dtype=torch.bool, device=allowed.device).tril()
        free = torch.where(causal, 0.0, neg).to(dtype).expand(B, self.n_heads - self.n_local, T, T)
        bias = self.local_bias[:, ri].permute(1, 0, 2, 3) * biasable.unsqueeze(1)  # (B,k,T,T)
        loc = torch.where(allowed.unsqueeze(1), bias, torch.full_like(bias, neg)).to(dtype)
        return torch.cat([loc, free], dim=1)

    def forward(self, x, cos, sin, kv_cache=None, start_pos: int = 0, local_mask=None):
        B, T, _ = x.shape
        hd = self.cfg.head_dim
        q = self.wq(x).view(B, T, self.n_heads, hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv, hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv, hd).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.n_local:
            # 局所ヘッド (先頭 n_local 個) と対応する kv ヘッドは NoPE
            kl = self.n_local // (self.n_heads // self.n_kv)
            q = torch.cat([q[:, :self.n_local], apply_rope(q[:, self.n_local:], cos, sin)], dim=1)
            k = torch.cat([k[:, :kl], apply_rope(k[:, kl:], cos, sin)], dim=1)
        else:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        if local_mask is not None:
            assert kv_cache is None, "桁局所ヘッドは全再計算でのみ使用"
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=self._local_mask(local_mask, q.dtype), enable_gqa=True)
            return self.wo(y.transpose(1, 2).reshape(B, T, self.n_heads * hd))
        if kv_cache is not None:
            k, v = kv_cache.update(k, v, start_pos)
        is_causal = kv_cache is None or T > 1
        if kv_cache is not None and T > 1 and start_pos > 0:
            # chunked prefill 後半: 明示マスクが必要
            S = k.shape[2]
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=start_pos)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal and T > 1, enable_gqa=True)
        y = y.transpose(1, 2).reshape(B, T, self.n_heads * hd)
        return self.wo(y)


class SwiGLU(nn.Module):
    def __init__(self, d: int, f: int):
        super().__init__()
        self.w1 = nn.Linear(d, f, bias=False)
        self.w3 = nn.Linear(d, f, bias=False)
        self.w2 = nn.Linear(f, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    """Top-k routed experts + optional shared expert.

    expert 重みは (E, d, f) にスタックして保持 (grouped GEMM 化を見据えた形式)。
    ディスパッチは「expert ID でソート → expert ごとに matmul → index_add」の素直な実装。
    """

    def __init__(self, d: int, m: MoEConfig):
        super().__init__()
        self.m = m
        E, f = m.n_experts, m.expert_ffn
        self.router = nn.Linear(d, E, bias=False)
        self.w13 = nn.Parameter(torch.empty(E, d, 2 * f))  # [gate | up] を連結
        self.w2 = nn.Parameter(torch.empty(E, f, d))
        self.dispatch = "auto"  # auto | grouped | loop
        # aux-loss-free 負荷分散用バイアス (選択にのみ使用、ゲート重みには使わない)
        self.register_buffer("route_bias", torch.zeros(E))
        self.shared = SwiGLU(d, m.shared_ffn) if m.n_shared > 0 else None
        # 直近 forward の統計 (ログ用, 勾配なし)
        self.last_counts: Optional[torch.Tensor] = None
        self.last_aux: Optional[torch.Tensor] = None
        self.last_z: Optional[torch.Tensor] = None
        self.last_entropy: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor):
        B, T, d = x.shape
        m = self.m
        E, k = m.n_experts, m.top_k
        xf = x.reshape(-1, d)
        N = xf.shape[0]
        rin = xf
        if self.training and m.router_jitter > 0:
            rin = rin * torch.empty_like(rin).uniform_(1 - m.router_jitter, 1 + m.router_jitter)
        logits = self.router(rin).float()  # (N, E)
        probs = logits.softmax(-1)
        if m.balance == "bias":
            topi = (probs + self.route_bias).topk(k, dim=-1).indices
            topv = probs.gather(1, topi)
        else:
            topv, topi = probs.topk(k, dim=-1)  # (N, k)
        if m.norm_topk_prob and k > 1:
            topv = topv / topv.sum(-1, keepdim=True)

        flat_e = topi.reshape(-1)
        counts = torch.zeros(E, device=x.device, dtype=torch.int64).scatter_add_(0, flat_e, torch.ones_like(flat_e))
        # 補助損失
        frac = counts.float() / (N * k)
        pmean = probs.mean(0)
        aux = E * (frac * pmean).sum()
        z = torch.logsumexp(logits, -1).pow(2).mean()
        self.last_aux, self.last_z = aux, z
        self.last_counts = counts.detach()
        self.last_entropy = (-(probs * (probs + 1e-9).log()).sum(-1)).mean().detach()

        order = flat_e.argsort(stable=True)
        tok = order // k
        w = topv.reshape(-1)[order]
        xs = xf[tok]
        f = m.expert_ffn
        mode = self.dispatch
        if mode == "auto":
            mode = "grouped" if x.is_cuda else "loop"
        if mode == "grouped":
            cd = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else xs.dtype
            offs = counts.cumsum(0).to(torch.int32)
            h = torch._grouped_mm(xs.to(cd), self.w13.to(cd), offs=offs)
            g = F.silu(h[:, :f]) * h[:, f:]
            ys = torch._grouped_mm(g, self.w2.to(cd), offs=offs)
        else:
            ys = torch.empty_like(xs)
            offl = counts.cumsum(0).tolist()
            start = 0
            for e in range(E):
                end = offl[e]
                if end > start:
                    h = xs[start:end] @ self.w13[e]
                    ys[start:end] = (F.silu(h[:, :f]) * h[:, f:]) @ self.w2[e]
                start = end
        out = torch.zeros(xf.shape, device=xf.device, dtype=ys.dtype)
        out.index_add_(0, tok, ys * w.unsqueeze(-1).to(ys.dtype))
        out = out.to(xf.dtype) if not torch.is_autocast_enabled("cuda") else out
        if self.shared is not None:
            out = out + self.shared(xf)
        return out.view(B, T, d)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.is_moe = cfg.is_moe_layer(idx)
        self.ffn = MoE(cfg.d_model, cfg.moe_for_layer(idx)) if self.is_moe else SwiGLU(cfg.d_model, cfg.ffn_dim)

    def forward(self, x, cos, sin, kv_cache=None, start_pos=0, local_mask=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, kv_cache, start_pos, local_mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.digit_pos_max:
            self.digit_emb = nn.Embedding(cfg.digit_pos_max + 1, cfg.d_model)  # 0 = 非数字
            self.register_buffer("digit_ids", torch.tensor(cfg.digit_token_ids), persistent=False)
            if cfg.digit_local_heads:
                self.register_buffer("sep_ids", torch.tensor(cfg.arith_sep_ids), persistent=False)
        else:
            self.digit_emb = None
        self.layers = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = None if cfg.tie_embeddings else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        cos, sin = rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.grad_checkpoint = False
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        std = self.cfg.init_std
        out_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if p.dim() == 1:
                if "norm" in name:
                    p.fill_(1.0)
                continue
            if name.endswith("wo.weight") or name.endswith("w2.weight") or name.endswith(".w2"):
                nn.init.normal_(p, 0.0, out_std)
            else:
                nn.init.normal_(p, 0.0, std)

    def digit_positions(self, idx: torch.Tensor, offset: bool = True) -> torch.Tensor:
        """各トークンの「連続数字列の中での位置」(1 始まり, 非数字は 0)。学習時はランダムオフセットを加える。

        注: KV キャッシュ推論で数字列が分割入力される場合は呼び出し側で連続性を保証すること
        (現状の generate は 1 トークンずつ入力するため、数字の途中から始まる decode では位置がリセットされる)。
        """
        cfg = self.cfg
        is_d = torch.isin(idx, self.digit_ids)
        ar = torch.arange(idx.shape[1], device=idx.device).expand_as(idx)
        last_nd = torch.where(is_d, torch.full_like(ar, -1), ar).cummax(dim=1).values
        pos = (ar - last_nd) * is_d
        if offset and self.training and cfg.digit_pos_train_offset > 0:
            off = torch.randint(0, cfg.digit_pos_train_offset + 1, (idx.shape[0], 1), device=idx.device)
            pos = torch.where(is_d, pos + off, pos)
        return pos.clamp(max=cfg.digit_pos_max)

    def local_mask_inputs(self, idx: torch.Tensor, dpos: torch.Tensor):
        """桁局所ヘッド用: 許可マスク・相対インデックス・バイアス適用位置 (いずれも (B,T,T))。"""
        R = self.cfg.digit_local_R
        is_d = dpos > 0
        is_ar = is_d | torch.isin(idx, self.sep_ids)
        span = (~is_ar).long().cumsum(1)  # 連続する算術トークンは同じ span id
        T = idx.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
        rel = dpos[:, None, :] - dpos[:, :, None]  # (B,Tq,Tk) d_k - d_q
        same = span[:, :, None] == span[:, None, :]
        near = is_d[:, None, :] & (rel.abs() <= R) & same & causal
        eye = torch.eye(T, dtype=torch.bool, device=idx.device)
        q_ar = self.local_query_mask(idx, dpos)[:, :, None]
        allowed = torch.where(q_ar, near | eye, causal.expand_as(near))
        ri = (rel + R).clamp(0, 2 * R)
        return allowed, ri, near & q_ar

    def local_query_mask(self, idx: torch.Tensor, dpos: torch.Tensor) -> torch.Tensor:
        """局所制約を受けるクエリ (B,T) bool。"""
        is_ar = (dpos > 0) | torch.isin(idx, self.sep_ids)
        scope = self.cfg.digit_local_scope

        def in_span(flag):  # 同じ算術スパン内で、その位置までに flag が立った回数
            c = flag.long().cumsum(1)
            base = torch.where(~is_ar, c, torch.full_like(c, -1)).cummax(1).values.clamp_min(0)
            return c - base

        if scope in ("eq", "eq_op"):
            is_eq = idx == self.cfg.eq_id
            if scope == "eq":
                return is_ar & (in_span(is_eq) > 0)
            ops = self.cfg.arith_op_ids
            if ops is None:
                ops = [i for i in self.cfg.arith_sep_ids if i not in (self.cfg.eq_id, 57)]
            is_op = torch.isin(idx, torch.tensor(ops, device=idx.device))
            eq_after_op = is_eq & (in_span(is_op) > 0)
            return is_ar & (in_span(eq_after_op) > 0)
        return is_ar

    def moe_layers(self):
        return [l.ffn for l in self.layers if l.is_moe]

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None,
                kv_caches=None, start_pos: int = 0, last_only: bool = False):
        B, T = idx.shape
        if start_pos + T > self.cfg.max_seq_len:
            raise ValueError(f"sequence end {start_pos + T} exceeds max_seq_len {self.cfg.max_seq_len} (RoPE table)")
        x = self.embed(idx)
        lm = None
        if self.digit_emb is not None:
            x = x + self.digit_emb(self.digit_positions(idx))
            if self.cfg.digit_local_heads and kv_caches is None:
                # マスクはオフセットなしの桁位置で作る（区切り記号 d=0 との相対差を学習/評価で一致させる）
                lm = self.local_mask_inputs(idx, self.digit_positions(idx, offset=False))
        cos = self.rope_cos[start_pos:start_pos + T]
        sin = self.rope_sin[start_pos:start_pos + T]
        for i, layer in enumerate(self.layers):
            kvc = kv_caches[i] if kv_caches is not None else None
            if self.grad_checkpoint and self.training:
                x = checkpoint(layer, x, cos, sin, None, 0, lm, use_reentrant=False)
            else:
                x = layer(x, cos, sin, kvc, start_pos, lm)
        x = self.norm(x)
        if last_only:
            x = x[:, -1:]
        w = self.embed.weight if self.lm_head is None else self.lm_head.weight
        if targets is None:
            return F.linear(x, w).float()
        loss = chunked_ce(x, w, targets)
        return loss

    @torch.no_grad()
    def update_route_bias(self, counts: torch.Tensor):
        """aux-loss-free: counts (L_moe, E) の負荷に応じて router バイアスを sign 更新 (DeepSeek-V3 方式)。"""
        if self.cfg.moe is None or self.cfg.moe.balance != "bias":
            return
        rate = self.cfg.moe.bias_update_rate
        for m, c in zip(self.moe_layers(), counts):
            load = c.float()
            m.route_bias += rate * torch.sign(load.mean() - load)

    def aux_losses(self):
        """直近 forward の MoE 補助損失 (合計)。dense なら 0。"""
        if self.cfg.moe is None:
            return None
        ms = self.moe_layers()
        aux = sum(m.last_aux for m in ms) / len(ms)
        z = sum(m.last_z for m in ms) / len(ms)
        # 層ごとの係数（layer_overrides）に対応: Σ (coef_i * aux_i) / n（全層同じ係数なら従来の coef * mean(aux) と同一）
        loss = sum(m.m.aux_loss_coef * m.last_aux + m.m.z_loss_coef * m.last_z for m in ms) / len(ms)
        return loss, aux.detach(), z.detach()


def chunked_ce(x: torch.Tensor, w: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """logits を保持しない CE (model/losses.py)。ignore_index=-1。"""
    return linear_cross_entropy(x, w, targets)


class KVCache:
    def __init__(self, B, n_kv, max_len, hd, device, dtype):
        self.k = torch.zeros(B, n_kv, max_len, hd, device=device, dtype=dtype)
        self.v = torch.zeros(B, n_kv, max_len, hd, device=device, dtype=dtype)

    def update(self, k, v, start_pos):
        T = k.shape[2]
        self.k[:, :, start_pos:start_pos + T] = k
        self.v[:, :, start_pos:start_pos + T] = v
        return self.k[:, :, :start_pos + T], self.v[:, :, :start_pos + T]

    def nbytes(self):
        return self.k.numel() * self.k.element_size() * 2
