"""GGUF 変換の数式上の同値性（llama.cpp 実行前に確認できる部分）。"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inference.export_gguf import gguf_tensors, permute_rope  # noqa: E402
from model import MoEConfig, Transformer  # noqa: E402
from model.transformer import apply_rope, rope_cache  # noqa: E402
from tests.test_model import tiny  # noqa: E402


def rope_norm(x, theta=10000.0):
    """ggml の NORM 型 RoPE（隣接ペア (2i, 2i+1) を回転）。x: (H, T, hd)"""
    H, T, hd = x.shape
    inv = 1.0 / theta ** (torch.arange(0, hd, 2).float() / hd)
    ang = torch.arange(T).float()[:, None] * inv[None]
    c, s = ang.cos(), ang.sin()
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


def test_permute_rope_preserves_attention_scores():
    torch.manual_seed(0)
    H, T, hd, d = 4, 7, 16, 32
    wq, wk = torch.randn(H * hd, d), torch.randn(H * hd, d)
    x = torch.randn(T, d)
    cos, sin = rope_cache(T, hd, 10000.0)
    q = (x @ wq.t()).view(T, H, hd).transpose(0, 1)
    k = (x @ wk.t()).view(T, H, hd).transpose(0, 1)
    s_ref = apply_rope(q[None], cos, sin)[0] @ apply_rope(k[None], cos, sin)[0].transpose(-1, -2)
    qp = (x @ permute_rope(wq, H).t()).view(T, H, hd).transpose(0, 1)
    kp = (x @ permute_rope(wk, H).t()).view(T, H, hd).transpose(0, 1)
    s_new = rope_norm(qp) @ rope_norm(kp).transpose(-1, -2)
    assert torch.allclose(s_ref, s_new, atol=1e-4), (s_ref - s_new).abs().max()


def test_expert_and_padded_shared_tensors_reproduce_moe():
    torch.manual_seed(0)
    cfg = tiny(True)
    cfg.moe = MoEConfig(n_experts=4, top_k=1, expert_ffn=48, n_shared=1, shared_ffn=32)
    m = Transformer(cfg).eval()
    sd = {k: v.float() for k, v in m.state_dict().items()}
    mc = {"d_model": cfg.d_model, "n_layers": cfg.n_layers, "n_heads": cfg.n_heads, "n_kv_heads": cfg.n_kv_heads,
          "moe": {"expert_ffn": 48, "shared_ffn": 32, "n_shared": 1, "top_k": 1, "n_experts": 4}, "tie_embeddings": True}
    t = dict(gguf_tensors(sd, mc))
    moe = m.layers[0].ffn
    x = torch.randn(5, cfg.d_model)
    with torch.no_grad():
        ref = moe(x[None])[0]
        # GGUF 側の計算（DeepSeek v1: softmax → top-1 の確率で重み付け + 共有 expert）
        p = (x @ t["blk.0.ffn_gate_inp.weight"].t()).softmax(-1)
        v, e = p.max(-1)
        out = torch.zeros_like(x)
        for n in range(x.shape[0]):
            g = x[n] @ t["blk.0.ffn_gate_exps.weight"][e[n]].t()
            u = x[n] @ t["blk.0.ffn_up_exps.weight"][e[n]].t()
            out[n] = v[n] * ((F.silu(g) * u) @ t["blk.0.ffn_down_exps.weight"][e[n]].t())
        gs = x @ t["blk.0.ffn_gate_shexp.weight"].t()
        us = x @ t["blk.0.ffn_up_shexp.weight"].t()
        out = out + (F.silu(gs) * us) @ t["blk.0.ffn_down_shexp.weight"].t()
    assert torch.allclose(ref, out, atol=1e-5), (ref - out).abs().max()


def test_safetensors_f32_export_is_exact(tmp_path, monkeypatch):
    """milestone_eval は学習 ckpt を f32 safetensors に 1 回変換して評価する → 出力が ckpt 直読みと完全一致すること。"""
    import sys as _sys

    from inference import export_gguf
    from inference.generate import load_model
    from model import ModelConfig, MoEConfig, Transformer
    cfg = ModelConfig(vocab_size=101, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, ffn_dim=48, max_seq_len=64)
    cfg.moe = MoEConfig(n_experts=4, top_k=1, expert_ffn=32, n_shared=1, shared_ffn=32)
    m = Transformer(cfg)
    ck = {"model": m.state_dict(), "config": {"model": cfg.to_dict(), "data": {"tok_dir": "x", "mix": {"a": 1.0}}},
          "step": 7, "tokens": 1234}
    torch.save(ck, tmp_path / "c.pt")
    st = tmp_path / "c.safetensors"
    monkeypatch.setattr(_sys, "argv", ["x", "--ckpt", str(tmp_path / "c.pt"), "--safetensors", str(st), "--st-dtype", "f32"])
    export_gguf.main()
    a, cka = load_model(str(tmp_path / "c.pt"), "cpu", torch.float32)
    b, ckb = load_model(str(st), "cpu", torch.float32)
    x = torch.randint(0, 101, (2, 16))
    with torch.no_grad():
        assert torch.equal(a(x), b(x))
    assert ckb["step"] == 7 and ckb["tokens"] == 1234 and ckb["config"]["data"]["mix"] == {"a": 1.0}
