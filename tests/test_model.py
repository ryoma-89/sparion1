import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import KVCache, ModelConfig, MoEConfig, Transformer, count_params  # noqa: E402


def tiny(moe=False):
    cfg = ModelConfig(vocab_size=101, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=96, max_seq_len=64)
    if moe:
        cfg.moe = MoEConfig(n_experts=4, top_k=2, expert_ffn=32, n_shared=1, shared_ffn=32)
    return cfg


def test_param_count_matches():
    for moe in (False, True):
        cfg = tiny(moe)
        m = Transformer(cfg)
        n = sum(p.numel() for p in m.parameters())
        assert n == count_params(cfg)["total"], (moe, n, count_params(cfg))


def test_forward_backward():
    for moe in (False, True):
        torch.manual_seed(0)
        m = Transformer(tiny(moe))
        x = torch.randint(0, 101, (2, 16))
        y = torch.randint(0, 101, (2, 16))
        loss = m(x, y)
        if moe:
            loss = loss + m.aux_losses()[0]
        loss.backward()
        assert torch.isfinite(loss)
        assert abs(loss.item() - torch.log(torch.tensor(101.0)).item()) < 1.0


def test_causality():
    torch.manual_seed(0)
    m = Transformer(tiny(True)).eval()
    x = torch.randint(0, 101, (1, 20))
    y1 = m(x)
    x2 = x.clone()
    x2[0, 10:] = (x2[0, 10:] + 1) % 101
    y2 = m(x2)
    assert torch.allclose(y1[0, :10], y2[0, :10], atol=1e-5)


def test_kv_cache_matches_full():
    for moe in (False, True):
        torch.manual_seed(0)
        cfg = tiny(moe)
        m = Transformer(cfg).eval()
        x = torch.randint(0, 101, (1, 12))
        full = m(x)
        caches = [KVCache(1, cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim, "cpu", torch.float32) for _ in range(cfg.n_layers)]
        out = [m(x[:, :5], kv_caches=caches, start_pos=0)]
        for t in range(5, 12):
            out.append(m(x[:, t:t + 1], kv_caches=caches, start_pos=t))
        inc = torch.cat(out, dim=1)
        assert torch.allclose(full, inc, atol=1e-4), (full - inc).abs().max()


def test_moe_routing_counts():
    torch.manual_seed(0)
    cfg = tiny(True)
    m = Transformer(cfg)
    x = torch.randint(0, 101, (2, 16))
    m(x, x)
    for layer in m.moe_layers():
        assert layer.last_counts.sum().item() == 2 * 16 * cfg.moe.top_k


import pytest  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda")
def test_grouped_matches_loop_cuda():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=101, d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, ffn_dim=96,
                      moe=MoEConfig(n_experts=8, top_k=2, expert_ffn=32, n_shared=1, shared_ffn=32))
    m = Transformer(cfg).cuda().layers[0].ffn
    x = torch.randn(2, 50, 64, device="cuda", requires_grad=True)
    outs, grads = [], []
    for mode in ("loop", "grouped"):
        m.dispatch = mode
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)
        g = torch.autograd.grad(y.float().pow(2).sum(), (x, m.w13, m.w2))
        outs.append(y.float())
        grads.append(g)
    assert torch.allclose(outs[0], outs[1], atol=2e-2, rtol=2e-2)
    for a, b in zip(*grads):
        assert torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0) > 0.999


def test_moe_matches_naive():
    """ソート式ディスパッチが素朴な逐次計算と一致するか。"""
    torch.manual_seed(0)
    cfg = tiny(True)
    m = Transformer(cfg).layers[0].ffn
    x = torch.randn(1, 7, cfg.d_model)
    y = m(x)
    xf = x.reshape(-1, cfg.d_model)
    probs = m.router(xf).softmax(-1)
    v, i = probs.topk(2, -1)
    v = v / v.sum(-1, keepdim=True)
    ref = m.shared(xf)
    for n in range(xf.shape[0]):
        for j in range(2):
            e = i[n, j]
            h = xf[n]
            f = cfg.moe.expert_ffn
            w1, w3 = m.w13[e][:, :f], m.w13[e][:, f:]
            ref[n] += v[n, j] * ((torch.nn.functional.silu(h @ w1) * (h @ w3)) @ m.w2[e])
    assert torch.allclose(y.reshape(-1, cfg.d_model), ref, atol=1e-5)


def test_digit_positions():
    cfg = tiny()
    cfg.digit_pos_max = 16
    cfg.digit_token_ids = [10, 11, 12]
    m = Transformer(cfg).eval()
    idx = torch.tensor([[5, 10, 11, 12, 5, 12, 12, 5]])
    assert m.digit_positions(idx).tolist() == [[0, 1, 2, 3, 0, 1, 2, 0]]
    m.train()
    cfg.digit_pos_train_offset = 4
    p = m.digit_positions(idx)
    assert (p[0, [0, 4, 7]] == 0).all() and p[0, 2] - p[0, 1] == 1
    assert sum(p.numel() for p in m.parameters()) == count_params(cfg)["total"]


def test_route_bias_balancing():
    torch.manual_seed(0)
    cfg = tiny(True)
    cfg.moe.balance = "bias"
    cfg.moe.bias_update_rate = 0.05
    m = Transformer(cfg)
    x = torch.randint(0, 101, (4, 16))
    m(x, x)
    layer = m.moe_layers()[0]
    # expert 0 に大きな負バイアス -> 選ばれない
    layer.route_bias[0] = -10.0
    m(x, x)
    assert layer.last_counts[0].item() == 0
    # 負荷が偏っていればバイアス更新で偏りの方向が逆になる
    c = torch.stack([torch.tensor([10, 0, 0, 0]) for _ in m.moe_layers()])
    before = layer.route_bias.clone()
    m.update_route_bias(c)
    assert layer.route_bias[0] < before[0] and (layer.route_bias[1:] > before[1:]).all()


def test_default_aux_unchanged_state_dict_has_bias():
    m = Transformer(tiny(True))
    assert any(k.endswith("route_bias") for k in m.state_dict())
    m.update_route_bias(torch.ones(2, 4))  # aux モードでは何もしない
    assert all((l.route_bias == 0).all() for l in m.moe_layers())


def test_digit_local_heads():
    """桁局所ヘッド: パラメータ数一致・順伝播/逆伝播・マスクの性質 (算術スパン内の局所性, スパン外は因果)。"""
    cfg = ModelConfig(vocab_size=101, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=96, max_seq_len=64,
                      digit_pos_max=16, digit_token_ids=list(range(10)), digit_local_heads=2, digit_local_R=2,
                      arith_sep_ids=[10, 11])  # 10='+', 11='='
    m = Transformer(cfg)
    assert sum(p.numel() for p in m.parameters()) == count_params(cfg)["total"]
    # 文章 (20,21,22) + "123+45=" + 文章
    idx = torch.tensor([[20, 21, 22, 1, 2, 3, 10, 4, 5, 11, 6, 7, 30, 31]])
    loss = m(idx[:, :-1], idx[:, 1:])
    loss.backward()
    assert torch.isfinite(loss) and m.layers[0].attn.local_bias.grad is not None
    dpos = m.digit_positions(idx)
    allowed, ri, biasable = m.local_mask_inputs(idx, dpos)
    a = allowed[0]
    # 文章トークン (位置 2) は因果注意のまま
    assert a[2, :3].all() and not a[2, 3:].any()
    # '=' (位置 9, d=0) は同スパンの d∈[1,2] の数字 (1,2 / 4,5) と自分のみ
    assert a[9].nonzero().flatten().tolist() == [3, 4, 7, 8, 9]
    # 答えの数字 '6' (位置 10, d=1) は |δ|<=2: 1,2,3 / 4,5 / 自分 (スパン外の 20..22 は不可)
    assert a[10].nonzero().flatten().tolist() == [3, 4, 5, 7, 8, 10]
    # スパン後の文章 (位置 12) は因果
    assert a[12, :13].all()


def test_digit_local_scope_eq_op():
    """eq_op: 演算子の後の '=' 以降だけを局所制約の対象にする（x=10, id=123, a==10 は対象外）。"""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("tokenizer/v1/tokenizer.json")
    cfg = ModelConfig(vocab_size=32000, d_model=32, n_layers=1, n_heads=2, n_kv_heads=2, ffn_dim=32, max_seq_len=256,
                      digit_pos_max=32, digit_token_ids=list(range(47, 57)), digit_local_heads=2,
                      arith_sep_ids=[42, 44, 41, 60, 57], digit_local_scope="eq_op", eq_id=60)
    m = Transformer(cfg).eval()

    def flagged(text):
        ids = tok.encode(text).ids
        idx = torch.tensor([ids])
        q = m.local_query_mask(idx, m.digit_positions(idx, offset=False))[0].tolist()
        return "".join(tok.decode([i]) for i, f in zip(ids, q) if f)

    assert flagged("12+35=47") == "=47"
    assert flagged("1+1=2, 10+20=30") == "=2=30"
    for t in ("x=10", "page?id=123", "if a==10:", "y=-12+3", "date=2026-12-06", "a=b=12=3*4"):
        assert flagged(t) == "", t


def test_layer_overrides_and_first_dense():
    import pytest
    from model.config import MoEConfig as MC
    for kw in ({"layer_overrides": {0: {"top_k": 2}}}, {"layer_overrides": {"0": {"shared_ffn": 64}}},
               {"layer_overrides": {0: {"aux_loss_coef": 0.1}}}, {"first_dense": 1}, {"first_dense": 2}):
        cfg = tiny(True)
        cfg.n_layers = 3
        cfg.moe = MC(n_experts=4, top_k=1, expert_ffn=32, n_shared=1, shared_ffn=32, **kw)
        torch.manual_seed(0)
        m = Transformer(cfg)
        assert sum(p.numel() for p in m.parameters()) == count_params(cfg)["total"], kw
        x = torch.randint(0, 101, (2, 16))
        loss = m(x, x) + m.aux_losses()[0]
        loss.backward()
        assert torch.isfinite(loss)
        if "layer_overrides" in kw:
            k0 = m.layers[0].ffn.m
            assert m.layers[1].ffn.m.top_k == 1 and m.layers[1].ffn.m.shared_ffn == 32 and k0.layer_overrides is None
        # チェックポイント（dict）経由で同じ構成に戻る
        assert ModelConfig.from_dict(cfg.to_dict()).moe_for_layer(0 if "first_dense" not in kw else kw["first_dense"]) is not None
    # 全層同係数なら aux 損失は従来式と一致
    cfg = tiny(True)
    m = Transformer(cfg)
    m(torch.randint(0, 101, (2, 16)))
    loss, aux, z = m.aux_losses()
    assert torch.allclose(loss, cfg.moe.aux_loss_coef * aux + cfg.moe.z_loss_coef * z)
    cfg = tiny(True)
    cfg.moe.layer_overrides = {0: {"n_experts": 8}}
    with pytest.raises(ValueError):
        Transformer(cfg)
