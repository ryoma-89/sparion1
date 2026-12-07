import torch

from training.runtime_utils import classify_slowdown, micro_sizes, state_is_finite


def test_micro_sizes():
    assert micro_sizes(64, 4) == [4] * 16
    assert micro_sizes(64, 3) == [3] * 21 + [1]
    assert sum(micro_sizes(64, 5)) == 64
    assert micro_sizes(64, 64) == [64]


def test_uneven_microbatch_gradient_matches_full_batch():
    """端数マイクロバッチ（3×21+1）で、平均損失 × n_i/G の累積勾配が全 64 系列の一括勾配と一致する。"""
    torch.manual_seed(0)
    m = torch.nn.Linear(8, 5)
    x = torch.randn(64, 7, 8)
    y = torch.randint(0, 5, (64, 7))

    def lossf(xb, yb):
        return torch.nn.functional.cross_entropy(m(xb).reshape(-1, 5), yb.reshape(-1))

    m.zero_grad()
    lossf(x, y).backward()
    ref = [p.grad.clone() for p in m.parameters()]
    for mb in (2, 3, 4, 5, 7):
        m.zero_grad()
        i = 0
        tot = 0.0
        for nb in micro_sizes(64, mb):
            l = lossf(x[i:i + nb], y[i:i + nb]) * (nb / 64)
            l.backward()
            tot += l.item()
            i += nb
        for p, r in zip(m.parameters(), ref):
            assert torch.allclose(p.grad, r, atol=1e-6), mb
        assert abs(tot - lossf(x, y).item()) < 1e-5


def test_classify_slowdown():
    tc = {"spill_shared_gb": 0.5, "spill_warn_gb": 15.0, "temp_pause": 86}
    base = {"gpu_sm_clock": 2800, "other_vram_gb": 0.3, "data_frac": 0.01}
    assert classify_slowdown({"win_proc_shared_gb": 0.9, "mem_reserved_gb": 13}, base, tc)[0].startswith("vram")
    assert classify_slowdown({"gpu_temp": 84}, base, tc)[0].startswith("thermal")
    assert classify_slowdown({"gpu_sm_clock": 1900}, base, tc)[0].startswith("thermal_or_power")
    assert classify_slowdown({"other_vram_gb": 2.0}, base, tc)[0].startswith("other_process")
    assert classify_slowdown({"data_frac": 0.3}, base, tc)[0].startswith("data")
    assert classify_slowdown({"cpu_pct": 97}, base, tc)[0].startswith("cpu")
    assert classify_slowdown({"gpu_temp": 63, "gpu_sm_clock": 2790, "data_frac": 0.01}, base, tc) == ["unknown"]


def test_state_is_finite():
    m = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(m.parameters())
    m(torch.randn(2, 4)).sum().backward()
    opt.step()
    assert state_is_finite(m, opt)
    next(iter(opt.state.values()))["exp_avg"][0, 0] = float("nan")
    assert not state_is_finite(m, opt)
    with torch.no_grad():
        m.weight[0, 0] = float("inf")
    assert not state_is_finite(m)


def test_spill_suspected_partial():
    from training.runtime_utils import classify_slowdown, spill_suspected
    base = {"gpu_power_w": 230.0, "gpu_util": 97, "data_frac": 0.004, "mem_reserved_gb": 15.5, "gpu_sm_clock": 2810}
    # 2026-12-07 00:35 の実測（mb4）: 使用率 99%・79W・予約 15.5GB、共有メモリは閾値未満
    cur = {"gpu_power_w": 79.4, "gpu_util": 99, "data_frac": 0.012, "mem_reserved_gb": 15.5,
           "win_proc_shared_gb": 0.279, "gpu_sm_clock": 2850}
    assert spill_suspected(cur, base)
    assert any(c.startswith("vram_partial_spill") for c in classify_slowdown(cur, base, {"spill_shared_gb": 0.6, "spill_warn_gb": 15.7}))
    # 予約に余裕がある（mb3, 13.4GB）なら疑わない / データ待ちなら疑わない / 使用率が低ければ疑わない
    assert not spill_suspected({**cur, "mem_reserved_gb": 13.4}, base)
    assert not spill_suspected({**cur, "data_frac": 0.3}, base)
    assert not spill_suspected({**cur, "gpu_util": 40}, base)
    assert not spill_suspected({**cur, "gpu_power_w": 200.0}, base)
    assert not spill_suspected({"gpu_util": 99}, base)
