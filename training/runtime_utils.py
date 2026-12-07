"""学習ループの補助（テスト可能な純関数）: 端数マイクロバッチ分割、速度低下の原因分類、状態の有限性チェック。"""
from __future__ import annotations

import torch


def micro_sizes(global_bs: int, mb: int) -> list[int]:
    """実効バッチ global_bs 系列を mb 系列ずつに分ける。割り切れない場合は最後が端数（例 64, 3 → 3×21 + 1）。
    損失は各マイクロバッチの平均損失 × (n_i / global_bs) で合計する（= 全系列の平均）。"""
    assert global_bs > 0 and mb > 0
    n, r = divmod(global_bs, mb)
    return [mb] * n + ([r] if r else [])


def spill_suspected(cur: dict, base: dict, reserved_min_gb: float = 14.5) -> bool:
    """共有メモリ閾値に届かない「部分的な」WDDM 退避の兆候: GPU 使用率は高いのに消費電力が基準の半分未満
    （演算ではなく PCIe 越しのページング待ち）で、データ待ちではなく、VRAM 予約が満杯に近い。
    2026-12-07 00:35 に mb4（予約 15.5GB, 他プロセス 0.95GB）で観測: 使用率 99%・79W・12.6K tok/s、プロセス共有メモリは 0.28GB のみ。"""
    util, pw, bpw = cur.get("gpu_util"), cur.get("gpu_power_w"), base.get("gpu_power_w")
    if util is None or not pw or not bpw:
        return False
    return (util >= 90 and pw < 0.5 * bpw and (cur.get("data_frac") or 0) < 0.1
            and cur.get("mem_reserved_gb", 0) >= reserved_min_gb)


def classify_slowdown(cur: dict, base: dict, tc: dict) -> list[str]:
    """速度低下の原因候補を返す（複数可, 根拠付き文字列）。cur/base は metrics の記録（base はセッション初期の代表値）。
    分類: vram（共有メモリ退避/予約超過）, thermal（温度・クロック低下）, other_process（他プロセスの VRAM/GPU 使用）,
    data（データ供給待ち）, cpu（CPU 飽和）, unknown。"""
    out = []
    sh = cur.get("win_proc_shared_gb")
    if (sh is not None and sh > 0.5 * tc.get("spill_shared_gb", 0.5)) or \
            cur.get("mem_reserved_gb", 0) > tc.get("spill_warn_gb", 15.0):
        out.append(f"vram(shared {sh}GB, reserved {cur.get('mem_reserved_gb', 0):.1f}GB)")
    elif spill_suspected(cur, base, tc.get("spill_suspect_reserved_gb", 14.5)):
        out.append(f"vram_partial_spill(util {cur.get('gpu_util')}%, power {cur.get('gpu_power_w'):.0f}W < 0.5 x "
                   f"{base.get('gpu_power_w'):.0f}W, reserved {cur.get('mem_reserved_gb', 0):.1f}GB)")
    t = cur.get("gpu_temp")
    if t is not None and t >= tc.get("temp_pause", 86) - 4:
        out.append(f"thermal(temp {t}C)")
    clk, bclk = cur.get("gpu_sm_clock"), base.get("gpu_sm_clock")
    if clk and bclk and clk < 0.85 * bclk:
        out.append(f"thermal_or_power(sm clock {clk} < 0.85 x {bclk}MHz, throttle {cur.get('gpu_throttle')})")
    oth, both = cur.get("other_vram_gb"), base.get("other_vram_gb")
    if oth is not None and oth > (both or 0) + 1.0:
        out.append(f"other_process(VRAM by others {oth:.1f}GB, base {both or 0:.1f}GB)")
    df, bdf = cur.get("data_frac"), base.get("data_frac")
    if df is not None and df > max(0.15, 2 * (bdf or 0)):
        out.append(f"data(data wait {df:.0%} of step time, base {bdf or 0:.0%})")
    cpu = cur.get("cpu_pct")
    if cpu is not None and cpu > 90:
        out.append(f"cpu(system CPU {cpu:.0f}%)")
    return out or ["unknown"]


@torch.no_grad()
def state_is_finite(model, opt=None) -> bool:
    """重み（と optimizer の浮動小数点状態）がすべて有限か。保存前の破損防止に使う。"""
    for p in model.parameters():
        if not torch.isfinite(p).all():
            return False
    if opt is not None:
        for st in opt.state.values():
            for v in st.values():
                if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all():
                    return False
    return True
