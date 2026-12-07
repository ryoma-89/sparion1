"""生成の入力長検証と生成上限（RoPE 表 = max_seq_len を超えない）のテスト。"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inference.generate import generate, plan_generation  # noqa: E402
from model import Transformer  # noqa: E402
from tests.test_model import tiny  # noqa: E402


def test_plan_generation_rules():
    # 余裕あり: そのまま
    assert plan_generation(10, 20, 64)[:2] == (0, 20)
    # 生成がはみ出す: error でも生成数を上限で打ち切る（プロンプトは保持）
    kf, n, info = plan_generation(60, 20, 64, "error")
    assert (kf, n, info["capped_new"]) == (0, 4, True)
    # プロンプトだけで満杯: error は例外
    with pytest.raises(ValueError):
        plan_generation(64, 5, 64, "error")
    with pytest.raises(ValueError):
        plan_generation(100, 5, 64, "error")
    # truncate: 末尾を残し、生成の余地 min(max_new, max_seq_len // 2) を確保
    kf, n, info = plan_generation(100, 5, 64, "truncate")
    assert kf == 100 - (64 - 5) and n == 5 and info["truncated_prompt"] == kf
    kf, n, _ = plan_generation(100, 500, 64, "truncate")
    assert 100 - kf + n == 64 and n == 32
    with pytest.raises(ValueError):
        plan_generation(0, 5, 64)
    with pytest.raises(ValueError):
        plan_generation(5, -1, 64)


@pytest.mark.parametrize("moe", [False, True])
def test_generate_never_exceeds_context(moe):
    torch.manual_seed(0)
    m = Transformer(tiny(moe)).eval()
    L = m.cfg.max_seq_len
    ids = torch.randint(1, 101, (L - 3,)).tolist()
    out, st = generate(m, ids, max_new=50, temperature=0.0, eos_id=-1)
    assert len(out) == 3 and st["stop"] == "context_full"
    # 長すぎるプロンプト: 既定（error）は例外、truncate は末尾を残して生成
    long = torch.randint(1, 101, (L + 10,)).tolist()
    with pytest.raises(ValueError):
        generate(m, long, max_new=5, temperature=0.0, eos_id=-1)
    out, st = generate(m, long, max_new=5, temperature=0.0, eos_id=-1, overflow="truncate")
    assert len(out) == 5 and st["truncated_prompt"] == len(long) - (L - 5)
    # 切り詰めた結果は「末尾だけを入力した場合」と一致する
    out2, _ = generate(m, long[-(L - 5):], max_new=5, temperature=0.0, eos_id=-1)
    assert out == out2


def test_forward_rejects_beyond_rope_table():
    m = Transformer(tiny()).eval()
    L = m.cfg.max_seq_len
    with pytest.raises(ValueError):
        m(torch.randint(0, 101, (1, L + 1)))
    m(torch.randint(0, 101, (1, L)))  # ちょうど L は可


def test_repetition_penalty_is_opt_in_and_reduces_repeats():
    from evaluation.decode_study import loop_onset
    torch.manual_seed(0)
    m = Transformer(tiny(False)).eval()
    ids = [5, 6, 7, 5, 6, 7]
    a, _ = generate(m, ids, max_new=30, temperature=0.0, eos_id=-1)
    b, _ = generate(m, ids, max_new=30, temperature=0.0, eos_id=-1, repetition_penalty=1.0)
    assert a == b  # 既定は無効
    c, _ = generate(m, ids, max_new=30, temperature=0.0, eos_id=-1, repetition_penalty=5.0)
    assert len(set(c)) >= len(set(a))
    assert loop_onset([1, 2, 3, 4, 1, 2, 3, 4]) == 4 and loop_onset([1, 2, 3, 4, 5]) == 5
