import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import ModelConfig, MoEConfig, Transformer  # noqa: E402
from quantization.quantize import dequantize, fake_quantize, quantize_tensor  # noqa: E402


def test_quant_error_small():
    torch.manual_seed(0)
    w = torch.randn(64, 128)
    for bits, tol in ((8, 0.01), (4, 0.15)):
        q, s = quantize_tensor(w, bits, 32)
        err = (dequantize(q, s, w.shape) - w).norm() / w.norm()
        assert err < tol, (bits, err)


def test_fake_quantize_model_runs():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=101, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=96,
                      moe=MoEConfig(n_experts=4, top_k=2, expert_ffn=32, n_shared=1, shared_ffn=32))
    m = Transformer(cfg).eval()
    x = torch.randint(0, 101, (1, 16))
    ref = m(x)
    st = fake_quantize(m, 8, 32)
    out = m(x)
    assert st["quantized_params"] > 0
    assert torch.allclose(ref, out, atol=0.05)
