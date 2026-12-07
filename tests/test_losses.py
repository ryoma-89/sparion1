import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.losses import linear_cross_entropy  # noqa: E402


def _check(device, dtype_ctx):
    torch.manual_seed(0)
    x = torch.randn(300, 32, device=device, requires_grad=True)
    w = torch.randn(50, 32, device=device, requires_grad=True)
    t = torch.randint(0, 50, (300,), device=device)
    t[::7] = -1
    ref = F.cross_entropy(x @ w.t(), t, ignore_index=-1)
    gx, gw = torch.autograd.grad(ref, (x, w))
    out = linear_cross_entropy(x, w, t, chunk=64)
    ox, ow = torch.autograd.grad(out, (x, w))
    assert torch.allclose(out, ref, atol=1e-4)
    assert torch.allclose(ox, gx, atol=1e-5)
    assert torch.allclose(ow, gw, atol=1e-5)


def test_cpu_fp32():
    _check("cpu", None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda")
def test_cuda_bf16_close():
    torch.manual_seed(0)
    x = torch.randn(1000, 64, device="cuda", requires_grad=True)
    w = torch.randn(300, 64, device="cuda", requires_grad=True)
    t = torch.randint(0, 300, (1000,), device="cuda")
    ref = F.cross_entropy(x @ w.t(), t)
    gx, gw = torch.autograd.grad(ref, (x, w))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = linear_cross_entropy(x, w, t, chunk=256)
    ox, ow = torch.autograd.grad(out, (x, w))
    assert abs(out.item() - ref.item()) / ref.item() < 0.02
    assert F.cosine_similarity(ox.flatten(), gx.flatten(), dim=0) > 0.99
    assert F.cosine_similarity(ow.flatten(), gw.flatten(), dim=0) > 0.99
