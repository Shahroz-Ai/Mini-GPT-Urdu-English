import pytest, torch
import torch.nn.functional as F
from llm.model import CausalSelfAttention, GPT, count_by_hand

def reference(m, x):
    B, T, C = x.shape
    q, k, v = (t.view(B, T, m.h, C // m.h).transpose(1, 2) for t in m.qkv(x).split(C, -1))
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return m.proj(y.transpose(1, 2).reshape(B, T, C))

@pytest.mark.parametrize("B,T,d,h", [(1, 1, 8, 1), (2, 16, 64, 4), (4, 128, 256, 8), (3, 37, 96, 6)])
def test_matches_torch(B, T, d, h):
    torch.manual_seed(0)
    m, x = CausalSelfAttention(d, h).eval(), torch.randn(B, T, d)
    torch.testing.assert_close(m(x), reference(m, x), rtol=0, atol=1e-5)

def test_future_does_not_leak():
    torch.manual_seed(0)
    m = GPT(100, context=16, d=32, n_layers=2, n_heads=4).eval()
    a = torch.randint(0, 100, (1, 16)); b = a.clone()
    b[0, 10] = (b[0, 10] + 1) % 100
    torch.testing.assert_close(m(a)[:, :10], m(b)[:, :10], rtol=0, atol=1e-6)
    assert not torch.allclose(m(a)[:, 10:], m(b)[:, 10:])

@pytest.mark.parametrize("pos", ["learned", "sinusoidal"])
def test_param_count(pos):
    m = GPT(2000, pos=pos)
    total = sum(p.numel() for p in m.parameters())
    assert total == count_by_hand(2000, 128, 256, 6, pos)[1] <= 10_000_000
