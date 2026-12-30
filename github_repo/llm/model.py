"""Causal self-attention, Transformer block and GPT."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_heads, dropout=0.0):
        super().__init__()
        assert d % n_heads == 0
        self.h = n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        att = q @ k.transpose(-2, -1) / math.sqrt(C // self.h)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
        att = self.drop(att.masked_fill(mask, float("-inf")).softmax(-1))
        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out)

class Block(nn.Module):
    """Pre-norm block."""
    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        return x + self.drop(self.ffn(self.ln2(x)))

def sinusoidal(T, d):
    pos = torch.arange(T).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe

class GPT(nn.Module):
    def __init__(self, vocab_size, context=128, d=256, n_layers=6, n_heads=8,
                 dropout=0.1, pos="learned"):
        super().__init__()
        self.context, self.pos = context, pos
        self.tok = nn.Embedding(vocab_size, d)
        if pos == "learned":
            self.pe = nn.Parameter(torch.zeros(context, d))
            nn.init.normal_(self.pe, std=0.02)
        else:
            self.register_buffer("pe", sinusoidal(context, d))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d, n_heads, dropout) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.apply(self._init)
        for name, p in self.named_parameters():   # scale residual outputs
            if name.endswith(("proj.weight", "ffn.2.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx):
        x = self.drop(self.tok(idx) + self.pe[: idx.shape[1]])
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x) @ self.tok.weight.T   # weight tying

def count_by_hand(V, T, d, L, pos="learned"):
    parts = {
        "token embedding V*d (output head tied)": V * d,
        "position embedding T*d": T * d if pos == "learned" else 0,
        "attention L*(3d^2+3d + d^2+d)": L * (4 * d * d + 4 * d),
        "feed-forward L*(4d^2+4d + 4d^2+d)": L * (8 * d * d + 5 * d),
        "block layer norms L*(2*2d)": L * 4 * d,
        "final layer norm 2d": 2 * d,
    }
    return parts, sum(parts.values())
