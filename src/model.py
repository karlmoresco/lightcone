"""EEG encoder"""
import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, dim=128, heads=4, dropout=0.3):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Dropout(dropout)
        )

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]  # q, k, v all from h, no mask
        return x + self.mlp(self.norm2(x))


class EEGEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(170, 128)
        self.cls = nn.Parameter(torch.randn(1, 1, 128) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, 9, 128) * 0.02)
        self.blocks = nn.Sequential(Block(), Block(), Block())
        self.norm = nn.LayerNorm(128)
        self.proj = nn.Linear(128, 1024)

    def forward(self, x):
        # B = batch, E = 17 electrodes, T = 80 snapshots (one every 10 ms)
        B, E, T = x.shape

        x = x.reshape(B, E, 8, 10)   # cut time into 8 slices of 10 snapshots
        x = x.transpose(1, 2)        # (B, 8, E, 10)  group by slice, not by electrode
        x = x.flatten(2)             # (B, 8, 170)    one row per slice: 17 * 10 numbers
        x = self.embed(x)            # (B, 8, 128)    one token per slice

        cls = self.cls.expand(B, -1, -1)            # same learned token for every example
        x = torch.cat([cls, x], dim=1) + self.pos   # (B, 9, 128)
        x = self.blocks(x)                          # (B, 9, 128)
        z = self.proj(self.norm(x[:, 0]))           # (B, 1024)  CLS only
        return F.normalize(z, dim=-1)               # length 1
