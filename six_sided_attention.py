"""Six-Sided Attention.

Each face attends to itself and its four cube-adjacent neighbors
in a single attention step. No separate mixer. The web is the attention.
"""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

CUBE_ADJACENCY: List[List[int]] = [
    [1, 2, 3, 4],  # top
    [0, 2, 5, 3],  # front
    [0, 1, 5, 4],  # left
    [0, 4, 5, 1],  # right
    [0, 3, 5, 2],  # back
    [1, 2, 3, 4],  # bottom
]

FACE_NAMES = ["top", "front", "left", "right", "back", "bottom"]


class SixSidedAttention(nn.Module):
    """Attention where each face reads itself + four neighbors."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, states: List[torch.Tensor]) -> List[torch.Tensor]:
        B, T, D = states[0].shape
        H = self.heads
        hd = self.head_dim

        qs = [self.q(s).view(B, T, H, hd).transpose(1, 2) for s in states]
        ks = [self.k(s).view(B, T, H, hd).transpose(1, 2) for s in states]
        vs = [self.v(s).view(B, T, H, hd).transpose(1, 2) for s in states]

        outs = []
        for i in range(6):
            idx = [i] + CUBE_ADJACENCY[i]
            q = qs[i]
            k = torch.cat([ks[j] for j in idx], dim=2)
            v = torch.cat([vs[j] for j in idx], dim=2)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
            attn = torch.softmax(scores, dim=-1)
            h = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
            outs.append(self.gate.tanh() * self.out(h))
        return outs


class FaceBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_mult: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SixSidedAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Linear(dim * ff_mult, dim),
        )

    def forward(self, states: List[torch.Tensor]) -> List[torch.Tensor]:
        norms = [self.norm1(s) for s in states]
        deltas = self.attn(norms)
        states = [s + d for s, d in zip(states, deltas)]
        states = [s + self.ff(self.norm2(s)) for s in states]
        return states


class SixSidedTransformer(nn.Module):
    """Six faces whose attention is the web."""

    def __init__(self, vocab_size: int, dim: int = 128, depth: int = 3, heads: int = 4, max_len: int = 64):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.face_embed = nn.Embedding(6, dim)
        self.blocks = nn.ModuleList([FaceBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim * 6, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device).unsqueeze(0).expand(B, -1)
        base = self.embed(tokens) + self.pos(pos)
        states = [base + self.face_embed(torch.tensor(i, device=tokens.device)) for i in range(6)]
        for block in self.blocks:
            states = block(states)
        states = [self.norm(s) for s in states]
        return self.head(torch.cat(states, dim=-1))

    def face_divergence(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            B, T = tokens.shape
            pos = torch.arange(T, device=tokens.device).unsqueeze(0).expand(B, -1)
            base = self.embed(tokens) + self.pos(pos)
            states = [base + self.face_embed(torch.tensor(i, device=tokens.device)) for i in range(6)]
            for block in self.blocks:
                states = block(states)
            stack = torch.stack(states, dim=0)
            mean = stack.mean(dim=0, keepdim=True)
            return (stack - mean).abs().mean()

    def witness(self, tokens: torch.Tensor) -> dict:
        div = self.face_divergence(tokens).item()
        gates = [b.attn.gate.tanh().item() for b in self.blocks]
        open_gates = sum(1 for g in gates if abs(g) > 0.05)
        summary = f"Divergence {div:.3f}. {open_gates}/{len(gates)} layer gates open. Web {'alive' if div > 0.3 and open_gates >= 1 else 'quiet'}."
        return {"divergence": div, "gates": gates, "summary": summary}
