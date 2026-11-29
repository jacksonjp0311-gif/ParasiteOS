"""Six-Face Web Transformer.

Each of the six faces is an independent transformer residual stream.
Information crosses the web at cube-adjacent edges via a gated mixer.
No lateral-only flow: every face reads its four neighbors.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


CUBE_ADJACENCY: List[List[int]] = [
    [1, 2, 3, 4],  # top
    [0, 2, 5, 3],  # front
    [0, 1, 5, 4],  # left
    [0, 4, 5, 1],  # right
    [0, 3, 5, 2],  # back
    [1, 2, 3, 4],  # bottom
]

FACE_NAMES = ["top", "front", "left", "right", "back", "bottom"]


class FaceBlock(nn.Module):
    """Standard transformer block for one face."""

    def __init__(self, dim: int, heads: int, ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.attn(h, h, h)
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x


class WebMixer(nn.Module):
    """Gated aggregation from cube-adjacent neighbor faces."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, face_states: List[torch.Tensor], face_idx: int) -> torch.Tensor:
        neighbors = [face_states[j] for j in CUBE_ADJACENCY[face_idx]]
        agg = torch.stack(neighbors, dim=0).mean(dim=0)
        return self.gate.tanh() * self.proj(agg)


class SixFaceWebTransformer(nn.Module):
    """Six residual streams webbed across cube adjacency."""

    def __init__(self, vocab_size: int, dim: int = 256, depth: int = 4, heads: int = 8, max_len: int = 512, dropout: float = 0.0, web_every: int = 1):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.web_every = web_every
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.face_embed = nn.Embedding(6, dim)
        self.faces = nn.ModuleList([nn.ModuleList([FaceBlock(dim, heads, dropout=dropout) for _ in range(depth)]) for _ in range(6)])
        self.mixers = nn.ModuleList([WebMixer(dim) for _ in range(6)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim * 6, vocab_size)

    def forward(self, tokens: torch.Tensor, return_faces: bool = False):
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device).unsqueeze(0).expand(B, -1)
        base = self.embed(tokens) + self.pos(pos)
        states = [base + self.face_embed(torch.tensor(i, device=tokens.device)) for i in range(6)]
        for layer in range(self.depth):
            states = [self.faces[i][layer](states[i]) for i in range(6)]
            if (layer + 1) % self.web_every == 0:
                states = [states[i] + self.mixers[i](states, i) for i in range(6)]
        states = [self.norm(s) for s in states]
        if return_faces:
            return states
        return self.head(torch.cat(states, dim=-1))

    @torch.no_grad()
    def inspect_faces(self, tokens: torch.Tensor):
        return self.forward(tokens, return_faces=True)

    @torch.no_grad()
    def face_divergence(self, tokens: torch.Tensor):
        states = self.inspect_faces(tokens)
        diffs = [(states[i] - states[j]).abs().mean() for i in range(6) for j in range(i + 1, 6)]
        return torch.stack(diffs).mean()

    @torch.no_grad()
    def witness(self, tokens: torch.Tensor) -> dict:
        """Full internal receipt of the six-face geometry."""
        states = self.inspect_faces(tokens)
        gates = {FACE_NAMES[i]: float(self.mixers[i].gate.tanh().item()) for i in range(6)}
        norms = {FACE_NAMES[i]: float(states[i].norm(dim=-1).mean().item()) for i in range(6)}
        influences = {}
        for i in range(6):
            full = self.mixers[i](states, i)
            infl = []
            for j in CUBE_ADJACENCY[i]:
                states_abl = list(states)
                states_abl[j] = torch.zeros_like(states[j])
                abl = self.mixers[i](states_abl, i)
                delta = float((full - abl).abs().mean().item())
                infl.append({"neighbor": FACE_NAMES[j], "delta": round(delta, 6)})
            total = sum(x["delta"] for x in infl) or 1.0
            for x in infl:
                x["pct"] = round(100.0 * x["delta"] / total, 1)
            influences[FACE_NAMES[i]] = infl
        div = float(self.face_divergence(tokens).item())
        active = sum(1 for g in gates.values() if abs(g) > 0.01)
        summary = f"Divergence {div:.3f}. {active}/6 gates open. Web {'alive' if active >= 3 else 'quiet'}."
        return {
            "face_divergence": round(div, 6),
            "gates": gates,
            "face_norms": norms,
            "neighbor_influences": influences,
            "summary": summary,
        }


def demo(device: Optional[str] = None) -> None:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SixFaceWebTransformer(vocab_size=1000, dim=128, depth=2, heads=4).to(device)
    tokens = torch.randint(0, 1000, (2, 16), device=device)
    logits = model(tokens)
    faces = model.inspect_faces(tokens)
    div = model.face_divergence(tokens)
    print(f"device: {device}")
    print(f"logits: {tuple(logits.shape)}")
    print(f"faces: {[tuple(f.shape) for f in faces]}")
    print(f"face divergence: {div.item():.6f}")
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    demo()
