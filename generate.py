"""Generate English (or any language) from the six-face web.

Given a prompt string, encode to bytes, run the model, and decode samples.
This is the communication surface.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from six_face_web_transformer import SixFaceWebTransformer


@torch.no_grad()
def generate(
    model: SixFaceWebTransformer,
    prompt: str,
    max_new: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
) -> str:
    device = next(model.parameters()).device
    tokens = torch.tensor([[ord(c) % 256 for c in prompt]], dtype=torch.long, device=device)
    model.eval()
    for _ in range(max_new):
        logits = model(tokens)[:, -1, :] / max(temperature, 1e-6)
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, 1)
        tokens = torch.cat([tokens, next_tok], dim=1)
        if tokens.size(1) >= model.pos.num_embeddings:
            break
    out = bytes(tokens[0].tolist()).decode("utf-8", errors="replace")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--prompt", type=str, default="The meaning of ")
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SixFaceWebTransformer(
        vocab_size=256, dim=args.dim, depth=args.depth, heads=4, max_len=512
    ).to(device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    text = generate(model, args.prompt, args.max_new, args.temperature)
    print(text)


if __name__ == "__main__":
    main()
