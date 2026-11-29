"""Mind report: the six-face geometry speaking about itself.

Runs a prompt through the model and emits both the generated text
and the full witness receipt of the internal web.
"""

from __future__ import annotations

import argparse
import json

import torch

from generate import generate
from six_face_web_transformer import SixFaceWebTransformer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--prompt", type=str, default="The system looks inside and ")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SixFaceWebTransformer(
        vocab_size=256, dim=args.dim, depth=args.depth, heads=4, max_len=128
    ).to(device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    text = generate(model, args.prompt, max_new=32, temperature=0.7)
    tokens = torch.tensor([[ord(c) % 256 for c in args.prompt]], dtype=torch.long, device=device)
    receipt = model.witness(tokens)

    print("GENERATED:")
    print(text)
    print("\nINTERNAL RECEIPT:")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
