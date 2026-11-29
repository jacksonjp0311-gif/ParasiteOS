"""Language training entry for ParasiteOS.

Uses byte-level text. Logs divergence, gates, and a short generation sample.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import ByteTextDataset, collate_byte
from generate import generate
from six_face_web_transformer import SixFaceWebTransformer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True, help="Path to .txt file or directory of .txt")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--sample-every", type=int, default=100)
    args = p.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    ds = ByteTextDataset(args.data, seq_len=args.seq_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_byte, drop_last=True)

    model = SixFaceWebTransformer(
        vocab_size=256, dim=args.dim, depth=args.depth, heads=4, max_len=args.seq_len + 16
    ).to(device)
    if args.checkpoint and Path(args.checkpoint).exists():
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    it = iter(loader)
    model.train()

    for step in range(1, args.steps + 1):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 20 == 0 or step == 1:
            div = model.face_divergence(x).item()
            rec = {"step": step, "loss": round(loss.item(), 4), "face_divergence": round(div, 6)}
            history.append(rec)
            print(json.dumps(rec))

        if step % args.sample_every == 0:
            sample = generate(model, "The ", max_new=48, temperature=0.7)
            print(f"SAMPLE step {step}: {sample[:200]}")

    torch.save(model.state_dict(), os.path.join(args.out_dir, "language.pt"))
    with open(os.path.join(args.out_dir, "language_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"saved to {args.out_dir}/language.pt")


if __name__ == "__main__":
    main()
