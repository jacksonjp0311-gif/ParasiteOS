"""Breakthrough training loop for ParasiteOS.

Resumes from checkpoint, trains on real text, emits witness receipts,
and tracks whether the six faces are specializing over time.
The goal is sustained English continuation while the web remains inspectable
and non-collapsed.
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
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--sample-every", type=int, default=200)
    p.add_argument("--witness-every", type=int, default=100)
    args = p.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    ds = ByteTextDataset(args.data, seq_len=args.seq_len)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_byte, drop_last=True
    )

    model = SixFaceWebTransformer(
        vocab_size=256, dim=args.dim, depth=args.depth,
        heads=4, max_len=args.seq_len + 32
    ).to(device)

    if args.resume and Path(args.resume).exists():
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"resumed from {args.resume}")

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

        if step % 50 == 0 or step == 1:
            div = model.face_divergence(x).item()
            rec = {
                "step": step,
                "loss": round(loss.item(), 4),
                "face_divergence": round(div, 6),
            }
            history.append(rec)
            print(json.dumps(rec))

        if step % args.witness_every == 0:
            receipt = model.witness(x[:1])
            print("WITNESS:", receipt["summary"])
            with open(os.path.join(args.out_dir, f"witness_{step}.json"), "w") as f:
                json.dump(receipt, f, indent=2)

        if step % args.sample_every == 0:
            sample = generate(model, "The system continues ", max_new=64, temperature=0.7)
            print(f"SAMPLE {step}: {sample[:300]}")

    ckpt = os.path.join(args.out_dir, "breakthrough.pt")
    torch.save(model.state_dict(), ckpt)
    with open(os.path.join(args.out_dir, "breakthrough_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"saved {ckpt}")


if __name__ == "__main__":
    main()
