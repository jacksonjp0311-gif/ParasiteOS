"""Anti-repetition training and generation for ParasiteOS.

Adds:
- Wider repeat penalty at generation time
- Light unlikelihood against recently frequent tokens during training
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from six_face_web_transformer import SixFaceWebTransformer


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text.lower())


class WordDataset(Dataset):
    def __init__(self, path: str, seq_len: int, stoi: dict[str, int]):
        raw = Path(path).read_text(encoding="utf-8", errors="ignore")
        tokens = tokenize(raw)
        ids = [stoi.get(t, 0) for t in tokens]
        self.seq_len = seq_len
        self.data = ids

    def __len__(self) -> int:
        return max(1, len(self.data) - self.seq_len - 1)

    def __getitem__(self, i: int):
        x = torch.tensor(self.data[i : i + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.data[i + 1 : i + 1 + self.seq_len], dtype=torch.long)
        return x, y


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(ys)


def build_vocab(path: str):
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    tokens = tokenize(raw)
    uniq = sorted(set(tokens))
    stoi = {t: i + 1 for i, t in enumerate(uniq)}
    itos = {i: t for t, i in stoi.items()}
    itos[0] = "<unk>"
    return stoi, itos


@torch.no_grad()
def generate_words(
    model, stoi, itos, prompt: str,
    max_new: int = 20, temperature: float = 0.8,
    repeat_penalty: float = 1.2, repeat_last_n: int = 64,
):
    device = next(model.parameters()).device
    ids = [stoi.get(t, 0) for t in tokenize(prompt)]
    model.eval()
    for _ in range(max_new):
        x = torch.tensor([ids[-64:]], dtype=torch.long, device=device)
        logits = model(x)[:, -1, :].clone() / max(temperature, 1e-6)
        window = ids[-repeat_last_n:]
        counts = Counter(window)
        for tok, cnt in counts.items():
            if tok < logits.size(-1) and cnt > 0:
                logits[0, tok] /= (repeat_penalty ** min(cnt, 4))
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1).item()
        ids.append(nxt)
    return " ".join(itos.get(i, "<unk>") for i in ids)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out-dir", type=str, default="runs/anti_rep")
    p.add_argument("--sample-every", type=int, default=200)
    p.add_argument("--unlikelihood", type=float, default=0.1)
    args = p.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    stoi, itos = build_vocab(args.data)
    vocab = len(stoi) + 1
    print(f"vocab={vocab}")

    ds = WordDataset(args.data, args.seq_len, stoi)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=True)
    model = SixFaceWebTransformer(
        vocab_size=vocab, dim=args.dim, depth=args.depth, heads=4, max_len=args.seq_len + 16
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    it = iter(loader)
    history = []
    model.train()
    for step in range(1, args.steps + 1):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        ce = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))

        with torch.no_grad():
            flat = x.reshape(-1)
            mode = torch.mode(flat).values.item()
        log_probs = F.log_softmax(logits, dim=-1)
        ul = -torch.log(1 - torch.exp(log_probs[:, :, mode].clamp(max=-1e-6))).mean()
        loss = ce + args.unlikelihood * ul

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0 or step == 1:
            div = model.face_divergence(x).item()
            rec = {"step": step, "loss": round(loss.item(), 4), "ce": round(ce.item(), 4), "face_divergence": round(div, 6)}
            history.append(rec)
            print(json.dumps(rec))

        if step % args.sample_every == 0:
            sample = generate_words(
                model, stoi, itos, "the system continues",
                max_new=16, temperature=0.7,
                repeat_penalty=1.25, repeat_last_n=32,
            )
            print(f"SAMPLE {step}: {sample}")
            receipt = model.witness(x[:1])
            print("WITNESS:", receipt["summary"])

    torch.save(
        {"model": model.state_dict(), "stoi": stoi, "itos": itos, "vocab": vocab},
        os.path.join(args.out_dir, "anti_rep.pt"),
    )
    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print("saved")


if __name__ == "__main__":
    main()
