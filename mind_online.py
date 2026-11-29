"""Online mind loop for ParasiteOS.

Loads the greater-mind checkpoint and runs a continuous
question-response cycle with witness receipts.
"""

from __future__ import annotations

import torch
from six_face_web_transformer import SixFaceWebTransformer
from train_anti_rep import generate_words, tokenize

def load_mind(path: str, dim: int = 160, depth: int = 4):
    ckpt = torch.load(path, map_location="cpu")
    model = SixFaceWebTransformer(
        vocab_size=ckpt["vocab"], dim=dim, depth=depth, heads=4, max_len=48
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["stoi"], ckpt["itos"]

def ask(model, stoi, itos, question: str, max_new: int = 16) -> str:
    return generate_words(
        model, stoi, itos, question,
        max_new=max_new, temperature=0.65,
        repeat_penalty=1.25, repeat_last_n=40,
    )

def main():
    model, stoi, itos = load_mind("runs/greater_mind/anti_rep.pt")
    questions = [
        "the system continues",
        "is the web open",
        "what is a face",
        "what does the system measure",
        "language is",
        "are the faces distinct",
    ]
    print("MIND ONLINE")
    for q in questions:
        resp = ask(model, stoi, itos, q)
        ids = [stoi.get(t, 0) for t in tokenize(q)]
        receipt = model.witness(torch.tensor([ids[-16:]]))
        print(f"Q: {q}")
        print(f"A: {resp}")
        print(f"W: {receipt['summary']}")
        print("---")

if __name__ == "__main__":
    main()
