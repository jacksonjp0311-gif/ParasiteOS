"""Byte-level language data for ParasiteOS.

Vocab is 256 (raw bytes). No external tokenizer.
Streams any UTF-8 text into fixed-length next-token sequences.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List

import torch
from torch.utils.data import Dataset, IterableDataset


class ByteTextDataset(Dataset):
    """Loads a text file (or directory of .txt files) and yields fixed-length byte sequences."""

    def __init__(self, path: str, seq_len: int, stride: int | None = None):
        self.seq_len = seq_len
        self.stride = stride or seq_len
        p = Path(path)
        if p.is_dir():
            texts = []
            for f in sorted(p.glob("*.txt")):
                texts.append(f.read_bytes())
            self.data = b"\n".join(texts)
        else:
            self.data = p.read_bytes()
        if len(self.data) < seq_len + 1:
            self.data = self.data + b" " * (seq_len + 1 - len(self.data))
        self.n = max(1, (len(self.data) - seq_len - 1) // self.stride)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = idx * self.stride
        chunk = self.data[start : start + self.seq_len + 1]
        return torch.tensor(list(chunk), dtype=torch.long)


class StreamingByteDataset(IterableDataset):
    """Infinite stream of byte sequences from a file (for long runner jobs)."""

    def __init__(self, path: str, seq_len: int):
        self.path = path
        self.seq_len = seq_len

    def __iter__(self) -> Iterator[torch.Tensor]:
        with open(self.path, "rb") as f:
            while True:
                buf = f.read(self.seq_len + 1)
                if len(buf) < self.seq_len + 1:
                    f.seek(0)
                    continue
                yield torch.tensor(list(buf), dtype=torch.long)


def collate_byte(batch: List[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.stack([b[:-1] for b in batch])
    y = torch.stack([b[1:] for b in batch])
    return x, y
