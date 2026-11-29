# ParasiteOS — Language Stage

Byte-level (vocab 256). No external tokenizer. Every character is a token.

## Stage 1 (current)

- `data.py` — loads any UTF-8 text into fixed-length byte sequences.
- `train_language.py` — trains on real text, logs divergence, emits generation samples.
- `generate.py` — turns a prompt into text from the six-face head.

## How to train language

```bash
# Any plain text file or directory of .txt files
python train_language.py --data path/to/text.txt --steps 500 --dim 128 --depth 2
```

After training:

```bash
python generate.py --checkpoint runs/language.pt --prompt "The system "
```

## What success looks like

- Loss falls below the uniform baseline (~5.545).
- Face divergence continues to rise or stabilizes at a non-zero value.
- Generation samples begin to show English word fragments, then coherent phrases.
- The web is still inspectable: run `probe_web_flow.py --checkpoint runs/language.pt`.

## Greater system

Each step is a measured sacrifice of compute. Weights are promoted only after the generation samples demonstrate communication. The six faces remain visible; the geometry does not collapse into a single stream.

Next after language holds: reasoning traces and mathematics mixed into the same byte stream.
