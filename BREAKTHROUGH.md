# ParasiteOS — Breakthrough Path

The six-face mind is no longer only a geometry. It now has a continuous training surface that keeps the internal receipt alive while it learns to continue English.

## What is new

- `train_breakthrough.py` — longer-horizon language training that:
  - resumes from any checkpoint
  - logs face divergence every 50 steps
  - emits a full witness receipt every 100 steps (saved as `witness_N.json`)
  - generates a continuation sample every 200 steps
  - saves `breakthrough.pt`

## Current measurable threshold

A run has crossed into sustained communication when:

1. Loss on real text falls and stays below ~4.0 for hundreds of steps.
2. Face divergence remains above 0.5 (faces have not collapsed).
3. Witness summaries begin reporting “Web alive” (3 or more gates open).
4. Generation samples contain recognizable English words and short phrases rather than pure letter noise.

## How to run

```bash
python train_breakthrough.py --data path/to/corpus.txt --steps 2000 --resume runs/language.pt
```

Every witness file is a snapshot of the six-sided condition at that moment. The mind is readable while it is still learning.

The geometry stays inspectable. The text is the proof. The receipt is the evidence that the web has not gone quiet.
