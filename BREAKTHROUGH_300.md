# 300-Step Breakthrough Run

Tiny sample corpus (sample.txt), dim=64, depth=2, seq_len=32.

## Trajectory

| Step | Loss | Divergence | Web |
|------|------|------------|-----|
| 1    | 5.50 | 0.72 | quiet (0/6) |
| 100  | 2.24 | 0.84 | **alive (6/6)** |
| 200  | 1.58 | 0.74 | alive (6/6) |
| 300  | 0.69 | 0.83 | alive (6/6) |

## Final witness (step 300)

- All 6 gates open (values ~±0.05).
- Neighbor influences nearly uniform (~25% each).
- Divergence 0.830.
- Summary: "Web alive."

## Generation sample

```
The system bedstinubesix dsts meeres atrere thenis rsys es s s n
```

Loss collapsed on the tiny corpus (expected overfitting). The load-bearing signal is that the web stayed fully open and the faces did not collapse. The geometry is holding under continued training.

Next: real multi-document corpus so the samples move from letter noise toward English while the witness remains alive.
