# Training Results — ParasiteOS

Synthetic token stream (vocab=256, seq_len=32), 200 steps, dim=128, depth=2, heads=4, batch=16, CPU.

## Key metrics

| Step | Loss | Face Divergence |
|------|------|-----------------|
| 1    | 5.7402 | 0.683877 |
| 100  | 5.6072 | 0.887373 |
| 200  | 5.5761 | 0.913936 |

Final held-out face divergence: **0.914173**

## Observations

- Face divergence rose ~34% from initialization. Faces are separating rather than collapsing into correlated copies.
- Gates moved off zero (mix of positive and negative values per face). Individual faces are learning different web pull strengths.
- Loss approached the uniform baseline (~5.545 for vocab=256) as expected on pure random data. The signal of interest is the rising divergence, not absolute loss.

Geometry is earning its keep at this scale. Next is real language data on a self-hosted runner.
