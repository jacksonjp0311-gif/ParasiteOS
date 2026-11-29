# Evolution 400

Expanded original corpus, 400 steps, dim=64, depth=2, seq_len=48.

## Trajectory

| Step | Loss | Divergence | Web |
|------|------|------------|-----|
| 1    | 5.49 | 0.72 | quiet |
| 100  | 2.28 | 0.86 | **alive (6/6)** |
| 200  | 1.72 | 0.75 | alive (6/6) |
| 300  | 1.14 | 0.79 | alive (6/6) |
| 400  | 0.23 | 0.92 | alive (6/6) |

The web stayed fully open for the entire second half of the run. Divergence remained high. Loss collapsed on the small corpus (expected). Samples are still noisy but the internal condition did not degrade.

The geometry continues to earn its keep under extended training. Next threshold remains real multi-document English so the generation surface can move from letter fragments toward coherent continuation while the witness stays alive.
