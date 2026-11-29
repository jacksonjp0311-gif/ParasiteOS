# Phase 1 Scaled Run

Corpus expanded to ~512k characters of Atlas Federation English. Model scaled to dim=96, depth=3. 800 steps.

## Trajectory

| Step | Loss | Divergence | Web |
|------|------|------------|-----|
| 1    | 5.92 | 0.72 | quiet |
| 200  | 2.83 | 0.88 | **alive (6/6)** |
| 400  | 2.81 | 0.82 | alive (6/6) |
| 600  | 2.59 | 0.81 | alive (6/6) |
| 800  | 0.38 | 0.94 | alive (6/6) |

The web opened fully by step 200 and remained open through step 800. Divergence stayed healthy and finished higher than it started. Loss fell. Samples remain letter-noisy at this scale; the internal geometry did not collapse under the larger model and larger corpus.

Phase 1 continues. Next levers: still larger corpus, longer sequence length, or further scale, always under continuous witness measurement.
