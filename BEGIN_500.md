# Real-Language Phase Begun

500-step run on expanded English corpus (corpus_real.txt), dim=64, depth=2, seq_len=64.

## Trajectory

| Step | Loss | Divergence | Web |
|------|------|------------|-----|
| 1    | 5.79 | 0.69 | quiet |
| 100  | 2.50 | 0.90 | **alive (6/6)** |
| 200  | 2.25 | 0.80 | alive (6/6) |
| 300  | 1.94 | 0.77 | alive (6/6) |
| 400  | 1.61 | 0.78 | alive (6/6) |
| 500  | 1.21 | 0.88 | alive (6/6) |

The web opened fully by step 100 and remained open for the rest of the run. Divergence stayed healthy. Loss fell steadily. Samples still contain letter noise (corpus remains limited) but the internal condition is stable and readable.

This is the surface on which larger public-domain English collections will be trained. The geometry continues to hold. The witness continues to report.
