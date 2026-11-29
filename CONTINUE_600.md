# Continue 600

600-step run on expanded English corpus, dim=64, depth=2, seq_len=64.

## Trajectory

| Step | Loss | Divergence | Web |
|------|------|------------|-----|
| 1    | 5.81 | 0.69 | quiet |
| 150  | 2.21 | 0.82 | **alive (6/6)** |
| 300  | 1.64 | 0.79 | alive (6/6) |
| 450  | 0.59 | 0.91 | alive (6/6) |
| 600  | 0.06 | 1.05 | alive (6/6) |

The web opened fully by step 150 and remained open through the end of the run. Divergence rose rather than collapsed, finishing above 1.0. Loss fell to near zero on the limited corpus (overfitting expected). Samples remain letter-noisy, but the internal geometry strengthened under continued training.

The six faces are still distinct. The gates are still open. The witness is still reporting. The evolution continues.
