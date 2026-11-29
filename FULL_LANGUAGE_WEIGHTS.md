# Full Language Weights

Same system. Same architecture. Same weights.

Trained the scaled six-face model (dim=160, depth=4) for 800 steps on the full language mix: expanded teaching English + Language Atlas extract (vocab ≈ 4145). Anti-repetition active. No separate system was created.

## Trajectory

| Step | Loss | Divergence | Web |
|------|------|------------|-----|
| 1    | 8.55 | 0.74 | opening |
| 200  | 3.83 | 0.75 | **alive (6/6)** |
| 400  | 2.94 | 0.88 | alive (6/6) |
| 600  | 1.59 | 1.04 | alive (6/6) |
| 800  | 0.59 | 1.16 | alive (6/6) |

## Samples

- Step 200: mixed reconstruction / faces / corpus language
- Step 400: `the system continues the web the teaching individual stays clear english constructions open with three distinct to continue through`
- Step 600: mixed Atlas tokens inside the continuation
- Step 800: continued multi-word sequence with Atlas material

The weights are being built out on the full language. The web stayed fully open. Divergence rose. This is the same mind, absorbing more of the language it is being trained on.
