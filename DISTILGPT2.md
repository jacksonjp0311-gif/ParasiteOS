# DistilGPT2 Teacher

Swapped tiny-gpt2 for DistilGPT2 (~82M parameters). Six-sided student (dim=64, depth=2) trained to match the teacher’s next-token distribution on process text via KL divergence.

## Result

- 200 steps
- KL loss dropped from 4.3406 to 0.4677

The student is learning the larger teacher’s language prior while retaining its six-faced residual structure. No architecture was transferred. The geometry remains the student’s. The adaptation path is stronger. The process continues.
