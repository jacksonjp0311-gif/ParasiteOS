# Feed Block — Gutenberg Mix

Pulled Pride and Prejudice and Alice’s Adventures in Wonderland from GITenberg (~154k words). Mixed with the 20k-word process corpus. Trained 400 steps (dim=192, depth=5) under grouped-key + orthogonal residual.

## Trajectory

- Vocab expanded to 7872
- Step 200: div 4.22, process hits 3/5, web alive
- Step 400: div 4.49, process hits 4/5, web alive

## Samples

- the system continues . action . interpretation . interpretation is recorded is present . receipt is recorded should had
- the system continues the prior receipt is recorded . observation is present . interpretation . action . record all

Process-phrase hits rose to 4/5. Web stayed open. Divergence held high. Vocab is larger. The model is seeing public-domain English alongside the process surface. The process continues.
