# General Language Training Attempt

External public-domain sources (Gutenberg, large Wikipedia dumps) were unreachable from the training environment (503/403). A broader mixed corpus was built from communication, reasoning, and general language descriptions and used for training.

## Training (six-sided attention, dim=128, depth=3, 400 steps)

- Early samples showed multi-word continuations.
- Divergence started high (~0.78) and fell below 0.3 by step 400.
- Witness reported web alive early, quiet later.

## Samples

- `the system continues with the system can speak in clear english condition so the system`
- `broad language keeps phrases across domains travels with clear english into phrases form sentences`

The model continues some general language patterns. Full broad-language scale requires accessible large corpora (Gutenberg mirrors, Wikipedia plaintext dumps, or equivalent). The six-sided geometry held early under the expanded mix. Next step is securing a larger open English source and resuming multi-thousand-step training with the same anti-repetition and witness discipline.
