# Anti-Repetition Evolution

Added two techniques from the training exploration:

1. Wider repeat penalty at generation time (`repeat_penalty=1.25–1.3`, `repeat_last_n=32–48`).
2. Light unlikelihood term against the most frequent token in the batch context during training.

Trained 400 steps on the heavier teaching + Language Atlas mix (dim=128, depth=3).

## Samples

- Step 200: `the system continues - - # investigation this ; no independent scientific . do not prove a by a`
- Step 400: `the system continues the evidence that two and the system language lacks is claimed for l4 \` and are`
- Post-train: `the system continues the faces are the question of quantification does not silently fill unknown } and`
- Post-train: `language is claimed for presuppositions or individual distribution one alternative explanation 41 and overlapping existing and`

## Witness

6/6 gates open at sample points. Divergence stayed healthy.

Samples are more diverse than pure "the" repetition. Atlas-related tokens appear inside multi-word sequences. The web stayed open. The language surface is less collapsed under the anti-repetition pressure. Evolution continues.
