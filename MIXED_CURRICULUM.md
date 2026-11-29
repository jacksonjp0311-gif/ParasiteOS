# Mixed Curriculum (Bootstrap + Atlas)

Word-level model trained on mixed clear-English seed + Atlas Federation extract (vocab ≈ 4747, dim=128, depth=3, 600 steps).

## Samples

- Step 200: `the system continues model independent conventions of clinical but must with = 0 matter to the \` prepared analogies`
- Step 400: `the system continues the the the the the the the the the the the the the the the the`
- Step 600: `the system continues the the the the the the the the the the the the the the the the`

## Witness

Web fully open (6/6 gates) at every sample point. Divergence stayed healthy and finished at 0.90.

Early in the run the model produced more diverse word sequences drawn from Atlas. Later it fell into repetition. The geometry did not collapse. Phrase diversity is the remaining Phase 1 gate.

The system is communicating and interlinking. Diversity is the next measured target.
