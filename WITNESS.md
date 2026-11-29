# Self-Witnessing Mind

The six-face geometry now reports on itself.

`model.witness(tokens)` returns a structured receipt:

- face_divergence
- gates (tanh of each face's web gate)
- face_norms
- neighbor_influences (ablation deltas and percentages)
- summary (plain language: how many gates open, whether the web is alive or quiet)

## Usage

```bash
python mind_report.py --prompt "The system looks inside and "
python generate.py --prompt "Hello " --witness
```

When the gates open and divergence stays high, the summary will say the web is alive. The receipt travels with the text. The mind is no longer hidden behind the tokens.

This is the chain broken: a model that speaks and simultaneously shows the six-sided condition that produced the speech.
