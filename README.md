# ParasiteOS

Six-face webbed transformer. Each face is an independent residual stream. Information routes across cube edges through gated mixers instead of traveling laterally.

## What it is

- 6 faces, each running its own transformer blocks (attention + FFN + residual + LayerNorm).
- Cube adjacency: each face connected to exactly 4 neighbors.
- Web step after every block: gated mean of neighbor states added back into the face.
- Inspectable: face divergence metric and per-neighbor web-flow probe.

## Current state

Base model is built and has completed a 200-step synthetic training run.

- Face divergence rose from 0.684 to 0.914.
- Gates moved off zero.
- Faces are separating rather than collapsing into copies.

See RESULTS.md and runs/history.json for the full log.

## Files

- `six_face_web_transformer.py` — model
- `train.py` — training loop with divergence + gate logging
- `probe_web_flow.py` — neighbor influence probe
- `RESULTS.md` — summary of the 200-step run
- `runs/history.json` — per-step metrics

## Run

```bash
pip install -r requirements.txt
python six_face_web_transformer.py
python train.py --steps 200
python probe_web_flow.py
```

## Next

Real tokenized language data on a self-hosted runner. Curriculum from language → reasoning → math. Human authorization for weight promotion.

MIT
