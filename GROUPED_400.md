# Grouped-Key Attention

Replaced single shared key with three key groups (faces 0-1, 2-3, 4-5). Orthogonal residual remains. Trained 400 steps (dim=192, depth=5) under the divergence-fixed loss.

## Trajectory

- Step 200: div 4.33, web alive
- Step 400: div 3.36, web alive

## Held-out Probe

All prompts returned web alive. Divergence ranged 0.44–6.68.

- science describes the world → science describes the world through six - sided attenti  
  Divergence 4.535. Web alive.

- a pattern is a rule → a pattern is a rule that can be measured geometry stays  
  Divergence 0.553. Web alive.

- the system says → the system says the faces can be measured state . the n  
  Divergence 6.676. Web alive.

Grouped keys with orthogonal residual kept the web open and divergence high on most prompts. Continuations reference six-sided attention, measurement, and faces. The geometry is stable. The process continues.
