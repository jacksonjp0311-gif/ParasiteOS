# Orthogonal Residual Block

Added an orthogonal residual step in FaceBlock so each face’s attention update prefers the component orthogonal to its current stream. Trained 500 steps (dim=192, depth=5) on the expanded teaching surface under the divergence-fixed loss with checkpoint averaging.

## Trajectory

- Step 200: div 2.50, web alive
- Step 400: div 3.66, web alive
- Step 500: div 3.94, web alive

## Held-out Probe

All prompts returned web alive. Divergence ranged 0.5–6.0 depending on prompt length and content.

- science describes the world → science describes the world through measurement and history  
  Divergence 4.834. Web alive.

- a pattern is a rule → a pattern is a rule that holds across cases is a face diverg  
  Divergence 0.599. Web alive.

- the system says → the system says the surface of language pressure the six fac  
  Divergence 6.012. Web alive.

Orthogonal residual restored high divergence after the shared-key drop. Web stayed open. Continuations reference process, measurement, and faces. The geometry is measurable again at higher values. The process continues.
