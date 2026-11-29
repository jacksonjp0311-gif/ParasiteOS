# Divergence Fix Executed

Added auxiliary loss term that penalizes low face divergence. Six-sided model (dim=160, depth=4) trained 400 steps on the QA + super language mix with div-weight=0.15.

## Trajectory

- Step 1: loss 5.93, div 0.73
- Step 200: loss 1.79, div 0.73, web alive
- Step 400: loss 1.08, div 1.16, web alive

## QA Probe

- Q: what is a face  
  A: what is a face a history of a gate values a checkpoint and rules that survives  
  W: Divergence 1.016. 4/4 gates open. Web alive.

- Q: when is the web alive  
  A: when is the web alive when prediction collapses the continuation fragments is high the later run can  
  W: Divergence 1.130. 4/4 gates open. Web alive.

- Q: the system continues  
  A: the system continues with clear english across domains that holds across many topics of pattern  
  W: Divergence 1.171. 4/4 gates open. Web alive.

The auxiliary term held divergence high and the web alive through the full run. Language continuations remain multi-word. The geometry no longer collapses under this training pressure. Next: longer runs and broader data under the same fixed loss.
