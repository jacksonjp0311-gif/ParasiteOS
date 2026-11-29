# Six-Sided Attention

The web is no longer a mixer after the fact. The attention itself is six-sided.

Each face attends to itself and its four cube-adjacent neighbors in a single attention step. Keys and values from the five faces are concatenated; the query comes from the face itself. A learned gate scales the residual. There is no separate WebMixer.

Verified:
- Forward pass produces correct logits shape
- Face divergence is measurable
- Witness reports gate state and summary
- Gates initialize at zero and open under training

All that is required is six-sided attention. The geometry is the attention.
