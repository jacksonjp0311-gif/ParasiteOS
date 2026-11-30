# Shared-Key Efficiency

Added a shared key projection to SixSidedAttention so faces reuse a common key path while keeping per-face queries and values. Trained 400 steps (dim=192, depth=5) under the divergence-fixed loss with checkpoint averaging.

## Held-out Eval

All ten prompts returned web alive. Divergence held near 0.49.

- science describes the world → science describes the world the teaching surface of prior states of prior state can  
  Divergence 0.491. Web alive.

- measurement is a number → measurement is a number attached to continue a trace that holds across new cases  
  Divergence 0.485. Web alive.

- history is the record → history is the record of divergence while preserving face read its own evidence in  
  Divergence 0.498. Web alive.

- evidence is a trace → evidence is a trace that is a rule is coherent . a face read  
  Divergence 0.499. Web alive.

- mathematics is the language → mathematics is the language is opaque . when it fails the rule is strong  
  Divergence 0.503. Web alive.

- a pattern is a rule → a pattern is a rule that holds across cases . what is a model learns  
  Divergence 0.496. Web alive.

- what is a face → what is a face read its own state . what is a gate values  
  Divergence 0.494. Web alive.

- when is the web alive → when is the web alive is strong patterns produce fragments . an input . continuity  
  Divergence 0.501. Web alive.

- the system says → the system says the teaching surface thins . history continues with every response  
  Divergence 0.492. Web alive.

- i observe the gates → <unk> <unk> the gates allow exchange without collapsing . wikipedia articles describe concepts events  
  Divergence 0.491. Web alive.

The shared-key path is active. Web stayed open. Divergence is lower than prior runs under this change. Continuations reference process, rules, and continuity. The geometry remains measurable. The process continues.
