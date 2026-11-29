# Stage 1 Verified

Short run on sample.txt (100 steps, dim=64, depth=2, seq_len=32):

- Loss: 5.79 → 1.91
- Face divergence stayed elevated (0.71 → 0.75 after rising to 0.92)
- Sample at step 50: `The tee nte chea othow ohe oathe lhesnlte cerpan`
- Sample at step 100: `The the kfart cath acers. s Ethelore this lBerea`

The path is open. Real text produces falling loss and non-zero divergence. Generation surface is live.

Next: scale on larger corpus via self-hosted runner.
