# State

- `--tree-nodes auto` uses throughput feedback from ordinary decode windows only; no alternate-cap probe windows, no extra benchmark/task windows. Blocks of 32 windows (changed from 8 after 30 cap changes in 273 windows): tokens advanced / (draft + verify ms), compared with the previous block. Starts at 32, initial step 4 down, 3% deadband, reverse/halve on regression, refine step inside deadband, rebaseline on ≥20-point acceptance shift. Manual 16..64 stays fixed. Heuristic, no exact-optimum claim.
- Candidate `bin/basalt` SHA-256 `0a6d04c09695426dbd1ca026e09ab25342aa5d011fdf66b6b18dadf45264e75d` (dirty tree, museglimmer-only build).
- CPU checks pass: targeted controller test 16/16, Muse Glimmer CPU 9/9, flag generation and CTests 2/2. Evidence `.state/test-results/compute-pr-prep/auto-32window-cpu/`.
- One `auto`-only GPU `conv` smoke on the candidate worktree engine: 173.13 tok/s, 1155 tokens, 273 windows, 8 cap-change lines each `32 windows` (max `floor(273/32)`), no spill/errors. 16 s. No fixed-cap comparison or parity. Evidence `.state/test-results/compute-pr-prep/auto-passive-smoke-32window/summary.md`. Prior 8-window smoke (30 changes) preserved at `auto-passive-smoke/`. Service restored and healthy. No commit/push/PR.

## Decisions

- Auto uses ordinary decode windows only; no candidate-cap probes. Throughput-feedback controller above, not acceptance thresholds.
- Prior acceptance-threshold tuner is superseded; its evidence is historical at `auto-passive-cpu-acceptance-historical/` and `auto-passive-smoke-acceptance-historical/`.

## Next

- No further GPU tests unless requested.
- Evidence: `.state/test-results/compute-pr-prep/pr-prep.md`.
