---
name: basalt-benchmark
description: >-
  Run basalt-bench, submit community benchmark rows, and validate docs/community
  with tools/check_benchmarks.py. Use when measuring decode/prefill, producing
  community runs, or checking ABBA evidence hygiene for performance claims.
---

# Benchmark Basalt

Primary docs: [docs/community.md](../../docs/community.md), [docs/configuration/diagnostics.md](../../docs/configuration/diagnostics.md), [CONTRIBUTING.md](../../CONTRIBUTING.md) (benchmark hygiene and evidence).

`basalt-bench` is built with the engine (`bin/basalt-bench`). Run it from the repository root so it finds `data/bench`, or pass `--fixtures DIR`.

## Community run (submitter row)

GPUs must be free (stop any `basalt serve`). Then:

```sh
bin/basalt-bench --community --model PACK --submitter YourName
```

- `--submitter` is required (one name, no spaces, up to 40 characters).
- Writes `docs/community/runs/<model>/<id>.json`. Review the file before committing.
- After hand edits: `python3 tools/check_benchmarks.py --fix docs/community`.
- CI community workflow runs the same checker without `--fix`.

Hardware-only printout: `bin/basalt-bench --hardware`.

Optional: `--community-dir DIR` to write under another community folder that holds `runs/`.

## Evidence rules (performance PRs)

From CONTRIBUTING, every performance claim needs verifiable ABBA evidence:

- Exact candidate and baseline revisions
- Command and configuration
- Four measurements in run order (ABBA), same session
- GPU power limit and pinned expert placement
- Raw output or a durable artifact link

Report ms per decode window and passes/s from `basalt-bench`, not only tok/s (drafting luck moves tok/s). State the power limit on every number. Prefill gains must not cost decode; show a decode number with every prefill change.

## Quality / KLD

Changed numerics need the [quality suite](../../docs/precision/quality-suite.md) against the model's BF16 reference (`basalt-bench --quality REF.safetensors`; `--kld --kld-base FILE` for the wikitext KLD gate). Do not claim ABBA or KLD validation complete without verifiable run evidence tied to the candidate and baseline revisions ([AGENTS.md](../../AGENTS.md)).
