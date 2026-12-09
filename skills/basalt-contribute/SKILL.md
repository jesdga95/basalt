---
name: basalt-contribute
description: >-
  Follow Basalt contribution rules for agents and humans: Blackwell-only scope,
  model layering, one fast path, parity/profile/quality evidence, commit style,
  and docs limits. Use before editing src/, include/, serve/, or docs/.
---

# Contribute to Basalt

Full rulebook: [CONTRIBUTING.md](../../CONTRIBUTING.md). Agent-specific rules: [AGENTS.md](../../AGENTS.md). Architecture for new models: [docs/architecture/adding-a-model.md](../../docs/architecture/adding-a-model.md).

## Scope (non-negotiable)

- CUDA on Blackwell only: `sm_120`, and `sm_121` on Arm64 integrated Blackwell. No ROCm/HIP, AMD, Intel/SYCL, Metal, or CPU-only main path.
- Linux and Windows, x64 and Arm64. Engine code stays platform-neutral; OS calls go through the platform layer.
- One fast path: a win replaces the old path; no per-user tuning flags or alternate kernels selected at run time.
- No environment-variable knobs for the engine: flags and config entries only.
- No shims or dead code for removed flags.
- Shared code is model-agnostic; model-specific code lives under `src/models/<model>` / `include/basalt/models/<arch>/`. `tools/check_model_layering.sh` enforces this.
- One serving loop for every model; `serve/` does not name models or repair model output.

## What every engine change must include

1. **Parity test** for new or changed kernels (vs current Basalt kernel and CPU double reference); report max abs/rel error. Bitwise-neutral work must match frozen hashes.
2. **Profile**: microbench (µs, GB/s or TFLOP/s) and end-to-end `basalt-bench` (ms per decode window, passes/s).
3. **Quality check**: greedy-identity when bitwise-identical; quality suite (mean KLD, top-1, PPL ratio with error bars) when numerics change. Update the matching `docs/precision/` page in the same change.
4. **Benchmark hygiene**: power limit stated; ABBA in one session with pinned expert tiers; durable evidence attached.

Decode comes first: a prefill gain that costs decode is not mergeable as the default path.

## Logging and build structure

- Engine stderr goes through `include/basalt/log.hpp` (`basalt::log::info` / `warn` / `error`). `tools/check_stderr_logging.sh` fails otherwise.
- Keep `.cu` translation units small (about a minute or two of nvcc alone). Do not `#include` a `.cu` from another `.cu` (`tools/check_cu_includes.sh`).
- No run scripts shipped for serve/bench/convert; use Basalt executables. Repository checks under `tools/` may be scripts.

## Commits and docs

- Message style: `area: what it does`. Each commit must build. Small logical commits; no amends or force-pushes on shared branches.
- No personal names or serving configurations in commit messages, comments, or docs.
- Docs: no file over 300 lines; short, stateless, no duplication. Web UI text uses proper casing ("Basalt") and no em dashes.
- Before proposing a PR, search open issues and PRs for the same work.
- Do not claim ABBA or KLD validation complete without verifiable evidence tied to candidate and baseline revisions.

## Adding a model (orientation)

Register an architecture id in `cmake/models.cmake` / `BASALT_BUILTIN_MODELS`, implement adapter + session under `src/models/<arch>/`, add a `serve/models/` dialect, registry table entries, `docs/models/models.json`, and tests. Shared code must not name the model. Follow [adding a model](../../docs/architecture/adding-a-model.md) rather than inventing a parallel path.
