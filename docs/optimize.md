# basalt-optimize

`basalt-optimize` is a Design-of-Experiments (DoE) parameter optimizer for Basalt. It probes the local machine and `.basalt` pack, anchors against `docs/community/runs/` benchmarks, prunes impossible configurations with `basalt --gpu-plan`, and sweeps valid parameters using Morris screening and Taguchi orthogonal arrays.

## Quick start

```bash
# Guided interactive mode (auto-discovers model, probes system, asks 2 questions)
./bin/basalt-optimize
.\bin\basalt-optimize.exe

# Fully autonomous one-command tune (saves basalt_config.json + report.html)
./bin/basalt-optimize /path/to/model.basalt --auto

# Instant 3-second probe-derived config (no benchmark runs)
./bin/basalt-optimize /path/to/model.basalt --instant-config basalt_config.json

# Plan-only preview (no GPU benchmark runs)
./bin/basalt-optimize /path/to/model.basalt --plan-only
```

## How it works

1. **System and pack probe**: Runs `basalt doctor --json`, `basalt-bench --hardware`, `basalt --list-flags`, `data/flags.toml`, `tools/model_file.py` metadata inspection, and `basalt --gpu-plan` across single-GPU, `peer`, `split`, and `pool` topologies. Runtime mode limits that the planner does not model (for example MXFP8 experts on `qwen4exp` reject `split`, and EXL3/STQ experts reject `peer` and `split`) remove those modes from the valid list before baseline matching and factor generation.
2. **Community baseline match**: Scores `docs/community/runs/` entries for the same model by GPU, VRAM, quant, RAM bandwidth, and topology to derive an expected throughput baseline and an anchor starting configuration. Results are filtered to the compatible topology (`single` when the pack fits in VRAM; valid multi-GPU modes otherwise); an empty filtered set is reported, not silently ignored.
3. **Anchor trial**: Runs the baseline anchor first. If all explicit `--target-*` constraints are already met (and `--exhaustive` is not set), it finishes early.
4. **Morris screening (`--screen`)**: Optional one-at-a-time trajectories (`mu*`, `sigma`) to identify active vs. inert knobs. Inert factors (zero effect across all elementary effects) are pinned at the anchor and active factors are ordered by effect size for the orthogonal array.
5. **Taguchi orthogonal array**: Selects the smallest orthogonal array (`L4`, `L8`, `L9`, `L12`, `L16`, `L25`, `L27`) whose column levels fit every active factor and whose columns cover as many factors as possible; overflow factors are pinned, never modulo-mapped. Prunes OOM/invalid combinations via `FitCache` (`basalt --gpu-plan`) before launching and verifies mapped orthogonality.
6. **Iterative refinement (`--iterate N`)**: Marks levels that failed 100% of `>= 2` trials as `OUT OF BOUNDS`, narrows wide numeric grids around top levels, and optionally confirms the predicted optimum (`--confirm` or `--full`).
7. **Context ceiling probe (`--probe-ceiling`)**: Tests the model's native max context (resolved from `*.context_length` in the pack, `docs/models/models.json`, or `largest_context` in `--gpu-plan`) first; if it fits, recommends the full native max. Otherwise it binary-searches down, shrinking only on confirmed `OOM` results and returning a recommended context with a 5% safety margin below the highest confirmed fit.

## Use-case runbooks

| Use case | Driver | Request shape | Objective |
| --- | --- | --- | --- |
| `single` | `basalt-bench` | `conv,struct,prose`, `pp16384` | Single-stream `tg_tps` |
| `max-context` | `basalt-bench` | `conv,struct`, `pp16384,65536` | `tg_tps` + ceiling probe |
| `agents` | `basalt serve` | 4 streams, 4k prompt, 75% prefix reuse | Aggregate `agg_tps` |
| `multi-user` | `basalt serve` | 8 streams, 1k prompt, 25% prefix reuse | Aggregate `agg_tps` |
| `all` | `bench` + `server` | Runs `single`, `max-context`, `agents` | All three sequentially |

## Swept factors and gating

Every factor is gated by `basalt --list-flags`, `data/flags.toml`, `basalt --gpu-plan`, and the pack's own sections:

- **Topology (`gpu_topology`, `gpu_share`)**: `single` plus valid multi-GPU modes (`peer`, `split`, and `pool` for server use cases), with automatic Blackwell main-GPU selection and VRAM-proportional `--gpu-share` ratios.
- **KV precision (`kv`)**: Filtered from `gpu_plan.kv.supported`. Under `--min-kv auto` (default), keeps near-lossless (`fp16`, `int8`, `fp8`) on 24–96+ GiB cards and automatically unlocks compact variants (`k8v4`, `nvfp4`) on 8–16 GiB cards or when needed to reach higher context.
- **Context (`max_context`)**: Adaptive grid from the use-case floor up to the model's native max context (capped by `--max-ctx` when non-zero, default `0` = model native max).
- **Hardware-adaptive RAM/VRAM knobs**: `vram_reserve_mib` (OS/VRAM-tier aware), `peer_exclusive` (on 32–64 GiB RAM multi-GPU), `ple_io` (pinned `direct` on 32 GiB RAM), and `resident_budget_gib` (auto-capped when host RAM is tight).
- **KV streaming (`kv_resident`)**: Swept when supported and the model is under VRAM pressure (`verdict == "ram"` or `max-context`); automatically omitted for `k8v4`/`k8v5`.
- **Speculation (`spec`, `drafter`, `draft_experts`, `suffix_draft`)**: `drafter` is included only when multiple drafter sections (`dmtp`, `dflash2`, `mtp`) exist in the pack; `dmtp` falls back to `mtp` under `gpu-mode split` while `dflash2` runs on splits.
- **MoE / RAM-tier (`ple_io`, `ple_row_cache`, `prefill_cpu_share`, `pool_affinity`, `pool_workers`, `adapt_every`, `adapt_swaps`)**: Swept when experts spill to RAM (`verdict == "ram"`); `ple_io` and `ple_row_cache` also apply when an n-gram table is present.
- **Server concurrency (`max_running`, `kv_pool`, `prompt_cache`, `conversation_cache_mib`)**: Swept and sized for `agents` and `multi-user`, alongside `fit-max-tokens`, `vision`/`media-cache`, and model-appropriate `answer-room` / `reasoning-budget-tokens` defaults.
- **Instant config (`--instant-config`)**: Honors `--max-ctx`, `--parallel`, `--min-kv`, and `--pin`, and validates fit with `FitCache` (`basalt --gpu-plan`; pool mode plans each card) before writing `basalt_config.json`. If no configuration fits, it exits with an error instead of writing an invalid config.
- **Lossy routing/drafting (`relaxed_drafting`, `route_tail_skip`)**: Off by default; enabled only with `--allow-lossy`.

## Validity, safety, and outputs

- **Measurement validity**: Rejects non-positive tokens, non-finite rates, or speeds exceeding wall-clock bounds (`IMPLAUSIBLE`), and aggregates surviving repetitions by median and spread. Server trials require every stream in every wave to succeed and validate both per-stream decode rates and aggregate wave samples. Prefill throughput (`pp_tps`) is reported from the 16k depth when available, with per-depth values recorded.
- **Crash-safe ledger**: `trials.jsonl` flushes and fsyncs `PENDING` before each run and `RESULT` after. Results are keyed by configuration plus run context (model, use case, driver, repetitions, parallelism, targets, timeouts, binaries, and gating options) so reuse does not cross use cases or changed run settings. On `--resume`, unfinished `PENDING` entries become `CRASHED_PREV` and are never retried.
- **Artifacts**: Writes `probe.json`, `baseline.json`, `trials.jsonl`, `summary.json` (all trials plus per-use-case trials), optional `--html` report (with inline SVG Pareto frontier and main-effects chart), and optional `--config-out` (`basalt_config.json` v2, verifiable with `basalt config check`). Multi-use-case runs keep separate trials, effects, and picks per use case; the final report and selected config describe the last use case. With `--json`, stdout holds only the JSON document; progress messages go to stderr.

## CLI reference

| Flag | Description |
| --- | --- |
| `--run` | Execute live sweeps (omitted: plan-only preview) |
| `--use-case` | `single`, `max-context`, `agents`, `multi-user`, or `all` |
| `--quick` / `--full` | Fast screen (1 rep, 3 levels) vs. thorough (3 reps + confirm) |
| `--screen` / `--iterate N` / `--confirm` | Enable Morris screening, refinement passes, and optimum confirmation |
| `--probe-ceiling` / `--no-probe-ceiling` | Toggle Stage 2 max-context binary search |
| `--target-tps`, `--target-pp-tps`, `--target-ctx`, `--min-stream-tps` | Early-stop targets (bypassed with `--exhaustive`) |
| `--min-tgs` | Minimum acceptable `tg_tps` (slower configs marked `SLOW`) |
| `--parallel N`, `--max-ctx N`, `--levels N`, `--reps N`, `--max-runs N` | Override concurrency, context cap, OA levels, reps, or run budget |
| `--min-kv`, `--include-experimental`, `--allow-lossy` | Control KV precision floor and lossy/experimental knobs |
| `--factor NAME=v1,v2,...`, `--pin NAME=VAL`, `--no-fit-prune` | Override factor grids, pin values, or disable `--gpu-plan` pruning |
| `--out DIR`, `--resume DIR`, `--html FILE`, `--config-out FILE`, `--json` | Output paths and JSON stdout |
| `--selftest` | Run offline self-test suite (no GPU or model required) |
