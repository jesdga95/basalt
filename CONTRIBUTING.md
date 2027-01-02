# Contributing to Basalt

Basalt is a local inference engine for NVIDIA Blackwell GPUs. Every rule below exists to keep its models fast and correct on that one target.

## Scope

- **CUDA on Blackwell only: sm_120, and sm_121 on the integrated Blackwell of an Arm64 machine.** No ROCm/HIP, no AMD, no Intel/SYCL/oneAPI, no Apple/Metal, no CPU-only main path (a CPU fallback is fine where the GPU path is the default, like the experts held in RAM or `--vision cpu`). The main card is this build's Blackwell, sm_120 or sm_121 on Arm64, and split and tensor need every card the same; an older NVIDIA card (Ada, Ampere, Hopper and earlier) is accepted only in a role that computes no model layers, which is the peer card holding experts or the `--vision` sidecar encoder. Each of those roles is a build option off by default that adds its own cubins and leaves the Blackwell path unchanged (`-DPEER_ADA=ON` is the shipped example). No compatibility layers or `#if` branches for anything else, and pull requests adding a non-CUDA backend will be closed.
- **Linux and Windows, x64 and Arm64, are all supported.** CI compiles and CPU-tests every one (see "What CI builds" under Commits and pull requests). Windows-only issues get a `windows` label, Arm64 ones (the NEON kernels, an integrated GPU's memory) are tested on the machine: a DGX Spark (GB10) or an RTX Spark laptop (N1X).
- **Engine code is platform-neutral.** No OS or compiler names and no raw OS calls outside the platform layer; a missing seam is added there with a Linux and a Windows body. See [platforms](docs/platforms.md).
- **Engine log lines carry their level.** A line to stderr goes through `include/basalt/log.hpp` (`basalt::log::info`, `warn` or `error`), which writes `basalt <area>: [warning: |error: ]<text>`; the server and the terminal read the level from that marker and never from the words. A warning is a fallback or a lost function, an error is a failure or a refusal, everything else is info. `tools/check_stderr_logging.sh` fails when engine code names stderr anywhere else. Lines are terse facts (what was decided, its value, at most the flag to change it), and the text of lines the server parses does not change.
- **Kernel stack frames are ratcheted.** `tools/check_spills.py` fails CI when a kernel's stack frame (`cuobjdump --dump-resource-usage` STACK) grows past `tools/spill_baseline.txt`. A change that grows a frame regenerates the baseline in the same commit (`python tools/check_spills.py build --update`; entries for kernels the build did not inspect are preserved, and a build covering only some of the baseline's recorded architectures only raises allowances, never lowers them), so the growth is visible in review; `STACK` includes deliberate local arrays, so this bounds growth, not presence.
- **No run scripts are shipped.** Running, serving, benchmarking and converting go through Basalt's own executables, never a shell, `.bat` or PowerShell wrapper. Repository checks under `tools/` may be scripts.
- **One fast path.** No per-user tuning flags or alternative kernels selected at run time. A change that wins replaces the old path; a change that doesn't win isn't merged. A/B and diagnostic flags are off by default and are not documented as settings. User-facing settings are limited to model, context, multi-GPU and serving options.
- **No shims and no dead code.** A removed or renamed flag, option, field or code path is simply gone: no alias, no fallback, no "was retired" message. The normal unknown-flag error covers it. Code nothing uses is deleted in its own commit.
- **Defaults are measured.** A default, or an automatic pick that replaces one, changes only after a measured run on hardware where it is picked.
- **No environment-variable knobs.** Everything the engine reads is a command-line flag or a config entry; diagnostics (profiling, timing, logs) are flags too, off by default.
- **Decode comes first.** A prefill gain never costs decode speed; every prefill change shows a decode number too.

## Code structure

- **Shared code is model-agnostic.** It sees a model only through the adapter, a model's own code stays in `src/models/<model>`, and a change for one model leaves the others' output and speed as they were. See [adding a model](docs/architecture/adding-a-model.md).
- **Logic exists once.** What two models need lives in shared code and takes each model's numbers as parameters. Follow the existing pattern before adding a new one.
- **One serving loop** runs every request of every model; a model plugs into it and never forks it. See [persistent serving](docs/architecture/serving.md).
- **The engine does the work, the server serves.** Tokenizing and per-request work run in C++. `serve/` parses, routes and streams, names no model, and never repairs model output; constrained decoding (grammar) handles structure.
- **Build structure: no slow TU.** A clean Release build must finish in under 10 minutes on 32 threads, and nvcc compiles a translation unit on one core, so the build takes as long as its slowest `.cu`. Keep every `.cu` to about a minute or two alone: a kernel that is instantiated in several variants (like `dm_peer_kernel`) gets one `.cu` per variant, behind a getter that returns its address (no relocatable device code), and shared device code goes in a header with no kernel in it. A `.cu` does not include another `.cu` (`tools/check_cu_includes.sh` fails on a new one; `tools/cu_includes.allow` lists the few that must inline). Time a new or changed `.cu` alone (`nvcc --time`) and report it with the change.
- **Headers stay lean.** A header is compiled once per file that reaches it, and by nvcc three times per `.cu`. A shared header holds declarations, small hot functions and templates; every other body goes into a `.cpp`, because GCC instantiates the templates of each inline body it parses, used or not. `tools/check_heavy_headers.py` names the standard and CUDA headers that cost more than the code around them, and what to use instead. `src/platform/std_pch.hpp` is a precompiled header for the rest of the standard library: it only makes a build faster, so a file still includes what it uses (CI builds without it).

## What every change must include

1. **A parity test** for every new or changed kernel: random inputs plus the real model geometry, compared against (a) the current Basalt kernel it replaces and (b) the plain CPU reference for that operation (dequantize, then accumulate in double precision). Report the max absolute and relative error against both. A kernel meant to be bitwise-neutral must match the frozen output hashes of the current kernels. The output for a token must not depend on the batch/window width or the token's position in it; the test must check that.
2. **A profile.** Give a microbench line for the kernel: µs per call and achieved GB/s (or TFLOP/s) against the bytes or FLOPs it must move. Give an end-to-end number from `basalt-bench`: ms per decode window and passes/s, not only tok/s, which drafting luck moves.
3. **A quality check:**
   - Bitwise-identical output: show the greedy-identity check against the previous build. Pin the expert tiers, since changes in GPU module size move the auto-sized tiers and change rounding.
   - Changed numerics (new reduction order, precision, quantization): run the [quality suite](docs/precision/quality-suite.md) against the model's BF16 reference through the decode path, in its paired mode against the previous build. Report mean KLD, top-1 agreement and the PPL ratio with their error bars. Large changes need the full set, not just the smoke slice. The `docs/precision/` page that covers the change is updated in the same change, with fresh numbers where it quotes them.
   - The bar: a default path is lossless only when mean KLD and top-1 are the same or better than the previous build's (within the suite's paired error bar). A change that costs quality is opt-in (a flag, as `--kv fp8` is) and its precision page states the measured cost.
   - Activation precision: decode never runs 4-bit activations (W4A4); a change that does is not accepted. Prefill may run W4A4. MoE decode experts run 8-bit (q8_1) or 16-bit activations; a new NVFP4 model uses the 16-bit tensor-core tiles where an ABBA shows they are at least as fast, and keeps q8_1 where they are not.
   - Quantize once. Weights go to their kernel format straight from the BF16 (or float) checkpoint, either stored that way in the pack or converted from stored BF16 at load. Converting an already quantized format into another one (for example Q8_0 to int8 rows) adds a second rounding and is not accepted.
4. **Benchmark hygiene:**
   - Every performance number states the GPU power limit it was measured at.
   - A/B comparisons alternate the two builds in the same session (ABBA), with the expert tiers pinned to the same placement in both. Numbers taken in different sessions drift and aren't comparable.
   - A PR making a performance claim includes verifiable ABBA evidence: the exact candidate and baseline revisions, command and configuration, the four measurements in run order, and the GPU power limit and expert placement. Include the raw output or a durable artifact link so reviewers can check the comparison without requesting it later.
   - Numbers are cold first runs of the real engine, at a placement real users get. A gain that only exists with experts spilled to the SSD is not a headline.
   - A claim that something can't get faster comes with a per-step breakdown against the measured hardware limit.
   - Keep warm-up and fixture order as `basalt-bench` defines them.

## Code style

- Kernels are `__device__` stage functions that take their block/warp index as an argument, with thin `__global__` wrappers, so they can be fused into persistent kernels. Never use `cp.async.bulk.shared::cluster`; use `cp.async.bulk.tensor.*.shared::cta` for TMA.
- Comments are brief and stateless: what the code does and why. No hardware names, measured numbers, dates or history in comments. Those belong in the commit message or the PR.
- Keep adapted third-party code's license headers intact (ggml/llama.cpp is MIT).

## Commits and pull requests

- Small, logical commits with the message style `area: what it does`. Each commit must build. A small change across areas is one commit.
- No personal names or serving configurations in commit messages, comments or docs.
- Ported or adapted work keeps its original authors as `Co-Authored-By` lines.
- Never amend or force-push shared branches; add new commits.
- Before opening a PR, search open PRs and issues for the same change. If one already covers it, contribute there or coordinate before opening another.
- **At most 5 open PRs per author.** A PR opened, reopened or marked ready while its author already has 5 other open PRs (drafts included) is closed automatically; reopen it once some of the others are merged or closed. Community benchmark PRs do not count against this.
- **Stale labels close a PR.** A PR that has carried `rebase-needed` or `needs-evidence` for 3 days with no new commit is closed automatically. Rebase it or add the evidence, then reopen it.
- **What CI builds.** `tools/ci_plan.py` reads the changed files and the CMake files and picks the builds; the quick checks and the Python tests always run. Server, UI, Python tool and docs changes build nothing. A change to one model's own files builds that model alone on Linux and Windows x64. Shared engine code (a file a shared library compiles, or one that CMake does not explain) builds the whole engine on those two, and a CPU kernel, platform code or CMake change adds the two Arm64 builds. A draft builds nothing, and `ci-ok` fails on it while builds were held back (the `full-ci` label counts); they run once it is marked ready. A draft that needs no build stays green. The `full-ci` label builds everything, again on every push while it is set; after adding it to an open PR, re-run its latest `ci` run. Pushes to main, the nightly run and a manual `ci` run (`gh workflow run ci.yml --ref <branch>`) build everything: the four full builds and each model alone on Linux x64. `ci-ok` is the required check.
- No notes, scratch files or generated reports in the repo.
- Docs: no file over 300 lines; split a longer topic into a folder of files; keep docs short, stateless and free of duplication. Web UI text uses proper casing ("Basalt") and no em dashes.
- **An agent-written PR uses the template, in full.** An AI agent that writes a PR description reads `.github/PULL_REQUEST_TEMPLATE.md` and fills every section in order. Write "n/a" and the reason in a section the change does not touch; do not delete it and do not replace the template with a summary of your own.
- A PR description lists: what changed, the parity results, the microbench and `basalt-bench` before/after (with the power limit), and the quality-check result. Link or attach the underlying evidence; summary claims alone are not sufficient.
- Performance evidence includes the candidate and baseline revisions, command and configuration, the ABBA measurements in run order, power limit and expert placement, plus raw output or a durable artifact link.
- For changed numerics, include the full quality-suite results (not only `--smoke`): exact command, candidate and baseline revisions, reference name and checksum, mean KLD, top-1 agreement and PPL ratio with error bars, and raw output or a durable artifact link. The [Basalt quality dataset](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/main) and [KLD bases dataset](https://huggingface.co/datasets/jesdga/basalt-kld-bases) hold the published quality data and reference bases.

## Reporting issues

Use the [issue forms](https://github.com/jesdga95/basalt/issues/new/choose). If you use the CLI or API, keep the matching form's headings, required answers, dropdown choices and checked confirmations. The workflow checks issues when opened, edited or reopened. Authors with Write, Maintain or Admin access are exempt.

If a report is incomplete, the bot adds `needs-template` and posts a reminder. Edit the original issue within 24 hours of the reminder. The hourly check closes outstanding reports after that deadline. Completing the form clears the label and reopens an issue closed by this check.

## Other ways to help

- Cannot contribute code? Add a benchmark run from your hardware to the community table (details in [community runs](docs/community.md)):
  1. Run `basalt-bench --community --model PACK --submitter YourName`. It writes the row to its own file under `docs/community/runs/` ([building](docs/building.md)).
  2. Review the file. After a hand edit, format and check it with `python3 tools/check_benchmarks.py --fix docs/community`.
  3. Commit the new or changed file.
  4. Open a pull request; the `community` workflow runs the same check.
  5. Once merged, the row appears on the [runs page](https://basaltllm.com/community/).
- Any Blackwell (sm_120) machine with spare hours helps, also with a few hours of remote access. Bigger setups help most: 96 GB+ VRAM (single large cards or multi-GPU), quad- or octa-channel DDR5.
- If you like Basalt, you can also leave a tip on [GitHub Sponsors](https://github.com/sponsors/jesdga95), [Ko-fi](https://ko-fi.com/jesdga) or [PayPal](https://paypal.me/jesdga). It helps with tokens and hardware to test on.

## License

Basalt is MIT licensed and includes code from Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors). By contributing you agree your contribution is licensed under the same terms. See `LICENSE` and `THIRD_PARTY_LICENSES`.
