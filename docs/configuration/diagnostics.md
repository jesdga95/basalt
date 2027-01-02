# Diagnostics and measurement flags

Flags for measuring, debugging and testing the engine. All are off by default and are not settings.
Binary: **CLI** = `bin/basalt` one-shot (`--tokens IDS`), **serve** = `--serve` engine, **bench** = `basalt-bench`.

## A native crash in the Python server

Check which process exited. If stderr shows `Fatal Python error` and frames from
`serve.server`, save the traceback from the server. The server enables Python's
`faulthandler` at import. A failing allocation in the tokenizer may be where the
allocator detected damage from an earlier write. An instrumented engine binary
cannot check the separate Python process's heap.

For a short reproduction from a Linux checkout, use the same Python environment,
engine and configuration as the failing run. Start the server with CPython's
debug allocator and allocation traces enabled.

```sh
PYTHONMALLOC=debug PYTHONTRACEMALLOC=5 python -m serve.server --engine-bin bin/basalt --config basalt_config.json
```

Replay a synthetic request with the same image count, approximate token count and
concurrency. Compare it with a text-only request and a single client. Save the first
allocator diagnostic, Python version, package versions and server revision. Tracing adds
memory and CPU overhead. The checks only cover Python-managed allocations and cannot
rule out errors in native libraries. Keep core dumps private because they can contain
credentials and prompt data. Review any backtraces for sensitive values before sharing.

## One-shot generation

<!-- flag rows: engine -->
| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--tokens`, `--tokens-file` | CLI | required | The prompt as token ids. |
| `--max-new` | CLI | 16 | Tokens to generate. |
| `--greedy` | CLI | on | Argmax decoding. |
| `--seed` | CLI | | Sample with this seed under `--top-k` 20, `--top-p` 0.95, `--temperature` 1.0; the same seed gives the same text on every model, and `--temperature 0` stays greedy. |
| `--stop-eos` | CLI | off | Stop at an end-of-turn token. |
| `--eos-ids` | engine | the pack's | The end-of-turn tokens. |
| `--image FILE`, `--image-at N`, `--image-pad-id ID` | CLI, serve | | A picture for the one-shot prompt: its embedding block goes before the prompt token at index N (every `--image` needs an `--image-at`; they rise and stay inside the prompt). `--image-pad-id` is the prompt token that stands for a picture's rows (`--serve`; default the pack's). |
| `--vision-external` | serve | off | The server takes images whose embeddings come from `basalt-vision --model FILE` (the server's `vision` with a GPU number starts it). |
| `--list-flags` | engine | | Print the flags this build accepts and exit, touching no GPU; the server asks for them to check a config. |
| `--gpu-plan` | engine | | Print the `--gpu`, `--gpu-mode` and `--gpu-share` choice as JSON, with what the start would place on each card and in RAM ([the memory section](gpus.md#what-fits-the-plans-memory-section)), and exit. |
| `--plan-reclaim-mib CARD:MIB,..` | engine | none | With `--gpu-plan`: memory per card (by `--gpu` number) or in host RAM (`host:MIB`), in MiB, to count as free on top of what the OS and driver report, for a start that replaces processes running now (a server it restarts). [GPUs](gpus.md#a-start-that-replaces-a-running-server) |

## Timing and profiles

<!-- flag rows: engine -->
| Flag | Binary | What it does |
|---|---|---|
| `--stats` | CLI | Per-token wall time, host phases and the pool's breakdown. |
| `--no-pool` | CLI | Skip the CPU expert pool: the GPU-only floor. |
| `--no-capture` | CLI | Run layers directly, not as graphs. Needs `--no-pool`. |
| `--stage-timing` | CLI | Per-stage shares by kernel count. Needs `--no-capture`. |
| `--graph-only` | CLI | Time the per-layer `pre` graphs only. |
| `--gpu-only-full` | CLI | Replay every graph and the head, no pool: the per-token GPU floor. Not with `gpu-mode split`. |
| `--gpu-stages` | CLI | Time each layer's three graphs, print, exit. Not with `gpu-mode split`. |
| `--profile` | serve | GPU stage times per request. Not for A/B timing. |
| `--wait-stats` | serve | Host wait times in the decode loop. |
| `--send-stats` | serve | Send-side window timings: doorbell-feed latency, the window's GPU stream-span time (event-timed between the window's launch and its last queued work; it can include GPU idle and spin-wait periods, so it is not exclusive GPU compute time), and expert-send volume.  Feed and volume are recorded for host-planned windows only; device-planned (ar_on) windows contribute their stream span and window count. |
| `--gap-warnings [N\|all]` (or `=N\|all`) | serve | A warning line per decode gap over N ms (default 50), naming its cause; `all` drops the per-slot limit; at most 1000 lines an hour, then one capped line. `basalt serve --debug` turns it on. |
| `--trace-ring[=S]` | serve | Flight recorder: keeps the last S s of trace events in RAM (default 10, at most 60), dumped to a JSON file by `POST /v1/trace`; the dumps open in [ui.perfetto.dev](https://ui.perfetto.dev). `basalt serve --debug` turns it on. |
| `--trace-dir DIR` | serve | Where the trace dumps go (default `basalt-traces`). |
| `--trace-gap-ms MS` | serve | A decode gap of MS ms or more dumps the flight recorder on its own too, at most once a minute. |
| `--decode-timing` | serve | Qwen4: decode windows, host phases, adaptive swap bytes and the time to the first token by phase. |
| `--draft-log FILE` | serve | One line per verify window (width, accepted, time), and a `K` line each time prompt lookup skips the drafter launch (match, proposals, window). |
| `--reproducible` | serve | Decisions that otherwise follow measured times use fixed costs: the draft policy prices a window by its size's prior shape, batch rounds take their fixed rules, the adaptive tier takes each step at a fixed round (waiting for its copies), the prompt split keeps its first cut, and the expert split plans with the link rate the driver reports (generation and width, not probed) and the pool's prior cost. Greedy requests replayed one at a time from the same start then repeat their text and expert placement; concurrent requests repeat only when they are admitted at the same windows. The elastic KV plans its expert-cache cuts from the free VRAM after startup checkpoint reservation (rounded to 32 MiB). If that query fails, it uses live room; otherwise only live room more than 256 MiB below the plan overrides it. Both fallbacks warn. It changes which path computes an expert (GPU or CPU), not the arithmetic of either. `qwen4exp` packs (Flash-Next, Qwen4-MoE) have all of these; other models the draft policy, and the batch rounds where the model measures them (DeepSeek V4.1, Mistral 5). For benchmarks; against `--diag-tier-frozen`: [placement](placement.md). Config: `"reproducible": true` under `engine`. |

On Qwen4, `--profile` reports GPU stages when the last active request finishes and every 256 batch
windows during longer runs. On host-planned windows, `waitB` measures the wait for the PCIe plan,
`PCIe stage` the weight copies and pointer updates, and `PCIe grp` the expert computation. Windows
planned on the GPU skip these stages.

For `--reproducible` replays with a partially resident [adaptive expert tier](adaptive.md), check the expert
cache slot count in the startup log. With [`--expert-cache auto`](index.md#expert-cache-and-memory), available
VRAM can change that count between starts. For a fresh-start comparison, choose an explicit count that fits
both runs and replay the same requests in the same order, one at a time.

Repeating a prompt later in a session can give a different result because earlier requests may have moved
experts. To exclude adaptive swaps from an identity check, set `--adapt-swaps 0` and, for a peer tier,
`--peer-adapt-swaps 0`.

On the Qwen4 request decode loop, `--decode-timing` prints `basalt decode timing` and `basalt decode host`.
The first summarizes verify, commit/emit and drafting; the second breaks out host phases at the loop's timing
marks. The `profile read` and `draft prof read` marks do little without `--profile`. Adaptive copy-worker
time overlaps the loop. Swap MiB count submitted expert copies into devices that run layers (including
promotions from peers) and evictions back to RAM, not refills of the peer cache. Batch slot reports use
shared verify timings and the engine's adaptive totals while the slot was active. These may include
other slots' work and must not be summed across slots.

When a decoding slot makes room for its KV by moving idle conversations out of VRAM, its timing report
also gives the count and total wall time of completed parks. The time includes any overlapping work and
is already part of the requesting slot's elapsed decode time. Parks during prompt admission and refused
moves are excluded.

Each request pass also prints `basalt serve: to the first token`, ahead of its `prompt` line: the time from the
engine taking the request to the first token it writes, from the request's own loop or the batch slot it moves to.
The phases sum to the total: `wait` (a save the previous request left), `match` (prefix matching), `ram` (the RAM
guard), `disk` (a stored conversation's read), `park` (the current and idle conversations parked for room), `restore` (a slot's,
a parked or a checkpointed conversation mounted), `kv` (the prompt's KV room), `read` (prompt chunks and pictures,
including slot windows run beside a chunk), `slots` (slot windows between chunks), `windows` (the prompt tail read
as decode windows, their count in parentheses), `commit`, `checkpoint`, `prompt end` (the prompt buffers given
back) and `other`; then `decode setup` and `first window`. A request that waits for room or gives way starts a new
pass; the server's queue is not counted.

With `--decode-timing`, the prompt continuation check reports the longest token ID prefix among the
candidates it examined and the eligible history length. An exact match uses the same IDs. A same-bytes
match can keep different token cuts of the same rendered text. Markers without bytes must match by ID.
A changed reply, an image boundary or insufficient context can rule out a continuation. The prompt read
line gives actual reuse, which can still include a shorter shared prefix. The check logs counts only.

For a final turn without tool calls, keep sending the same `tools` list and set `tool_choice` to
`"none"`. Basalt keeps the tool declarations in the prompt and adds a short instruction at the end
of the history. The reply parser treats tool markup as text. Omitting the list instead can change
the start of the prompt and leave very little to reuse.

For chat completions, send the same `messages` and `tools` to `POST /apply-template` twice, once with
`"tool_choice": "auto"` and once with `"tool_choice": "none"`. Compare the returned `prompt` strings
to find the first difference. The engine's prompt read line reports how many tokens it reused.

## Dumps and speculation tests

<!-- flag rows: engine -->
| Flag | Binary | What it does |
|---|---|---|
| `--dump-residual`, `--dump-mixed`, `--dump-final-r` | CLI | Write residual or head inputs as f32, for bisecting. |
| `--dump-routing` | CLI | Routed expert ids and weights per layer and position. |
| `--spec-oracle FILE` | CLI | With `--spec N` on a pack without a drafter: draft from an expected continuation. The verify exactness test. |
| `--prefill-until P` | CLI | Batch the first P prompt positions; run the rest teacher-forced. |
| `--spec-corrupt N` | CLI | Replace every Nth draft with a wrong token, to test rejection. |
| `--diag-batch-check` | CLI | With N sessions (2 or more: `--max-running N`) and a prompt: every session's windows alone from a fresh start against the same windows in company from a fresh start, bitwise. A control pass then runs the company pass again and must match it ([batched decoding](../architecture/batching.md)). On Qwen4-35B-A3B with a two-card split and the pipeline on, two more passes run. The staged pass must match the company pass bitwise. The overlapped pass must match each session's window run alone (measured on Qwen4-35B-A3B only). |
| `--diag-gpu-check` | CLI | With `--tokens-file`, `--max-new N` and two or more cards: the prompt and N greedy steps, each step's logits recorded (`--diag-gpu-trace FILE`) or compared with a reference run's (`--diag-gpu-ref FILE`, which feeds the reference's picks so every step sees the same context): bitwise steps, greedy identity, KLD (mean and worst step), top-1 ([several GPUs](../architecture/multi-gpu.md)). |
| `--diag-gpu-cut L` | CLI, serve | With `gpu-mode split`: the first layer of the second card, in place of the cut the shares make. One flag for every model. |
| `--diag-gpu-same` | serve | Flash-Next with `gpu-mode split` and `--diag-gpu-cut L`: both stages of the split on GPU 0, the split's reference. |
| `--diag-main-card-bits` | CLI, serve | Flash-Next: the other cards' stages run the main card's cuBLAS algorithms and plan by its SM count, so a peer's prompt stages and a split are bitwise against the main card (and `--diag-gpu-same`). A normal run lets each card use its own, which costs nothing and keeps the BF16 KLD level; the flag costs a little prefill speed. |
| `--diag-fixed-experts` | CLI, serve | Flash-Next: a prompt's experts all run on the GPU and a window's verifiers see none in VRAM, so the CPU pool computes every window row; two placements of the same experts (a split and its `--diag-gpu-same` reference) then compute the same rows. |
| `--diag-dump DIR` | CLI | DeepSeek and Inkling 2 Mini: write the drafter's block dumps into DIR (Inkling 2 Mini: `dspark.bin`, the screened picks against the exact head's). |
| `--diag-logits FILE` | CLI | Write each decoded row's logits (f32) to FILE: the prompt's last token and, with `--diag-serial-prompt`, every prompt token; with more than one row a window, no drafting. |
| `--diag-serial-prompt` | CLI | Run the prompt one token a step through the decode path. |
| `--diag-rows N` | CLI | Hy4-flash and ERNIE-5.5-Flash: read the prompt in windows of exactly N rows. |
| `--diag-tree-verify` | CLI | Qwen3.8-27B: also run each plain verify window as a chain-shaped tree window and compare the two. |
| `--diag-teacher` | CLI | DeepSeek with `--spec-oracle`: teacher-forces the file's tokens and counts differing picks. |
| `--diag-tensor-link host\|p2p` | CLI, serve | With `gpu-mode tensor`: the link the two cards' all-reduces and logit hand-off use. `p2p` writes into the other card's memory (and fails if CUDA reports no peer access); `host` goes through pinned host memory, which every pair of cards has. For comparing the two on one box. |
| `--diag-tier-frozen` | CLI, serve | Expert tier: no bus fetches of missed experts and no promotions, so the tier's placement is not moved by those two paths after load (the start, SSD reads, prompt staging and, on some models, KV growth are separate). A repeatability knob for reproducing or bisecting a run, not a way to fit more or go faster. DeepSeek, ERNIE-5.5, Gemma 4, GLM-5.3-Flash, Hy4-flash and Mistral 5 read it; Flash-Next and Qwen4-35B-A3B do not (`--adapt-swaps 0` stops their swaps). Against `--reproducible`: [placement](placement.md). |
| `--diag-drafter-gpu DEV` | CLI, serve | DeepSeek: the card the drafter runs on. |
| `--force-zero-doorbell` | serve | Scheduling test on a card that cannot hold every expert. The output is wrong by design. |

With `--decode-timing`, each new image encode reports its grid, row count and elapsed time.
A prompt part containing media reports media rows, total tokens and wall time for the whole part,
including text and any interleaved work. Reusing cached embeddings skips the encode.

## Experts and n-gram table

<!-- flag rows: engine -->
| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--ple-delay-us U` | engine | 0 | Fault injection: each n-gram row read completes no earlier than U microseconds. Settings of the table's reads (`ple-io`, `ple-row-cache`, `ple-inflight`) are in [configuration](index.md#expert-cache-and-memory). |
| `--diag-tier-ram N`, `--diag-tier-vram N` | CLI, serve | off | Hold N experts per layer in the RAM tier, and at most N per layer in the VRAM tier, whatever fits. For reproducing and bisecting placements. Read by the models that read `--diag-tier-frozen`. |

### CPU expert pool measurements

On a hybrid CPU, an SMT CPU or a WSL2 guest comparing two counts, look in the engine log for `expert pool: comparing`. The comparison counts
CPU decode batches that have work. A generated token can account for several batches or none.
The final `active workers` line names the chosen count. If the pool shuts down early, the log
gives the batch count reached. Qwen4's `pool_workers` in the startup information counts created
threads and stays the same when the comparison parks some of them.

## Quality suite, KLD gate and bench

<!-- flag rows: bench engine -->
| Flag or key | Binary | Default | What it does |
|---|---|---|---|
| `--concurrency N` | bench | 1 | Run N copies of each selected performance case concurrently. For example, `basalt-bench --model FILE -t conv -p 16k -r 3 --concurrency 4`. Sets `--max-running N` unless supplied explicitly; the engine must provide at least N slots. Not available for community or quality-only runs. |
| `--quality FILE` | bench | | Run the quality suite against a stored BF16 `.safetensors` reference. [quality suite](../precision/quality-suite.md) |
| `--smoke` | bench | | Quality suite: deterministic smoke slice (every 20th conversation shorter than 5,000 tokens). |
| `--quality-top K` | bench | 256 | Quality suite: top-K ids written per row (`score_top=K`, 1..256). |
| `--quality-role R` | bench | `assistant` | Quality suite: rows to score (`assistant`, `other`, or `all`). |
| `--quality-max-context N` | bench | 5120 | Quality suite: `--max-context N` for the engine (unless overridden after `--`) and skip longer conversations. |
| `--quality-boot B` | bench | 2000 | Quality suite: conversation-level bootstrap resamples (fixed seed 0). |
| `--kld [N]` | bench | 20 chunks | Run the wikitext PPL/KLD/top-1 gate through decode. [wikitext KLD](../precision/quality.md#wikitext-kld) |
| `--kld-base FILE` | bench | | The llama.cpp KL-divergence base for `--kld`. |
| `--kld-t N` | bench | 3 | Tokens per verify window in `--kld`. |
| `--ppl-base`, `--ppl-out` | serve | | Base file for `ppl=` requests (wikitext KLD), and where `ppl=` and `score=` requests write rows. |
| `ppl=K`, `ppl_t=T` | request keys | | Wikitext KLD gate: score chunk K; window width T. |
| `ppl_score`, `ppl_force` | request keys | `1`, `0` | Timing modes on a `ppl=` request. `ppl_score=0` forces the same tokens through the same windows without scoring or writing rows, so a run's cost can be read apart from its scoring. `ppl_force=1` drafts and sizes windows as decoding does and judges the drafts against the chunk's tokens, so every drafting rule writes the same text and the runs are comparable by speed alone; the rows are not scored, and relaxed drafting and grammar enforcement are off for the replay. |
| `score=N`, `score_top=K` | request keys | | Teacher-force the request's own ids and write the rows from position N to `--ppl-out` with their K likeliest ids (0: the whole row). [quality suite](../precision/quality-suite.md) |

To inspect the engine command before a run, use `bin/basalt-bench --config basalt_config.json --print-command`.

<!-- flag rows: bench -->
| Bench flag | Default | What it does |
|---|---|---|
| `-t conv,struct,prose[,grammar]` | `conv,struct,prose` | Decode fixtures, run in that order. `grammar` is opt-in: runs `conv.ids` under a multi-field JSON-object schema and passes `--grammar on` unless overridden. |
| `-p DEPTHS` | `-p 16384` with no `-t` or `-p` | Prefill depths, e.g. `32k`. |
| `-r N` | 1 | Repetitions; above 1 the table shows mean and deviation. |
| `--seed N` | | Seed decode requests and the random part of prefill prompts. `-o json` records the explicit seed as a decimal string for these runs. It does not control quality or KLD checks. |
| `--config FILE` | | Read the model, GPUs and engine flags from a [serve config](index.md#how-settings-are-given) with exactly one model (requires Python). The model path is relative to the file. Server and sampling settings are ignored. Model settings override `engine`, and command-line flags override both. The engine rejects flags the model does not accept, even in `engine`. Use without `--model`, `--community` or `--hardware`. |
| `--set "FLAG VALUE"` | | Replace or add engine arguments (repeatable). |
| `--engine PATH`, `--fixtures DIR` | `basalt` beside the bench, `data/bench` | Binary and fixtures. |
| `-o md` or `json` | md | Output format. |
| `--power-label W` | read from the GPU | The power limit to print. With `--community`, supply the system limit in watts for an [integrated GPU](../arm64.md). Discrete cards require the limit read by NVML. |
| `--logs DIR`, `--no-windows`, `--print-command` | | Logs, window stats, command printing. |
| `--hardware` | | Measure CPU, RAM and each GPU's link, then exit. |
| `--community`, `--submitter NAME`, `--notes TEXT`, `--community-dir DIR` | | The community preset and its row, which names the model ([community runs](../community.md)). |

`basalt-device` (the build folder, or an unpacked release's `bin/`): `--max-context N`, `--list-devices`, `--link-rates`, `--integrated`, `--selftest`.

## Experiment keys (`--exp`)

`--exp NAME=VALUE[,...]` sets experiment switches. They carry no stability promise and go away with their experiment.

- `concur9_logit_hash=1`: print a hash of each accepted row's head logits on stderr.
- `spec_log=1`: with `--draft-log`, also write each row's target distribution.
- `host_ev=1`: print GPU time per window's verify, commit and draft, and the idle gap.

## `basalt-plan`

`bin/basalt-plan` (built with the `qwen4exp` model) prints how the expert tier is sized: the slots the VRAM holds after the fixed costs. It starts no engine.

| Option | Default | What it does |
| --- | --- | --- |
| `--max-context N` | the engine's | Context to plan for. |
| `--vram BYTES` | the free VRAM | VRAM to plan within. |
| `--dense B`, `--embd B`, `--workspace B` | the model's | Bytes of dense weights, embedding and workspace. |
| `--state B` | the geometry's own recurrent state and convolution history | Bytes of non-evictable state. |
| `--pool B` | the budget after the fixed costs | Set the expert budget directly. |

## Console colors

On a terminal, the [server log](../running.md#the-console-log) highlights loading, prompt reading and generation.
Green marks `ready`, `loaded` and `end=stop`. Yellow marks warnings and `end=length`. Red marks errors.
Redirected output stays plain, as does output with `TERM=dumb` or a nonempty `NO_COLOR`.
Pass `--log-colors {auto,on,off}` (CLI or config) or set `BASALT_LOG_COLORS` (`auto`, `on`, or `off`) to override the default `auto` mode; `--log-colors` takes precedence over `BASALT_LOG_COLORS`. `on` always wraps the console stream in ANSI colors even when redirected or with `TERM=dumb` or `NO_COLOR`; `off` disables color. The browser's log buffer stays plain.

## Environment variables

| Variable | What it does |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | Narrows the cards the engine sees; `gpu` numbers count within its list ([GPUs](gpus.md)). |
| `CUDA_BINARY_LOADER_THREAD_COUNT` | When Basalt selects eager CUDA loading for concurrent prompt reads, it uses up to eight available physical CPU cores to prepare device code at startup. Setting this variable or `CUDA_MODULE_LOADING` explicitly leaves the loader thread count under your control. |
| `CUBLAS_WORKSPACE_CONFIG` | When unset, adapters that supply their own cuBLAS workspaces (currently `qwen4exp` and `mistral5`) set `:16:8` for the default pool. An explicit value takes precedence; other adapters leave it unchanged. |
| `NO_COLOR` | Set to any nonempty value (such as `1`) to disable [console colors](#console-colors) in the server when using `auto` mode. |
| `BASALT_LOG_COLORS` | [Console color](#console-colors) mode when `--log-colors` is not passed: `auto` (default, also when unset or empty), `on`, or `off`. Any other nonempty value fails at startup when selected. |
| `BASALT_I8_RASTER` | The int8 prompt GEMM's raster group in token tiles: `0` tokens fastest, N that many tiles a group. Unset: tokens fastest below 64 MB of L2, 4 tiles above. |
| `BASALT_QSA_UNION_CAP` | Qwen4-35B-A3B and Flash-Next prompt reads: cap of the sparse-attention union kernel in blocks, 1 up to its limit. For sweeps; the output is deterministic for a cap. |
| `BASALT_QSA_DUMP` | Path: append each prompt chunk's sparse-attention selection to this file, to compare with another implementation. |
| `BASALT_EXP_DRAFT_COST` | `1`: batch rounds price their draft rows in the draft cost model. An experiment switch. |

Build-time variables (`BASALT_MODELS` and the other CMake options) are in [building](../building.md).
