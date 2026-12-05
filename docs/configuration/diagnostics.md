# Diagnostics and measurement flags

Flags for measuring, debugging and testing the engine. All are off by default and are not settings.
Binary: **CLI** = `bin/basalt` one-shot (`--tokens IDS`), **serve** = `--serve` engine, **bench** = `basalt-bench`.

## One-shot generation

| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--tokens`, `--tokens-file` | CLI | required | The prompt as token ids. |
| `--max-new` | CLI | 16 | Tokens to generate. |
| `--greedy` | CLI | on | Argmax decoding. |
| `--seed` | CLI | | Sample with this seed under `--top-k` 20, `--top-p` 0.95, `--temperature` 1.0; the same seed gives the same text on every model, and `--temperature 0` stays greedy. |
| `--stop-eos` | CLI | off | Stop at an end-of-turn token. |
| `--eos-ids` | engine | the pack's | The end-of-turn tokens. |
| `--gpu-plan` | engine | | Print the `--gpu`, `--gpu-mode` and `--gpu-share` choice as JSON and exit. |

## Timing and profiles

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
| `--gap-warnings[=N\|all]` | serve | A warning line per decode gap over N ms (default 50), naming its cause; `all` drops the per-slot limit; at most 1000 lines an hour, then one capped line. `basalt serve --debug` turns it on. |
| `--trace-ring[=S]` | serve | Flight recorder: keeps the last S s of trace events in RAM (default 10, at most 60), dumped to a JSON file by `POST /v1/trace`; the dumps open in [ui.perfetto.dev](https://ui.perfetto.dev). `basalt serve --debug` turns it on. |
| `--trace-dir DIR` | serve | Where the trace dumps go (default `basalt-traces`). |
| `--trace-gap-ms MS` | serve | A decode gap of MS ms or more dumps the flight recorder on its own too, at most once a minute. |
| `--decode-timing` | serve | One line per request on where decode time went. |
| `--draft-log FILE` | serve | One line per verify window (width, accepted, time). |
| `--reproducible` | serve | Decisions that otherwise follow measured times use fixed costs: the draft policy prices a window by its size's prior shape, batch rounds take their fixed rules, the adaptive tier takes each step at a fixed round (waiting for its copies), the prompt split keeps its first cut, and the expert split plans with the link rate the driver reports (generation and width, not probed) and the pool's prior cost. Greedy requests replayed one at a time from the same start then repeat their text and expert placement; concurrent requests repeat only when they are admitted at the same windows. It changes which path computes an expert (GPU or CPU), not the arithmetic of either. `qwen4exp` packs (Flash-Next, Qwen4-MoE) have all of these; other models the draft policy and batch rounds. For benchmarks. Config: `"reproducible": true` under `engine`. |

## Dumps and speculation tests

| Flag | Binary | What it does |
|---|---|---|
| `--dump-residual`, `--dump-mixed`, `--dump-final-r` | CLI | Write residual or head inputs as f32, for bisecting. |
| `--dump-routing` | CLI | Routed expert ids and weights per layer and position. |
| `--spec-oracle FILE` | CLI | With `--spec N` on a pack without a drafter: draft from an expected continuation. The verify exactness test. |
| `--prefill-until P` | CLI | Batch the first P prompt positions; run the rest teacher-forced. |
| `--spec-corrupt N` | CLI | Replace every Nth draft with a wrong token, to test rejection. |
| `--diag-batch-check` | CLI | With N sessions (2 or more: `--max-running N`) and a prompt: every session's windows alone against the same windows batched, bitwise ([batched decoding](../architecture/batching.md)). |
| `--diag-gpu-check` | CLI | With `--tokens-file`, `--max-new N` and two or more cards: the prompt and N greedy steps, each step's logits recorded (`--diag-gpu-trace FILE`) or compared with a reference run's (`--diag-gpu-ref FILE`, which feeds the reference's picks so every step sees the same context): bitwise steps, greedy identity, KLD (mean and worst step), top-1 ([several GPUs](../architecture/multi-gpu.md)). |
| `--diag-gpu-cut L` | CLI, serve | With `gpu-mode split`: the first layer of the second card, in place of the cut the shares make. One flag for every model. |
| `--diag-gpu-same` | serve | Flash-Next with `gpu-mode split` and `--diag-gpu-cut L`: both stages of the split on GPU 0, the split's reference. |
| `--diag-main-card-bits` | CLI, serve | Flash-Next: the other cards' stages run the main card's cuBLAS algorithms and plan by its SM count, so a peer's prompt stages and a split are bitwise against the main card (and `--diag-gpu-same`). A normal run lets each card use its own, which costs nothing and keeps the BF16 KLD level; the flag costs a little prefill speed. |
| `--diag-fixed-experts` | CLI, serve | Flash-Next: a prompt's experts all run on the GPU and a window's verifiers see none in VRAM, so the CPU pool computes every window row; two placements of the same experts (a split and its `--diag-gpu-same` reference) then compute the same rows. |
| `--diag-teacher` | CLI | DeepSeek with `--spec-oracle`: teacher-forces the file's tokens and counts differing picks. |
| `--diag-tier-frozen` | CLI, serve | Expert tier: no bus fetches and no promotions, so which experts run on the card never changes after load. A repeatability knob for reproducing or bisecting a run, not a way to fit more or go faster. One flag for every model. |
| `--diag-drafter-gpu DEV` | CLI, serve | DeepSeek: the card the drafter runs on. |
| `--force-zero-doorbell` | serve | Scheduling test on a card that cannot hold every expert. The output is wrong by design. |

## Experts and n-gram table

| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--ple-io direct`, `ram`, `auto` | engine | `direct`; Qwen4: `auto` | Read the n-gram table unbuffered (`direct`), lock it in RAM (`ram`), or, once the experts are placed, move it into RAM and request a lock when every expert outside the cards is in RAM and the RAM left holds it above the reserve (`auto`, Qwen4 only). |
| `--ple-row-cache`, `--ple-inflight`, `--ple-delay-us` | engine | 1048576 rows, 256, 0 | Row cache size, outstanding reads, and injected read delay for tests. |

## Quality suite, KLD gate and bench

| Flag or key | Binary | Default | What it does |
|---|---|---|---|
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
| `score=N`, `score_top=K` | request keys | | Teacher-force the request's own ids and write the rows from position N to `--ppl-out` with their K likeliest ids (0: the whole row). [quality suite](../precision/quality-suite.md) |

| Bench flag | Default | What it does |
|---|---|---|
| `-t conv,struct,prose[,grammar]` | `conv,struct,prose` | Decode fixtures, run in that order. `grammar` is opt-in: runs `conv.ids` under a multi-field JSON-object schema and passes `--grammar on` unless overridden. |
| `-p DEPTHS` | `-p 16384` with no `-t` or `-p` | Prefill depths, e.g. `32k`. |
| `-r N` | 1 | Repetitions; above 1 the table shows mean and deviation. |
| `--seed N` | | Seed every decode request. |
| `--set "FLAG VALUE"` | | Replace or add engine arguments (repeatable). |
| `--engine PATH`, `--fixtures DIR` | `basalt` beside the bench, `data/bench` | Binary and fixtures. |
| `-o md` or `json` | md | Output format. |
| `--power-label W` | read from the GPU | The power limit to print. |
| `--logs DIR`, `--no-windows`, `--print-command` | | Logs, window stats, command printing. |
| `--hardware` | | Measure CPU, RAM and each GPU's link, then exit. |
| `--community`, `--submitter NAME`, `--community-dir DIR` | bench | | The community preset and its row, which names the model ([community runs](../community.md)). |

`basalt-device` (in the build folder): `--list-devices`, `--link-rates`, `--selftest`.

## Experiment keys (`--exp`)

`--exp NAME=VALUE[,...]` sets experiment switches. They carry no stability promise and go away with their experiment.

- `concur9_logit_hash=1`: print a hash of each accepted row's head logits on stderr.
- `spec_log=1`: with `--draft-log`, also write each row's target distribution.
- `host_ev=1`: print GPU time per window's verify, commit and draft, and the idle gap.
