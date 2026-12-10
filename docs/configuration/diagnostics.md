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
| `--image FILE`, `--image-at N`, `--image-pad-id ID` | CLI, serve | | A picture for the one-shot prompt: its embedding block goes before the prompt token at index N (every `--image` needs an `--image-at`; they rise and stay inside the prompt). `--image-pad-id` is the prompt token that stands for a picture's rows (`--serve`; default the pack's). |
| `--vision-external` | serve | off | The server takes images whose embeddings come from `basalt-vision --model FILE` (the server's `vision` with a GPU number starts it). |
| `--list-flags` | engine | | Print the flags this build accepts and exit, touching no GPU; the server asks for them to check a config. |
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
| `--decode-timing` | serve | Qwen4: decode windows, host phases and adaptive swap bytes. |
| `--draft-log FILE` | serve | One line per verify window (width, accepted, time). |
| `--reproducible` | serve | Decisions that otherwise follow measured times use fixed costs: the draft policy prices a window by its size's prior shape, batch rounds take their fixed rules, the adaptive tier takes each step at a fixed round (waiting for its copies), the prompt split keeps its first cut, and the expert split plans with the link rate the driver reports (generation and width, not probed) and the pool's prior cost. Greedy requests replayed one at a time from the same start then repeat their text and expert placement; concurrent requests repeat only when they are admitted at the same windows. The elastic KV plans its expert-cache cuts from the free VRAM after startup checkpoint reservation (rounded to 32 MiB). If that query fails, it uses live room; otherwise only live room more than 256 MiB below the plan overrides it. Both fallbacks warn. It changes which path computes an expert (GPU or CPU), not the arithmetic of either. `qwen4exp` packs (Flash-Next, Qwen4-MoE) have all of these; other models the draft policy and batch rounds. For benchmarks. Config: `"reproducible": true` under `engine`. |

On the Qwen4 request decode loop, `--decode-timing` prints `basalt decode timing` and `basalt decode host`.
The first summarizes verify, commit/emit and drafting; the second breaks out host phases at the loop's timing
marks. The `profile read` and `draft prof read` marks do little without `--profile`. Adaptive copy-worker
time overlaps the loop. Swap MiB count submitted expert copies into devices that run layers (including
promotions from peers) and evictions back to RAM, not refills of the peer cache. Batch slot reports use
shared verify timings and the engine's adaptive totals while the slot was active. These may include
other slots' work and must not be summed across slots.

## Image input

Every request with media prints one line with its totals:

```
[server] images=2 videos=0 image_tokens=864 vision_mode=gpu0 media_ms=214.6
```

`basalt serve --debug` adds one line per image and one per video. A line never names the source's path or URL:

```
[server] image 1 src=data bytes=48213 format=PNG size=4032x3024 canvas=768x576 tokens=432 cache=new read_ms=12.4 ms=118.4 scaled=4% digest=6f2c1a9b
[server] warning: image 1 is 4032x3024 and the canvas keeps 4% of its pixels (768x576); fine detail in it may be lost
[server] image 2 src=url bytes=30122 format=PNG size=800x600 canvas=800x600 tokens=475 cache=hit read_ms=3.1 ms=0.0 digest=c4e1d20f
[server] video 1 src=data bytes=7412003 groups=12 rows=256 tokens=3072 seconds=0.48 cache=new ms=812.0 digest=8a1b2c3d
[server] image 3 src=file bytes=? format=? size=? canvas=? tokens=? cache=? ms=0.0 status=refused
```

`src` is `data`, `url`, `file` (a `file:` URL) or `path`. `bytes` is the picture as the encoder read it, after the server
converted a format it does not read itself to PNG. `format` and `size` come from those bytes' own header (`size=?` for a
format whose header carries no size), so a JPEG the server converts shows as `PNG`. `canvas` is the picture after the
encoder fitted it: 32 pixels per token side for a merged grid, or the size its processor read it at for a model that
places its rows as a sequence (Gemma 4, DeepSeek-V4: the reply's `fit=WxH`). It differs from `size` when the picture was scaled. `canvas=seq`
means the model places the picture's tokens as a sequence and its encoder reported no size, and `canvas=?` that no figure
came back. `tokens` is the image tokens the prompt gets.

`read_ms` is the server's own time to fetch the source and convert it (a hit skips the conversion, so it is the fetch),
and `ms` the encoder's time for the picture, `0.0` on a hit. `scaled=N%` is the share of the picture's own pixels the
canvas holds, printed whenever it is not 100: below 100 the picture was made smaller, above 100 it was made larger. A
warning follows when it is below 50 (detail may be lost) or above 200 (the extra tokens add no detail). The pack does
not tell the server its image token budget, so the line gives the effect (the canvas and the share held) rather than
naming the budget. `digest` is the first 8 hex characters of the SHA-256 of the rows the encoder published: a hit and a
fresh encode of the same picture show the same digest. `cache=new` means this request encoded the picture and
`cache=hit` that an earlier one did.

A video's line gives its records, its rows per record and its token count, the last group's time in `seconds`, the
server's read time in `read_ms` and the encoder's time in `ms`.

A request whose picture cannot be read still gets its lines: the picture was never read, so `bytes`, `format` and
`size` say `?` too, and its line ends in `status=refused` (`data:` URLs that are not base64, a refused URL, a picture
over 32 MiB or over 64 megapixels). In a request refused while encoding, the picture that got no figure ends in
`status=refused` with `canvas=?`, `tokens=?` and `cache=?`; a picture with figures was encoded, and its line says what
it cost, so the log says which picture the error is about.

`python3 -m serve.checkimage FILE --model PACK` encodes one picture with the sidecar, with no model loaded, and prints
the same line: it tells an encoder fault from a model fault, and it runs where the pack does not fit the card. The pack
must carry a sidecar encoder: a model whose pictures are encoded inside the engine (Gemma 4, DeepSeek-V4, Inkling 2,
Hy4-flash) needs `--vision dynamic` on a real server, and the check refuses it.

`/v1/status` carries the totals since start as `media`: `images`, `image_hits`, `image_tokens`, `image_refusals`,
`last_ms`, `videos` and `video_tokens`. `images` counts every picture a request asked for, so the total does not depend
on success; `image_refusals` is the part that did not arrive (a request whose sources could not be read counts all of
its pictures). `GET /metrics` (Prometheus text with `?format=prometheus` or an `Accept` header, `basalt_*` names) adds
`basalt_images_total`, `basalt_image_cache_hits_total`, `basalt_image_tokens_total`, `basalt_image_refusals_total`,
`basalt_videos_total`, `basalt_video_tokens_total` and the histogram `basalt_image_encode_seconds`.

## Dumps and speculation tests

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
| `--diag-tier-frozen` | CLI, serve | Expert tier: no bus fetches and no promotions, so which experts run on the card never changes after load. A repeatability knob for reproducing or bisecting a run, not a way to fit more or go faster. One flag for every model. |
| `--diag-drafter-gpu DEV` | CLI, serve | DeepSeek: the card the drafter runs on. |
| `--force-zero-doorbell` | serve | Scheduling test on a card that cannot hold every expert. The output is wrong by design. |

## Experts and n-gram table

| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--ple-delay-us U` | engine | 0 | Fault injection: each n-gram row read completes no earlier than U microseconds. Settings of the table's reads (`ple-io`, `ple-row-cache`, `ple-inflight`) are in [configuration](index.md#expert-cache-and-memory). |
| `--diag-tier-ram N`, `--diag-tier-vram N` | CLI, serve | off | Hold N experts per layer in the RAM tier, and at most N per layer in the VRAM tier, whatever fits. For reproducing and bisecting placements. |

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

## `basalt-plan`

`bin/basalt-plan` (built with the `qwen4exp` model) prints how the expert tier is sized: the slots the VRAM holds after the fixed costs. It starts no engine.

| Option | Default | What it does |
| --- | --- | --- |
| `--max-context N` | the engine's | Context to plan for. |
| `--vram BYTES` | the free VRAM | VRAM to plan within. |
| `--dense B`, `--embd B`, `--workspace B` | the model's | Bytes of dense weights, embedding and workspace. |
| `--state B` | the geometry's own recurrent state and convolution history | Bytes of non-evictable state. |
| `--pool B` | the budget after the fixed costs | Set the expert budget directly. |

## Environment variables

| Variable | What it does |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | Narrows the cards the engine sees; `gpu` numbers count within its list ([GPUs](gpus.md)). |
| `CUBLAS_WORKSPACE_CONFIG` | When unset, adapters that supply their own cuBLAS workspaces (currently `qwen4exp`) set `:16:8` for the default pool. An explicit value takes precedence; other adapters leave it unchanged. |
| `NO_COLOR` | Turns off the colored error and warning lines of the server's console. |
| `BASALT_I8_RASTER` | The int8 prompt GEMM's raster group in token tiles: `0` tokens fastest, N that many tiles a group. Unset: tokens fastest below 64 MB of L2, 4 tiles above. |
| `BASALT_QSA_UNION_CAP` | Qwen4-35B-A3B and Flash-Next prompt reads: cap of the sparse-attention union kernel in blocks, 1 up to its limit. For sweeps; the output is deterministic for a cap. |
| `BASALT_QSA_DUMP` | Path: append each prompt chunk's sparse-attention selection to this file, to compare with another implementation. |
| `BASALT_EXP_DRAFT_COST` | `1`: batch rounds price their draft rows in the draft cost model. An experiment switch. |

Build-time variables (`BASALT_MODELS` and the other CMake options) are in [building](../building.md).
