# Configuration reference

Every setting: server options, engine flags, and the sampling fields. Effects on speed and precision: [running](../running.md),
[precision](../precision/index.md).

- [How settings are given](#how-settings-are-given) · [Automatic settings](#automatic-settings) · [Server](#server) · [Model and GPUs](#model-and-gpus)
- [Context and KV](#context-and-kv-cache) · [Expert cache](#expert-cache-and-memory) · [Prompt](#prompt-processing) · [Drafting](#drafting)
- [Slots](#slots) · [Conversation cache](#conversation-cache) · [Vision](#vision) · [Adapters and control vectors](#adapters-and-control-vectors)
- Pages: [models and the router](models.md), [adapters](adapters.md), [sampling](sampling.md), [adaptive tier](adaptive.md), [frozen tier and reproducible mode](placement.md), [examples](examples.md), [checking a config file](config-check.md), [doctor's JSON report](doctor-json.md), [diagnostics](diagnostics.md) (diagnostic and measurement flags, `basalt-bench`, `basalt-plan`, environment variables)

## How settings are given

```sh
bin/basalt serve --config basalt_config.json [options]
bin/basalt serve MODEL.basalt [--python PY] [options]
```

- **Server options** (the Python server): model, address, port, slots, vision, logging. `--name value` on the command line.
- **Engine flags** (`bin/basalt --help`): context, KV, expert cache, prefill, speculation. Given like any flag; the server passes them
  on in order and asks the engine which it accepts.

A config file is one JSON object. Outside a quoted string, `//` starts a comment that runs to the end of the line.
`models` lists the models; `engine` applies to every model that takes it; `server` is shared:

```json
{ "version": 2, "models": [{ "model": "model.basalt", "kv": "int8" }],
  "engine": { "resident-experts": true }, "server": { "port": 8080 } }
```

- Where a setting goes in a config file: `server` is the `server` block; `entry or engine` is a model entry or the top-level
  `engine` block, which sets it for every model whose entry does not set its own; `entry only` is a model entry only.
- **Flash-Next** in the rows below names the `qwen4exp` engine, which also runs Qwen4-35B-A3B: a row for Flash-Next applies to both unless it names a value for one.
- Keys are flag names without dashes. Switches are `true`. A repeatable option (`allowed-host`, `cors-origin`, `image-url-host`,
  `image-dir`) takes a list. `model` paths are relative to the file.
- Numbers are strict. An integer flag or config value takes a whole number only: `8k`, `1e9`, `0x10` and `32768.0` are refused
  with `--X needs an integer within range`. A real-valued flag refuses `nan` and `inf`.
- [`basalt_config.schema.json`](basalt_config.schema.json) is the file's JSON Schema: the keys of each block and the type of each
  value, for an editor's completion and checks. The server's own checks of a value stay the server's.
- A row that names its models (Flash-Next only, DeepSeek only, ...) stops the start in a model entry or on the command line of another model; in the top-level `engine` it is left out for that model, with a start line ([checks at start](models.md#checks-at-start)).
- Precedence: command line, then config file, then defaults; `--model` and `--alias` do not go with `--config` (its entries name the models).
  A wrong block or an unknown name stops the start. `api-key` and `api-key-file` cannot be in a file.
- The defaults are the fastest settings that need no knowledge of the machine. The keys that change output or memory (8,192 context,
  fp16 KV) are kept for you to set.

## Automatic settings

When left out, the engine picks `peer-exclusive`, `resident` (`resident-budget-gib`), `pool-affinity` and `pool-workers`. A given value
always wins. It prints one `[server] auto` line, where `ram-experts` is the `resident` amount (the experts held in RAM, not the whole model):

| Setting | Rule |
| --- | --- |
| `peer-exclusive` | Flash-Next only. On only with a peer card, when the full expert set does not fit in free RAM but the set without the peer's share does |
| `resident` | Flash-Next only. Free RAM above the safety floor, capped at the experts the GPUs do not hold. On Windows and WSL2, when the copy is page-locked, its whole arena (the experts, the adaptive swaps' free places and the prompt path's lend region) is also capped at 45% of the machine's total RAM: the cap packs the hottest experts first, and keeps the lend region when the cap holds the whole set and the experts run on one card (a peer start pins the experts and places alone) |
| `pool-affinity` | `auto` |
| `pool-workers` | physical cores minus the host thread; on hybrid CPUs, P-cores minus one plus the E-cores (low-power E-cores take no worker where the Linux kernel lists them), less where an eighth of the logical CPUs (at least two) would not stay free; on non-hybrid SMT CPUs, physical worker cores plus half the SMT siblings (leaving at least two logical processors beside the host thread). The first decode windows measure that count against the smaller count (half the E-cores on hybrid, physical worker cores on SMT) and keep the faster of the two (one info line names it; Inkling 2 Mini runs the smaller count unmeasured) |

On WSL2, a guest can expose all CPUs as one class with one thread per core. When at least 12 workers
fit and the CPU quota does not reduce the count, the automatic pool also measures two thirds of that
count rounded down. Setting either pool option skips this comparison. Inkling 2 Mini keeps the
initial count on these guests because its pool does not measure decode batches.

On a hybrid or non-hybrid SMT CPU with neither `pool-workers` nor `pool-affinity` given, the pool times two counts on
the first decode windows: P-cores minus one plus half vs all E-cores (hybrid, where the second count leaves an eighth
of the logical CPUs free, at least two, so on a hybrid CPU without SMT it is lower—20 on 8 P-cores and 16 E-cores—but
never below the first), or physical worker cores vs adding half the SMT siblings (non-hybrid SMT, leaving at least two
logical processors beside the host thread, clamped by cgroup quota); where the two are equal nothing is measured. It
keeps the faster of the two; a result within 2% keeps the smaller count. A given `pool-workers` skips the measurement
and runs that count. The measurement compares only those two counts and does not try a count between them; on some CPUs
a count between the two is faster, so it can pay to try a few values of `--pool-workers` with `basalt-bench`.

## Server

[Server options](server.md#server)
<a id="json-schema-patterns"></a> · [JSON Schema patterns](server.md#json-schema-patterns)
<a id="allowed-tools-in-responses-requests"></a> · [Allowed tools in Responses requests](server.md#allowed-tools-in-responses-requests)

## Model and GPUs

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `gpu` | entry or engine | `"0"`, `"0,1"`, `"all"` | GPU 0 alone | Cards, numbered as `nvidia-smi`. The first is the main card; `all` is every visible card in order. Unset with more cards visible: one warning at start. `basalt` and `basalt-bench` take it too. [GPUs](gpus.md) |
| `gpu-mode` | entry or engine | `"peer"`, `"split"`, `"pool"` (server only); `"tensor"` (Qwen4-35B-A3B and Mistral 5 Nano, two cards) | none | What the cards do together. Required when `gpu` names two or more cards, an error with one. `basalt` and `basalt-bench` take it too. [GPUs](gpus.md#modes) |
| `gpu-share` | entry or engine | `"3,1"` | by the mode | Relative shares, one positive number per card in the order of `gpu`. `basalt` and `basalt-bench` take it too. [GPUs](gpus.md#shares) |
| `peer-reserve-mib` | entry or engine | MiB, or a list | 600 | VRAM each peer card keeps free (a list gives one value per peer, in `gpu` order) after its experts and prompt buffers. Raise it when the start says the peer's buffers do not fit. [GPUs](gpus.md#two-16-gb-cards) |

## Context and KV cache

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `max-context` | entry or engine | tokens | 8192 | Longest context. Every slot reaches it. The KV cache grows with it. |
| `kv` | entry or engine | Flash-Next and Qwen4-35B-A3B: `fp16`, `int8`, `nvfp4`, `k8v4`, `k8v5` (experimental); DeepSeek: `fp8`, `fp16`; Qwen3.8-27B: `fp16`, `int8`, `nvfp4`, `k8v5` (experimental); Qwen3.6-35B-A3B: `fp16`, `int8`, `nvfp4`, `k8v5` (experimental); Hy4-flash: `fp16`, `fp8`, `int8` (experimental), `nvfp4` (experimental), `f32`; Inkling 2 Mini: `fp16`, `fp8`, `int8`, `nvfp4`; ERNIE-5.5-Flash: `fp8`, `fp16`; Gemma 4: `fp16`, `fp8`, `nvfp4`; Mistral 5 Nano: `fp8`, `int8`; Muse Glimmer 1.5: `fp16`, `fp8`, `int8`, `nvfp4` | Flash-Next `fp16`, Qwen4-35B-A3B `fp16`, DeepSeek `fp8`, Qwen3.8-27B `fp16`, Qwen3.6-35B-A3B `fp16`, Hy4-flash `fp16`, Inkling 2 Mini `fp16`, ERNIE-5.5-Flash `fp8`, Gemma 4 `fp16`, Mistral 5 Nano `fp8`, Muse Glimmer 1.5 `fp16` | KV storage. Qwen3.8-27B: `int8` takes about half of `fp16`'s memory per position, `nvfp4` about a quarter. `nvfp4` supports one card, `peer` and `split` and cannot be combined with `kv-resident` ([guide](../models/qwen38-27b.md#memory)). Flash-Next and Qwen4-35B-A3B: `int8` halves VRAM (recommended for Qwen4-35B-A3B; `fp16`, `int8` and `nvfp4` are the measured values, [guide](../models/qwen4-35b-a3b.md#memory-and-cards)); `nvfp4` is 4-bit after rotation (E2M1 codes with an E4M3 scale per 16 values), about half of `int8`'s memory, and shares windows resident or streamed; `k8v4` keeps K in unrotated int8 and stores V in rotated Q4_0 (4 bits per value, one fp16 scale per 32 values, 816 bytes per cell against `int8`'s 1,056); `k8v5` rotates both sides and packs K as Q8_0 and V as Q5_1 (Flash-Next 928 bytes per cell, 45.3% of fp16; Qwen3.8-27B 29 KiB per position against `int8`'s 33; Qwen3.6-35B-A3B 9.1 KiB against 10.3); `k8v4` does not run with `kv-resident`, and `k8v5` keeps every cell on one card. DeepSeek: `fp8` rounds as the model's reference (FP8 window rows, FP4 compressed rows and index keys, 920 bytes per position); `fp16` keeps the unrounded values (3,200 bytes per position). Hy4-flash: `fp8`, `int8` and `nvfp4` compress the sparse layers' latent rows (INT8 and NVFP4 experimental), `f32` keeps them in fp32 (twice `fp16`'s memory). Inkling 2 Mini: `fp8` halves the full-attention caches (E4M3, unit scale), `int8` stores signed 8-bit codes with an fp16 scale per 64 channels (18 KiB per position), and `nvfp4` stores E2M1 codes with an E4M3 scale per 16 channels on the 8 full-attention visits (10 KiB per position; fixed sliding-window rings stay FP8; [guide](../models/inkling2.md#memory)). ERNIE-5.5-Flash: `fp8` stores compressed HCA rows (128:1), FP8 MLA-DSA latent rows and MXFP4 indexer keys (~4.5 KB per position vs. ~8.7 KB in `fp16`; [guide](../models/ernie55.md#memory)). Gemma 4: `fp8` stores the attention caches as unit-scale E4M3 ([guide](../models/gemma4.md)). Muse Glimmer 1.5: `int8` stores signed 8-bit codes with an fp16 scale per 64 channels (272 bytes per position and layer against `fp16`'s 512), `fp8` unit-scale E4M3, `nvfp4` Meta's recipe: the 13 global layers store E2M1 codes with an E4M3 scale per 16 channels (144 bytes per position and layer) and the 39 window layers keep fp16 ([guide](../models/museglimmer.md#memory)). Mistral 5 Nano: `fp8` stores the sparse attention's rows as the release does (E4M3 with a power-of-two scale per 128 channels, 528 bytes per position and layer), `int8` the same rows as signed 8-bit codes with a scale per 128 channels. A model refuses another model's values, naming the accepted ones; `/v1/models` lists them per model as `kv` ([models](models.md#requests-and-turns)). |
| `kv-resident` | entry or engine | cells (Flash-Next and Qwen4-35B-A3B: min 20,480; from 10 verify rows, 2,056 cells a row), `host` (Hy4-flash, Mistral 5 Nano, Muse Glimmer 1.5) or `auto` (Muse Glimmer 1.5), or `0` | 0 | Qwen3.8-Flash-Next, Qwen4-35B-A3B and Qwen3.8-27B: keep N cells of KV in VRAM and the rest in pinned RAM (`int8`, `k8v5` and `nvfp4` slots share batch windows on Flash-Next/Qwen4-35B-A3B; Qwen3.8-27B keeps the first N positions on the card and reads the rest over the bus, [guide](../models/qwen38-27b.md#memory)). Hy4-flash: `host` backs the sparse layers' latent KV rows with NVIDIA host NUMA VMM (pinned host RAM mapped into the GPU) while keeping the pooled indexer keys and sliding-window rings in VRAM; numeric N > 0 and `auto` are refused. Mistral 5 Nano: `host` backs elastic KV cache cells with NVIDIA host NUMA VMM (pinned host RAM mapped into the GPU) instead of VRAM, freeing VRAM for expert homes; numeric N > 0 and `auto` are refused. Muse Glimmer 1.5: `host` backs the 13 global layers' elastic KV cache cells with NVIDIA host NUMA VMM (pinned host RAM mapped into the GPU) while keeping the sliding-window rings in VRAM; `auto` keeps as many global layers in VRAM as fit and spills only the overflow to host NUMA VMM; numeric N > 0 is refused. |
| `kv-disk` | entry or engine | directory | none (off) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Back streamed K/V blocks on disk in `DIR` (unbuffered `DirectFile` I/O), keeping only VRAM resident slots, compact scales, and a small staging ring in RAM. Supports `--kv int8` (codes + scales) and unquantized `--kv fp16` (raw FP16 blocks). Requires an explicit positive `--kv-resident N` (min 20,480; from 10 verify rows, 2,056 cells a row), and a single active conversation. |
| `rope-scaling` | entry or engine | `none`, `linear`, `yarn` | model's, else `none` | Flash-Next and Qwen3.8-27B. Extend past the trained length (Qwen3.8-27B: `--max-context` up to 262,144 x `rope-scale`). Fixed for the run, and it changes every position's rotation, short prompts too ([precision](../precision/qwen38-27b.md#context-past-262144)). |
| `rope-scale` | entry or engine | number | model's, else 1 | Flash-Next and Qwen3.8-27B. Factor for `linear` and `yarn`. |
| `rope-freq-base`, `rope-freq-scale` | entry or engine | number | 0 (model's own) | Flash-Next and Qwen3.8-27B. Raw RoPE values. Leave at 0 unless you know them. |
| `yarn-orig-ctx`, `yarn-ext-factor`, `yarn-attn-factor`, `yarn-beta-fast`, `yarn-beta-slow` | entry or engine | number | 0 (the model's 262144), auto, 1, 32, 1 | Flash-Next and Qwen3.8-27B. YaRN parameters, as in llama.cpp. |

## Expert cache and memory

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vram-reserve-mib` | entry or engine | MiB | unset: each model's own spare (700 on Flash-Next, which lowers it to 300 on a card with too few slots; 544 on Qwen4-35B-A3B (700 on Windows and WSL2, which page device memory), also lowered to 300 on a card with too few slots; 1 GiB on Gemma 4, Inkling-2-Mini and Muse Glimmer 1.5; 512 MiB on Hy4-flash; 512 MiB on Mistral 5 Nano) | VRAM kept free on the main card for graphs, scratch and the head. Flash-Next and Qwen4-35B-A3B count what they load after the expert cache (the windows' buffers and graphs, what the first requests allocate) beside it, so that much is free once the engine is ready and between requests, and only a request's scratch comes out of it. A value given means the same on every model and is kept, 0 included. The one exception is a floor the model needs (128 MiB on Linux, 256 on Windows and WSL2, which a driver pages below; GLM's late-loading room can set it higher): a smaller value is raised to it, and the start log's `VRAM reserve` line says so. Inkling-2-Mini sizes its spill and sessions against the asked reserve and refuses a load that cannot meet it. |
| `resident-experts` | entry or engine | switch | on with a profile | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Keep experts the GPU does not hold in page-locked RAM. Falls back to a file mapping when RAM is short. |
| `resident-budget-gib` | entry or engine | GiB | auto | At most N GiB of experts in RAM, hottest first. |
| `mmap-experts` | entry or engine | switch | off | Qwen3.8-Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano. Use a file mapping instead of the RAM copy. Mistral 5 keeps expert homes in VRAM. On one discrete GPU it can fill spare slots from the file using 16 pinned staging buffers (about 51 MiB for Nano MXFP4). Refilling slots borrowed by a prompt can delay the first token but speed up decode. If staging fails, the homes still work. The first rounds after a restart run slower while pages fault in, so drop them from benchmarks. |
| `shared-expert-arena` | entry or engine | file path | off | Qwen3.8-Flash-Next and Qwen4-35B-A3B. One shared file for the resident arena across processes (put it on `/dev/shm`). The first engine fills it. Later engines reuse it while the source file is unchanged. After replacing or modifying the pack, use a new arena file. |
| `expert-profile` | entry or engine | file | `data/profiles/<arch>-<layers>x<experts>.prof` | Which experts start in VRAM. |
| `expert-profile-save` | entry or engine | file | off | Qwen4-35B-A3B, Flash-Next and DeepSeek-V4.1. Save learned placement on exit and between requests for the next start. Qwen4 ranks resident experts first. DeepSeek counts decode lookups and reorders only experts of equal size in the same layer. On DeepSeek an explicit `--expert-profile` takes precedence over the saved file at startup. Use a separate path per engine and pack. |
| `expert-profile-save-every` | entry or engine | minutes | 10 (`0` = on exit only) | Minimum minutes between saves. A periodic save waits for the last active request to finish. Zero saves on exit only. |
| `resident-cpu-experts` | entry or engine | switch | off (implied by `resident-experts`) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. With `mmap-experts`: keep RAM-resident experts in ordinary RAM. |
| `vram-elastic` | entry or engine | switch | off | Flash-Next only. Hold the expert cache in segments so `POST /v1/vram` can lend VRAM between requests ([queued while a request runs](../running.md#lending-vram-post-v1vram)). |
| `vram-segment-mib` | entry or engine | MiB, at least 64 | 512 | Flash-Next only. Segment size for `vram-elastic`. |
| `ple-io` | entry or engine | `direct`, `ram` | `direct` | Qwen4-35B-A3B, DeepSeek and Hy4-flash (the models with an n-gram table). `direct`: rows are read from the SSD in 4 KiB reads, so the table takes no RAM of its own; `ram`: the whole table is locked in RAM at start (in transparent huge pages where the system gives them), which reads its rows faster and takes the RAM. A rotational disk needs `ram`. On ZFS, keep the pack on a dataset with a small `recordsize` such as 16K: each of these reads fetches a whole record, so 1M records slow both prompts and decode. Set it before copying the pack there; a file keeps the record size it was written with. On Linux the GPU driver holds the lock, so the process's locked-memory limit (`ulimit -l`, systemd `LimitMEMLOCK`) does not cap it. |
| `ple-row-cache` | entry or engine | rows | 1048576 (`0` = off) | Qwen4-35B-A3B and DeepSeek V4.1. Bounded cache of fetched n-gram rows with `--ple-io direct`. Row size depends on the pack. The index uses 8 bytes per slot up front; row data is allocated as the cache fills. `--ple-io ram` loads the table instead. |
| `ple-inflight` | entry or engine | integer, at least 1 | 256 | Qwen4-35B-A3B. Outstanding SSD reads of the n-gram table with `ple-io direct`. |
| `expert-cache` | entry or engine | `auto` or a count | `auto` | Expert blobs kept in VRAM. `auto` takes what fits after weights, session and reserve. A count is honoured exactly or the start is refused with a one-line message (what fits, the free VRAM, the reserve); it is never trimmed. |
| `ram-reserve-mib` | entry or engine | MiB | 2048 | RAM left free for the rest of the system. The expert tiers take what is above it after the engine's own host buffers, and the serving RAM guard holds it. `0` keeps nothing and turns the guard off. [memory floors](../running.md#memory-floors) |
| `adapt-every` | entry or engine | windows | 1 on a server, 4 with `gpu-mode split` (`0` = off) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. An adaptive round every N windows. [adaptive](adaptive.md) |
| `adapt-swaps` | entry or engine | integer | 96 (`0` = off) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Most experts one round swaps into the main GPU. [adaptive](adaptive.md) |
| `peer-adapt-swaps` | entry or engine | integer | `adapt-swaps` | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Most experts one round swaps into the peer card. |
| `adapt-decay` | entry or engine | number | 0.85 (0.7 with `gpu-mode split`) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Factor applied to routing counts after each round. [adaptive](adaptive.md) |

## Prompt processing

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `prefill` | entry or engine | `auto`, `auto:N` (N = 8192, 16384, 32768 or 65536; another N rounds down to one of them, at least 8192), or tokens | `auto` | Flash-Next and Qwen4-35B-A3B. Prompt chunk size. `auto` can shorten the first chunk to overlap n-gram reads. |
| `prefill-cpu-share` | entry or engine | 0 to 1 | 0.6 | Qwen3.8-Flash-Next and Qwen4-35B-A3B. Share of streamed prompt experts the CPU computes. Fixed, so output is the same run to run. |
| `short-read` | entry or engine | tokens | 64 (`0` = off) | Flash-Next only. A fresh part of at most N tokens is read through decode windows. |
| `no-prompt-skip` | entry or engine | switch | off | DeepSeek only. Run every row through every layer, the last one up to its attention. Slower; the same math. [precision](../precision/deepseek41.md#prompt-skip) |

## Drafting

Unless `relaxed-drafting` is on, output is exactly plain decoding's.

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `spec` | entry or engine | integer | 8 (MTP; 4 on Mistral 5 Nano), 8 with `--suffix-draft` or 6 with `--suffix-draft 0` (DeepSeek DSpark / Hy4 DFly2), 16 (Qwen3.8-27B, Muse Glimmer 1.5 30B; Inkling 2 Mini with `--suffix-draft`, 8 with `--suffix-draft 0`), 8 (ERNIE-5.5 DSpark), else 0 | Verify windows of at most N tokens (Qwen3.8-27B: up to 16, or 32 with the UBTree drafter). `0` or `1` turns it off. |
| `drafter` | entry or engine | `dmtp`, `dflash2`, `mtp` | `dmtp` on one card or beside a peer when the pack has its section, else `dflash2`, else `mtp` | A pack with both an MTP and a DFlash 2 block drafter (Qwen4-35B-A3B): which one drafts. `dmtp`: the MTP drafts the first token and a DFlash 2 block the rest behind it; `dmtp` does not run with a layer split or `gpu-mode tensor`. |
| `draft-vocab` | entry or engine | file or `none` | Inkling 2 Mini: the shipped `data/draft-vocab/inkling2-dflash2.txt`; Mistral 5 Nano: the shipped `data/draft-vocab/mistral5-mtp.txt`; Qwen4-35B-A3B: the pack's | The token list the drafter's head scores. Inkling 2 Mini and Mistral 5 Nano: a text list of ids (the DFlash 2 drafter's, the MTP block's), `none` scores the whole vocabulary. Qwen4-35B-A3B: int32 ids (the converter's `--draft-vocab` form, checked at start) in place of the pack's `mtp/draft_vocab`; a head that scores the whole vocabulary refuses it. [drafting](../models/qwen4-35b-a3b.md#drafting) |
| `draft-experts` | entry or engine | DeepSeek: 32, 64, 96, 128, or 0; ERNIE-5.5-Flash: 0 to 128 | DeepSeek 32; ERNIE-5.5-Flash sized by the main card's free VRAM | DeepSeek and ERNIE-5.5-Flash. DeepSeek: experts each drafter stage keeps (`0` = all 128). ERNIE-5.5-Flash: hot drafter experts each stage caches on the main card (`0`: none; a larger value is 128; a negative one is the default). |
| `suffix-draft` | entry or engine | tokens | 3 (`0` = the drafter only) | Every model but GLM, Mistral 5 Nano and Muse Glimmer 1.5. Prompt lookup: fill a window from an earlier repeat of at least N tokens. Its index takes host RAM by `max-context`: 64 MiB per slot at 262,144 tokens. |
| `mtp-max-t` | entry or engine | integer | 0 (= `spec`) | Flash-Next only. Caps the MTP's own windows. |
| `mtp-window` | entry or engine | cells | 32768 (`0` = all) | Qwen3.8-Flash-Next and Qwen4-35B-A3B. The MTP drafter attends to the last N cells. |
| `relaxed-drafting` | entry or engine (`[P]`) | `true` or 0 to 1 | off | Flash-Next only. **Changes output.** Under sampling, keeps a draft the model gives probability P or more. Greedy, `logit_bias`, JSON and tool calls stay exact. [precision](../precision/qwen38-flash-next.md#relaxed-drafting) |
| `route-tail-skip` | entry or engine (`[R]`) | `true` or 1 to k-1 (k: the model's routed experts per token; 1 to 9 on Flash-Next, 1 to 7 on Qwen4-35B-A3B) | off | Flash-Next, Qwen4-35B-A3B, DeepSeek, Hy4-flash and ERNIE-5.5-Flash. **Changes output.** Skips experts no GPU holds when they rank R or lower in every window entry; alone, R is k-1. Flash-Next and Qwen4-35B-A3B: needs the device MoE tail. [precision](../precision/qwen38-flash-next.md#lossy-routing-flags) |
| `route-prior` | entry or engine (`[LAMBDA]`) | `true` or 0 to 16 | off | Flash-Next, Qwen4-35B-A3B, DeepSeek, Hy4-flash and ERNIE-5.5-Flash. **Changes output.** Adds LAMBDA to held experts' router scores; alone, LAMBDA is 0.5 (DeepSeek 0.1, Hy4-flash 0.01, ERNIE-5.5-Flash 0.05). Flash-Next and Qwen4-35B-A3B: needs the device MoE tail. [precision](../precision/qwen38-flash-next.md#lossy-routing-flags) |

## Slots

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `max-running` | entry or engine | 1..64 | 1 | The most requests that run at once, vLLM's `max_num_seqs` (running.md). 1 given is the same as leaving it out, on every model. The batch windows and the slots' shared buffers are sized for it at start, so more slots reserve more memory. Slots come from the model's KV pool, made beside one conversation of the whole `max-context`, on one card or several: a card that cannot hold them all beside it gets fewer (the start log says how many), never a smaller context. GLM and ERNIE run one slot and refuse it. |
| `kv-pool` | entry or engine | true, `"full"` or a token count | true | A model with a KV pool backs every slot's cells from one pool, each slot reaching the whole `max-context`. `true`: it grows and shrinks with the conversations. A count (`300000`, `"300k"`, `"1M"`): that many tokens of KV held from start, a floor; above it the pool grows and shrinks as with `true`. `"full"`: each of `max-running` slots holds its whole `max-context`, all allocated at start and never trimmed (`max-running` 1 holds one). A floor that does not fit is refused with the largest count that does. |

With `max-running` set, the JSON `/metrics` response gives `engine.batch_slots_asked` and `engine.batch_slots_granted`
at each start. A solo engine grants one request. In a request pool these figures describe the first replica,
while `live.slots.total` counts the whole pool.
In `/v1/status`, `concurrency.serving` is the capacity and `concurrency.requested` is the requested number,
or the capacity when there is no explicit request.

When the engine reports a memory limit, `engine.batch_slots_reason` names it. For `whole_context_slot_does_not_fit`,
`batch_slots_needed_mib` covers one conversation plus a full-context slot on `batch_slots_cuda` (the start log's CUDA
index). For `slot_budget` and `slot_allocation_failed` it covers the next slot alone. `batch_slots_free_mib` gives the
free memory when measured and `batch_slots_kept_mib` the amount set aside in the budget.

## Stalled requests

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `stall-seconds` | entry or engine | seconds | 60 (`0` = never) | End the engine when a served request's heartbeat (a token, a prompt chunk, a verify window) stops for this long, so the server starts it again instead of a stuck kernel holding the GPU. Raise it on a pack whose prompt layers read experts from the SSD: such a layer can take longer than a decode step, and at the default it is ended mid-read (#1076). |

## Conversation cache

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `prompt-cache` | entry or engine | integer | 6 | Conversation checkpoints a conversation keeps, about 118 MB of RAM each on Flash-Next. `0` reads every prompt from the start. |
| `checkpoint-pool-mib` | entry or engine | MiB | 4096 | Page-locked RAM the checkpoints of every slot share, held from start (never more than the slots can hold). The pool is capped by the host RAM the load leaves; Flash-Next holds one conversation's checkpoints before its RAM copy, so the slots never take RAM from the experts. Past it the least recently used checkpoint leaves. An asked pool below two checkpoints stops the start; one that the RAM cap leaves below two is turned off with a warning, and the start goes on without a pool. |
| `prompt-cache-every` | entry or engine | tokens | `0` (off) | On one card, keep up to four checkpoints in RAM at multiples of N tokens so a changed message can resume before the edit. Requires `--prompt-cache`. Muse Glimmer needs a multiple of 2048 to align with its prompt chunks. Qwen4-exp packs (Flash-Next, Qwen4-35B-A3B) need every expert in the expert cache and can round differently when a read is cut at a checkpoint. |
| `late-edit-checkpoint` | entry or engine | switch | off | Save one earlier boundary for edits near the end of a long text read. Requires one slot, a spare checkpoint and no RAM or disk conversation tier. [Mistral 5 Nano](../models/mistral5.md#memory) uses a completed prompt pass with `prompt-cache-root` from 1 to 256. [Muse Glimmer](../models/museglimmer.md#memory) uses the last complete chunk before the turn on one card with `kv-resident` set to `host` and `prompt-cache-every` off. |
| `prompt-cache-root` | entry or engine | tokens | 2048 (`0` = never) | Checkpoint the end of the system prompt when it is at least this long. |
| `turn-token` | entry or engine | token id | the pack's | The token that opens a chat turn; checkpoints go at the last one. |
| `tail-role-token` | entry or engine | token id | -1 (off) | A short trailing turn that opens with this token keeps the checkpoint in front of it. |
| `conversation-cache-mib` | entry or engine | MiB | 0 (off) | RAM budget for parked conversations, including those from idle slots. |
| `conversation-cache-page-lock` | entry or engine | `"on"` or `"off"` | on | Page-lock the parked conversation RAM tier. With `"off"` the tier still works and the OS can swap its pages out. |
| `conversation-cache-prefault-mib` | entry or engine | MiB | 0 (off) | Optional background preparation of host buffers for Qwen4 and Mistral 5 conversation parking. The ready and in-flight buffers share the RAM cache budget when enabled. |
| `conversation-cache-slots` | entry or engine | integer | 4 | Most ordinary parked conversations; idle slots have their own count limit within the same RAM budget. |
| `conversation-cache-min-free-mib` | entry or engine | MiB | 2560 | Physical RAM kept free when parking. |
| `conversation-cache-min-tokens` | entry or engine | tokens | 0 | Park only conversations of at least this many tokens. |
| `conversation-idle-seconds` | entry or engine | seconds | 0 (never) | An idle conversation leaves VRAM once it has had no turn for this long: to RAM or the disk tier when one takes it, else it is dropped. Its cells go back to the KV pool and the expert cache. When a running request wants its room, an expired conversation no tier takes is dropped too, where without this setting it stays in VRAM. |
| `conversation-cache-eviction` | entry or engine | `lru` or `value` | `lru` | Which parked conversation leaves the RAM and disk caches first under pressure: the oldest, or the one whose reuse saves the least prompt reading per MiB kept. |
| `conversation-cache-park-mode` | entry or engine | `auto`, `stream` or `image` | `auto` | How a park reaches the disk tier. `auto` streams from the session when the RAM tier cannot hold the image or RAM cannot admit it. It also prefers streaming idle slots on integrated GPUs. `stream` streams wherever the disk tier will take it. `image` holds the whole image in RAM until the writer has it. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-disk-mib` | entry or engine | MiB | 0 (off) | Disk budget for parked conversations. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-disk-queue-mib` | entry or engine | MiB | 4096 | RAM limit for queued snapshots, including the one being written. Direct writes from a session bypass this limit; a park the RAM tier cannot hold is written from the session (`conversation-cache-park-mode`). Set `conversation-cache-disk-mib` to 0 to disable disk caching. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-disk-min-tokens` | entry or engine | tokens | the model's floor (8192 for most) | Store on disk only conversations of at least this many tokens; RAM parking is unchanged. |
| `conversation-cache-dir` | entry or engine | directory | model cache folder | Another folder for the disk tier. |

When `conversation-cache-mib` is enabled, every parked conversation counts toward that RAM budget, including idle slots' own. Idle-slot parks keep their own count limit (up to the larger of `max-running` and `conversation-cache-slots`). Retained K/V is dropped before evicting any park for space, with ordinary parks evicted before idle-slot parks. An image larger than the available RAM budget cannot enter the cache; the disk tier may take it instead. With the RAM tier disabled, idle-slot parks still use the physical RAM admission floor. When a live or idle-slot conversation spills straight to disk (between requests, on sleep, or at exit), `conversation-cache-disk-queue-mib` is the image tier's cap: in `auto`, a supported session writes from the session when the pre-capture estimate or the captured image (including vector capacities) exceeds that cap, including `0`; `image` never streams and skips a save above the queue cap. In `/metrics`, `conversation.parked` and `conversation.bytes` describe the RAM tier, and the `conversation.disk_*` fields describe the disk tier.

In `/metrics`, `conversation.bytes` also includes the retained pageable reuse buffer. In the park log, "of the tier page-locked" reports the current total locked for the whole tier. Linux `Mlocked` and `VmLck` counters measure OS-locked memory and exclude CUDA-registered host buffers such as expert storage.

## Vision

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vision` | entry or engine | `off`, `dynamic`, `cpu`, GPU number | `off` | Image input. A GPU number runs a sidecar on that card (a slice of its expert cache). `cpu` is slow. Needs a model with a vision projector. 32 MiB and 64 megapixels per image. [running](../running.md#vision---vision) |
| `vision-exe` | entry or engine | path | none | The sidecar encoder executable of a GPU-number or `cpu` `vision`. Default: `basalt-vision` (with the engine's suffix, `.exe` on Windows) beside the engine binary. |
| `vision-cache-mib` | entry or engine | MiB | 1024 | Server cache for encoded images and videos per encoder. Raise it above the combined embedding size to reuse long videos. Active requests can exceed this budget. Zero drops entries after use. With `media-cache` on, verified bytes also occupy RAM. The engine handle cache has its own limit. |
| `media-cache` | entry or engine | switch | off | With `vision` `dynamic`: an image seen before is sent to the engine as the embeddings it still holds, not encoded again, when the engine supports it. |
| `image-url-host` | server | `HOST` or `HOST:PORT`, repeatable | none | Allow `http(s)` image URLs on this host from other machines. [image sources](image-sources.md) |
| `image-dir` | server | directory, repeatable | none | Allow image files under this directory from other machines. [image sources](image-sources.md) |
| `image-remote-only` | server | switch | off | Treat this machine's requests as remote too. [image sources](image-sources.md) |
| `video-max-tokens` | entry or engine | 64 to 262144 | the model's own video budget, else 8192 | The most image tokens one video takes over all its frames. Video needs `vision` and FFmpeg 6, 7, 8 or 9 on the machine. [running](../running.md#video) |

Diagnostic flags: [diagnostics](diagnostics.md).

## Adapters and control vectors

[Adapters](adapters.md) beside a model, each a model name of its own: LoRA adapters, and control vectors on the residual stream.

<!-- flag rows: server engine -->
| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `adapter` | entry only | a file, `{"file": FILE, "scale": S, "layers": [A, B], "mode": "add", "decode-only": true}` or a list | off | Flash-Next, Qwen4-35B-A3B, Muse Glimmer 1.5, Mistral 5 Nano, DeepSeek 4.1 and Hy4-flash / Hy4.1-flash. A LoRA adapter or a control vector beside the model; with `base` in place of `model`, a model name of its own ([adapters](adapters.md)). |

## Thinking in Responses output

`/v1/responses` sends a reasoning item's thinking on exactly one channel, chosen by `reasoning.summary`:

| `reasoning.summary` | The thinking arrives as | Events |
|---|---|---|
| `auto`, `concise`, `detailed` | the item's `summary` (one `summary_text` part); no `content` | `response.reasoning_summary_part.added`, `response.reasoning_summary_text.delta` / `.done`, `response.reasoning_summary_part.done` |
| omitted, `null`, `none` | the item's `content` (one `reasoning_text` part); `summary` is `[]` | `response.reasoning_text.delta` / `.done` |

The summary channel carries the raw thinking at every level: Basalt does not summarize it. Codex asks for `auto` and
shows the thinking as its reasoning summary. Clients that read `reasoning_text`, as open-weight servers send it, omit
`reasoning.summary`. Any other value is refused (400). A reasoning item sent back in `input` reaches the prompt once,
from its `content`, else Basalt's own `encrypted_content`, else its `summary`.

## Imported Responses history

`/v1/responses` replays explicit `input_text` from an `agent_message` item as assistant history.
Basalt marks encrypted parts as unavailable without decoding them. An agent message with no readable
text is skipped. If no readable conversation remains, send the retained history or a new user message.
