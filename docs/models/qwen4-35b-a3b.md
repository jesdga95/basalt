# Qwen4-35B-A3B

Qwen's first Qwen4 release, on the Qwen4-Exp architecture (`qwen4exp`, the one [Flash-Next](qwen38-flash-next.md) runs) at its own
widths. Runs on one Blackwell GPU with the same command as any model: `basalt serve PACK`. What it supports next to the others:
[models](index.md). Rounding and quality: [precision](../precision/qwen4-35b-a3b.md).

## Pack

One `.basalt` file, built from the official BF16 checkpoint ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B))
and RadixArk's DFlash 2 drafter:

- Download: [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (`hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models`).
- Build it: [model file](../model-file/qwen4-35b-a3b.md).

Routed experts are NVFP4, rounded against statistics of the inputs each expert sees (weighted scales with error feedback); the
dense projections are int8 rows with one FP32 scale each, and the decode windows' output head an int8 copy of the same kind; the
hyper-connections are read as FP8 rows (E4M3, one BF16 scale each); the n-gram table is IQ4_NL, which is most of the file and is read from the
SSD (or from RAM with `--ple-io ram`); the vision tower, the MTP drafter with its draft vocabulary and the DFlash 2 drafter are
inside. Every stage and its quality cost: [precision](../precision/qwen4-35b-a3b.md).

Other sources convert with `convert.py --checkpoint`: RadixArk's NVFP4 checkpoint
([RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), calibrated expert scales) keeps its expert codes
and scales, and Qwen's FP8 checkpoint ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), block FP8 experts)
is dequantized and rounded to NVFP4 once.

## Architecture

40 layers (30 gated delta-net, 10 QSA sparse attention with an indexer), hidden size 2,048, 16 attention heads (2 KV heads of
256), 4 hyper-connection streams of rank 256, a per-layer n-gram embedding (PLE) on the second layer, and 256 routed experts per
layer (top-8) plus one shared expert. Partial rotary (a quarter of each head) with interleaved M-RoPE, native context
1,048,576. The pack's shape is the engine's `kA3b`: its kernels are built per shape, as Flash-Next's are.

## Chat

The pack names its chat protocol (`tokenizer.chat_protocol = qwen4`), and the server renders conversations with Qwen's own
encoder (`encoding_qwen4.py`, in `serve/models/qwen4_encoding.py`) rather than the compatibility Jinja template: tool
schemas, tool results in their own role, and the reasoning effort (`xhigh`, `high`, `low`, `off`) in the system turn.
The prompt is tokenized segment by segment, as the model's tokenizer reads the encoder's output: message text is data
(a control tag in it stays text) and no token spans two segments. Replies are read by token id, as the model's own
parser reads them: only the control tokens `</think>`, `<tool_call>` and `</tool_call>` end the thinking or open and
close a call, so the same characters written as ordinary text (prose about tool calling) stay text. Generation stops on
both `<|im_end|>` and `<|endoftext|>`. Sampling defaults are the checkpoint's `generation_config.json` (temperature
1.0, top-p 0.95, top-k 20); request fields win.

## Images and video

Images need `--vision dynamic` (`basalt serve` starts with vision off): the encoder borrows expert-cache slots for the size of the image it reads, so it holds no
VRAM between images. Images take up to 16,384 merged tokens (the processor's `longest_edge`, 16,777,216 pixels), at least 64.
A video takes up to 12,288 merged tokens over all its frames by default (the video processor's own budget), sampled at 2
frames a second; `--video-max-tokens` sets another budget, up to 262,144. Qwen's long-video setting (`longest_edge`
469,762,048, about 224k video tokens) is `--video-max-tokens 229376` with a context to hold it.

## Settings

Given on the command line or in a config file ([configuration](../configuration/index.md)):

| Setting | What it does here |
| --- | --- |
| `--ple-io direct` or `ram` | `direct` (the default) reads the n-gram table's rows from the SSD, so it takes no RAM of its own; `ram` locks the table in RAM at start and reads its rows faster. A rotational disk needs `ram`. |
| `--kv` | `fp16` (default) or `int8` (recommended). `nvfp4`, `q4_0`, `k8v4` and `k8v5` are accepted as on Flash-Next and are not measured on this model. |
| `--max-context` | Default 8,192, up to 1,048,576. |
| `--drafter`, `--spec` | `dflash2` (the default on one card) or `mtp`; `--spec` default 8, `0` turns drafting off ([drafting](#drafting)). |
| `--max-running` | The most requests that run at once, 1 to 64, default 1 (continuous batching: every slot's cells and state come from the KV pool; the batch windows are sized for N). |
| `gpu`, `gpu-mode`, `gpu-share` | Cards and what they do together: `peer` and `split` as on Flash-Next, and the server's `pool` (one engine per card). One card by default. |
| `--vision`, `--video-max-tokens` | Images and video ([images and video](#images-and-video)). |

```sh
bin/basalt serve Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 262144 --ple-io ram --vision dynamic
```

## Memory and cards

- **One card:** on a 32 GB card every expert is resident, and the n-gram table's rows are read from the SSD as they
  are needed (`--ple-io ram` locks the table in RAM instead, which reads its rows faster and takes the RAM).
- **16 GB cards:** the experts that do not fit stay in RAM in the shared expert tier, with the adaptive swaps placing the
  ones a conversation uses. On an RTX 5060 Ti alone (`"gpu": "1"`) drafting, images, video, tools and parallel slots all
  run. The shipped profile (`data/profiles/qwen4exp-40x256.prof`) was learned on that card.
- **Context:** `--max-context`, default 8,192, up to 1,048,576. `--kv int8` (recommended) or fp16.
- **Slots:** one request runs at a time unless `--max-running N` asks for up to 64, each slot's cells and recurrent state
  from the KV pool ([running](../running.md#concurrent-requests)). Requests beyond the slots queue
  and are admitted as the pool has room.
- **Several cards:** the engine is Flash-Next's, so `gpu-mode peer` (experts and prompt layers over up to 4 cards) and `split`
  (up to 8) take the same flags as there; neither is measured on this model. With several cards the MTP drafts: the DFlash 2
  drafter does not run with a layer split, and `--drafter dflash2` asks for it in the modes that allow it. The server's
  `gpu-mode pool` runs one single-card engine per card, each needing room for the model and its KV cache, with `--max-running`
  per card ([GPUs](../configuration/gpus.md#request-pooling)).

## Drafting

On by default (`--spec` default 8; `--spec 0` turns it off): on one card with the pack's DFlash 2 block drafter when it has
one (below), else and with several cards with its MTP drafter. Greedy output is bitwise the same
with drafting on or off. The converter gives the drafter a draft vocabulary (`data/draft-vocab/qwen4-mtp.txt`, the
`mtp/draft_vocab` section): its draft steps score those tokens' head rows, plus the conversation's own tokens that the list
lacks, instead of the whole 248,320-row head, from a copy of those rows. A pack converted without it drafts over the whole
head and is slower, as does a pack whose head is int8 rows (`head_i8`, the published pack): that head has no second copy.

RadixArk's DFlash 2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
0.8 GB of BF16 as released, stored rounded in the pack) joins a pack as its `dflash2` section and is then the default drafter on one card (`--drafter mtp` takes
the MTP instead; with several cards the MTP is the default and `--drafter dflash2` asks for the block drafter, which runs
without a layer split):

```sh
python3 tools/convert/convert.py --drafter Qwen4-35B-A3B-Dflash2 --into Qwen4-35B-A3B.basalt --undo-dir UNDO
```

It reads five target layers, each as the next layer's block input (the hyper-connection read's mixed rows), and drafts a
causal block of 7 tokens in one pass, its selector picking the path through the target head's top 16 candidates. With
the pack's draft vocabulary its head scores the list's base tokens and 1,024 context rows (the tokens the list lacks
that the conversations used: each draft's anchor, a prompt's latest 768) instead of every row. It is
much faster than the MTP on structured output (nearly every draft kept, over 7 tokens a window) and a little slower on prose. It runs on one card (no layer split).

## Looped adapter

An opt-in adapter runs the trained core, layers 12 to 27, two or three times a token on the pack's own weights
(`--loop-adapter`, `--loop-passes`: [settings](../configuration/index.md#looped-adapter),
[precision](../precision/looped-adapter.md)). Each extra pass adds a GDN state or QSA cache per core layer to every slot,
and the core's compute again; one pass is the plain model. It runs in the server's batch windows at any `--max-running`,
on one card, with `gpu-mode peer`, and with `gpu-mode split` when no cut lands inside the core. Both drafters draft for
it: DFlash 2 reads a core layer's tap from its last visit, MTP reads the output after the last pass, and verify keeps
only the target's tokens.

Off while it loops (two or more passes):

| Feature | Why |
| --- | --- |
| Control vectors (`--control-vector`) | Refused: a vector is added per physical layer, with no per-visit form. |
| `--profile` | Refused: its stamps are kept per physical layer, which the visits share. |
| The CLI's token path (without `--spec N` and `--prefill`, `--no-capture`, `--graph-only`, GPU stages) | Refused: only the verify windows and the batched prompt path run the passes. |
| A `gpu-mode split` cut inside the core | Refused, naming the cut: a token's passes run on one card. |
| The peer's prompt split | Off: its stages' prompt sessions are carved without the extra visits' state. |
| The peer's GDN head split | Off: the peer's head slices hold the base GDN states only. |
| The lazy GDN commit | Off: it defers commits by physical layer, which the visits share. |
| The prompt path's routing snapshot and next-layer routing guess | Off: both assume each layer runs once, in order. |

The expert tiers place the pack's profile at start, which was measured without the adapter. The adaptive tier and
`--expert-profile-save` count every visit's routing, a core layer's lookups weighing its visits^-0.75 each as Inkling's
card copies do: more in all than a layer run once, less per visit.

## Speed

Decode windows run the routed experts with 16-bit activations; prompt reads of 1,024 tokens or more run them as FP4 products.

RTX 5090 at 400 W, `--kv int8`, `--ple-io ram`, `--max-context 262144`, one request at a time (`bench.sh`, the second of two runs).
Decode, tok/s:

| Test | Drafter off (`--spec 0`) | MTP (`--drafter mtp`) | DFlash 2 (the default on one card) |
| --- | ---: | ---: | ---: |
| Conversation | 313 | 392 | 445 |
| Structured output | 313 | 529 | 1,080 |
| Prose | 313 | 346 | 369 |

Prompt read, tok/s (one request through the server, the second of two):

| Prompt | tok/s |
| --- | ---: |
| 16K tokens | 32,715 |
| 32K tokens | 31,173 |

Concurrent structured-output requests of 4096 tokens each (DFlash 2, `--max-context 16384`), aggregate tok/s while all run:

| Requests | 1 | 4 | 8 | 32 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 1,059 | 2,398 | 3,386 | 5,581 |
