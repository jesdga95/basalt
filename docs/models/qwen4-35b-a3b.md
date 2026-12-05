# Qwen4-35B-A3B

Qwen's first Qwen4 release, on the Qwen4-Exp architecture (`qwen4exp`, the one [Flash-Next](qwen38-flash-next.md) runs) at its own
widths. Runs on one Blackwell GPU with the same command as any model: `basalt serve PACK`. What it supports next to the others:
[models](index.md). Rounding and quality: [precision](../precision/qwen4-35b-a3b.md).

## Pack

One `.basalt` file (42.3 GiB, most of it the n-gram table, which is read from the SSD) converted from the official BF16
checkpoint ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)):

```sh
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --out Qwen4-35B-A3B.basalt
```

Routed experts are rounded to NVFP4 with Model Optimizer's rule, dense projections to Q6_K or Q8_0, the n-gram table to
Q8_0; the vision tower and the MTP drafter (Q2_0 experts) are included. RadixArk's NVFP4 checkpoint
([RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), calibrated expert scales) converts with
the same command and keeps its expert codes and scales; it scores closer to BF16 ([precision](../precision/qwen4-35b-a3b.md)).
Qwen's own FP8 checkpoint ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8): block FP8 experts with
one scale per 128 x 128 block, everything else BF16) converts with the same command too: each expert matrix is dequantized
and rounded to NVFP4 once, and `meta.checkpoint` names the source as block FP8.

## Architecture

40 layers (30 gated delta-net, 10 QSA sparse attention with an indexer), hidden size 2,048, 16 attention heads (2 KV heads of
256), 4 hyper-connection streams of rank 256, a per-layer n-gram embedding (PLE) on the second layer, and 256 routed experts per
layer (top-8) plus one shared expert. Partial rotary (a quarter of each head) with interleaved M-RoPE, native context
1,048,576. The pack's shape is the engine's `kA3b`: its kernels are built per shape, as Flash-Next's are.

## Chat

The pack names its chat protocol (`tokenizer.chat_protocol = qwen4`), and the server renders conversations with Qwen's own
encoder (`encoding_qwen4.py`, in `serve/models/qwen4_encoding.py`) rather than the compatibility Jinja template: tool
schemas, tool results in their own role, and the reasoning effort (`xhigh`, `high`, `low`, `off`) in the system turn.
Generation stops on both `<|im_end|>` and `<|endoftext|>`. Sampling defaults are the checkpoint's
`generation_config.json` (temperature 1.0, top-p 0.95, top-k 20); request fields win.

## Images and video

`--vision dynamic` (the default): the encoder borrows expert-cache slots for the size of the image it reads, so it holds no
VRAM between images. Images take up to 16,384 merged tokens (the processor's `longest_edge`, 16,777,216 pixels), at least 64.
A video takes up to 12,288 merged tokens over all its frames by default (the video processor's own budget), sampled at 2
frames a second; `--video-max-tokens` sets another budget, up to 262,144. Qwen's long-video setting (`longest_edge`
469,762,048, about 224k video tokens) is `--video-max-tokens 229376` with a context to hold it.

## Memory and cards

- **One card:** on a 32 GB card every expert is resident, and the n-gram table's rows are read from the SSD as they
  are needed.
- **16 GB cards:** the experts that do not fit stay in RAM in the shared expert tier, with the adaptive swaps placing the
  ones a conversation uses. On an RTX 5060 Ti alone (`"gpu": "1"`), 13.7 GiB on the card and 6.0 GiB of experts in RAM
  (17.5 GB page-locked), the expert cache hits 99.5% of routed experts; drafting, images, video, tools and parallel slots
  all run. The shipped profile (`data/profiles/qwen4exp-40x256.prof`) was learned on that card.
- **Context:** `--max-context`, default 8,192, up to 1,048,576. `--kv int8` (recommended) or fp16.
- **Several cards:** a `peer` serve with an expert profile and `kv-resident` below the context loads as a layer split
  when that split holds the cache in VRAM and every card's host link measures at least 20 GB/s
  ([GPUs](../configuration/gpus.md#modes)). A slower card keeps the peer run, and the experts the main card does not hold
  follow each peer's measured link unless `gpu-share` is set. `--drafter dflash2` runs on a split that does happen.
- **Slots:** up to 64 requests run at once with no setting, each slot's cells and recurrent state from the KV pool
  ([running](../running.md#concurrent-requests); `--max-running` caps them).

## Drafting

On by default (`--spec` default 8; `--spec 0` turns it off): on one card with the pack's DFlash 2 block drafter when it has one
(below), else and with several cards with its MTP drafter. Greedy output is bitwise the same with drafting on or off while the
same experts run on the GPU. On a card that does not hold every expert, the drafter's VRAM shrinks the expert cache, and an
expert computed on the CPU rounds differently from the GPU, so a greedy answer can fork after some tokens (as between [vision
modes](../running.md#vision---vision)). The converter gives the drafter a draft vocabulary (`data/draft-vocab/qwen4-mtp.txt`,
the `mtp/draft_vocab` section): its draft steps score those tokens' head rows, plus the conversation's own tokens that the list
lacks, instead of the whole 248,320-row head. A pack converted without it drafts over the whole head and is slower.

RadixArk's DFlash 2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
0.8 GB of BF16) joins a pack as its `dflash2` section and is then the default drafter on one card (`--drafter mtp` takes
the MTP instead; with several cards the MTP is the default and `--drafter dflash2` asks for the block drafter, including
on a layer split):

```sh
python3 tools/convert/convert.py --drafter Qwen4-35B-A3B-Dflash2 --into Qwen4-35B-A3B.basalt --undo-dir UNDO
```

It reads five target layers, each as the next layer's block input (the hyper-connection read's mixed rows), and drafts a
causal block of 7 tokens in one pass, its selector picking the path through the target head's top 16 candidates. With
the pack's draft vocabulary its head scores the list's base tokens and 1,024 context rows (the tokens the list lacks
that the conversations used: each draft's anchor, a prompt's latest 768) exactly, in place of screening every row
through a 2-bit copy of the head (which it then does not hold); a list it cannot read (a size that is not whole token
ids, repeated ids, ids outside the vocabulary) fails the load; it is not treated as absent. It is much faster than the
MTP on structured output (97% of its drafts kept, 7.4 tokens a window), level on conversation and a little slower on
prose. On a layer split the drafter stays on the main card, which also keeps a copy of the output head, and the cards
that own the five target layers relay those taps to it.

## Speed

RTX 5090 at 400 W, `--kv int8`, `--max-context 262144`, one request at a time (`bench.sh`, the second of two runs):

| Test | MTP (`--drafter mtp`) | Drafter off (`--spec 0`) | DFlash 2 (the default on one card) | Qwen3.6-35B-A3B, MTP on |
| --- | ---: | ---: | ---: | ---: |
| Decode, conversation | 474 | 310 | 500 | 588 |
| Decode, structured output | 666 | 319 | 1,028 | 1,058 |
| Decode, prose | 394 | 309 | 363 | 553 |
| Prompt read, 16K tokens | 16,390 | | | 25,645 |

Drafts kept: MTP 65% conversation (2.1 tokens a window), 74% structured output (3.5), 57% prose (1.6); DFlash 2 76% (2.7),
97% (7.4), 62% (1.8).

Concurrent greedy requests of 256 tokens, aggregate tok/s:

| Requests | 1 | 8 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 417 | 924 | 1,278 | 1,281 |
| Qwen3.6-35B-A3B | | 1,362 | 2,266 | 2,084 |

On the RTX 5060 Ti alone: 124 tok/s conversation, 200 structured output, 130 prose.
