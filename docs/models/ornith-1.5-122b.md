# Ornith-1.5-122B

A mixture-of-experts model by Ornith on the Qwen3.5/3.6 hybrid stack (`qwen35moe`), at wider widths than Qwen3.6-35B-A3B.
Runs on one Blackwell GPU with the same command as any model: `basalt serve PACK`; the routed experts the card cannot hold
stay in RAM. What it supports next to the others: [models](index.md). Rounding and quality: [precision](../precision/qwen35moe.md).
Default builds leave `qwen35moe` out: [build from source](../building.md#building-only-some-models) with `-DBASALT_MODELS=qwen35moe`.

## Pack

One `.basalt` file (69.0 GiB) converted from Ornith's NVFP4 checkpoint
([ornith-ai/Ornith-1.5-122B-NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-122B-NVFP4), MIT), with the routed experts
as the checkpoint stores them and the MTP drafter included:

- Download: [Hugging Face](https://huggingface.co/timmyGPT/Ornith-1.5-122B-Basalt) (`hf download timmyGPT/Ornith-1.5-122B-Basalt Ornith-1.5-122B-NVFP4.basalt --local-dir models`).
- Build from the checkpoint: [Ornith-1.5 pack](../model-file/ornith-1.5.md), the same converter as the 35B-A3B's.

## Architecture

The `qwen35moe` architecture: 48 layers (36 gated delta-net, 12 gated attention), hidden size 3,072, 64 GDN value heads over
16 key heads, 32 query heads over 2 KV heads 256 wide, and 256 routed experts per layer (top-8 active, 3,072 x 1,024) plus one
shared expert. The checkpoint keeps the layers' projections in FP8 and the shared expert and the output head in NVFP4, and the
pack keeps them so.

## Memory and cards

The projections, the shared experts and the head sit on the main card; the embedding stays in RAM. The routed experts
(60.8 GiB) are placed by the shared expert tier, as the Gemma 4 26B A4B's are ([Gemma 4](gemma4.md#memory-and-cards)):

- **Placement:** every expert the card holds beside the caches is a home there, the same number in every layer; the rest
  are homes in page-locked RAM. A 24 GB card holds 44 of each layer's 256 at a 32K context.
- **Decode:** the card computes its experts; a window's pairs that route to a RAM expert are handed to the CPU pool through
  mapped memory and merged back before the layer ends. RAM experts a session keeps routing to come back to the card as
  copies in the room beside the homes.
- **Prompt:** a chunk reads every expert on the card, each layer's RAM experts copied to a staging on the card first. The
  chunks read between the decode windows, not inside them.
- **RAM:** about 53 GiB of page-locked RAM for the experts the card does not hold and the embedding, beside what the system
  needs: 64 GB is the floor and 96 GB is comfortable. `--ram-reserve-mib` sets what the tier leaves free.
- **Single card only:** multi-GPU (`peer` and `split`) is refused.
- **Context:** `--max-context`, default 8,192, up to 262,144. `--kv fp16` (default) and `--kv int8` are measured with this
  model.

## Drafting

The pack's MTP drafter, `--spec` default 8 ([settings](../configuration/index.md#drafting)). Its experts are the tier's last layer.

## Speed

`basalt-bench --seed 7` (fp16 caches, a context sized to its fixtures) on an RTX PRO 4000 Blackwell at its 145 W power limit
with a Ryzen Threadripper 7970X (32 cores) and 128 GB of DDR5, the mean of two runs:

| Test | tok/s | ms per decode window | Draft acceptance |
| --- | ---: | ---: | ---: |
| Prompt read, 16K tokens | 2,363 | | |
| Decode, conversation | 61.3 | 35.9 | 74.7% |
| Decode, structured output | 63.2 | 48.9 | 74.0% |
| Decode, prose | 59.3 | 31.1 | 62.8% |

Decode is bound by the CPU pool's share of each window's pairs: with 44 of 256 experts a layer on the card, most of a token's
eight experts are computed from RAM.
