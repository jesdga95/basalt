# Clover-35B-A3B-Preview

A block-diffusion mixture-of-experts model on the Qwen3.5/3.6 hybrid stack, fine-tuned from Qwen3.6-35B-A3B. It runs as `qwen35moe` on one Blackwell GPU, text only, and drafts with its own weights. Rounding: [precision](../precision/clover-35b-a3b.md).

Default builds leave `qwen35moe` out: [build from source](../building.md#building-only-some-models) with `-DBASALT_MODELS=qwen35moe`.

## Pack

One `.basalt` file (19.8 GiB) built from the BF16 checkpoint ([Diffuspace/Clover-35B-A3B-Preview](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview), Apache-2.0): [model file](../model-file/clover-35b-a3b.md). It has no vision tower and no MTP layer.

## Architecture

[Qwen3.6-35B-A3B](qwen36-35b-a3b.md#architecture)'s layers, plus four small tensors in each gated delta-net layer that only the draft pass reads.

## Drafting

On by default (`--spec` default 8, the most it takes; `--spec 0` turns it off).

- **The draft pass.** One pass of 32 of the 40 layers (all but 16 to 23) over a block of eight rows, the last token and seven masks. Every row sees the whole block and the conversation before it, and each mask's likeliest token is a draft. The verify window that follows is the ordinary one, so output is the token-for-token output of plain decoding, greedy or sampled.
- **What differs from a verify window.** Attention sees the whole block. A gated delta-net layer adds a convolution over the rows to the right and replaces the recurrence by a softmax over the block's keys and one entry for the committed state. The block's rows share one reduced set of experts: those that hold 0.7 of the block's routing weight, where the checkpoint's own pass keeps 0.9. That and the layers left out make rougher drafts in less time; the verify window still decides every token.
- **State.** The pass never writes the recurrent state. Its attention cells are the ones the verify window writes next, so nothing is rolled back.
- **Slots.** Up to 8 running requests draft together in one pass. With more, a round takes one row a request and nothing drafts.

## Limits

- One card, with every cell on it: a second GPU or `--kv-resident` is refused while it drafts.
- Context: `--max-context`, up to 131,072. `--kv` as [Qwen3.6-35B-A3B](qwen36-35b-a3b.md#memory-and-cards).
- While a prompt is being read beside running requests, those requests do not draft: the passes would delay the prompt. Prompt lookup still fills their windows.

## Speed

`basalt-bench --seed 1` on a GB10 (integrated Blackwell, no power limit reported), `--kv int8`, mean of two runs:

| Test | `--spec 0`, tok/s | Drafting, tok/s | Draft acceptance | Tokens per draft |
| --- | ---: | ---: | ---: | ---: |
| Prompt read, 16K tokens | 5,949 | 5,981 | | |
| Decode, conversation | 64.0 | 76.1 | 57.0% | 3.07 |
| Decode, structured output | 62.7 | 175.3 | 99.7% | 6.98 |
| Decode, prose | 63.8 | 75.2 | 53.8% | 3.05 |

The `--spec 0` column is one run.

The gain depends on how the request samples. 28 mixed prompts through `--serve`, `--kv int8` (drafting greedy and with the penalties: the mean of two runs):

| Request | `--spec 0`, tok/s | Drafting, tok/s |
| --- | ---: | ---: |
| greedy | 64 | 111 |
| presence penalty 0.9, repetition penalty 1.05 | 62 | 93 |
| temperature 1, top-k 20 | 64 | 96 |
| both | 62 | 77 |

The checkpoint's `generation_config.json` asks for greedy decoding with those two penalties. Its own code counts them over
the reply alone; Basalt's window also holds the prompt's last tokens, so its replies under the penalties differ from the
checkpoint's.
