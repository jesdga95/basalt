# Ornith-1.5-35B-A3B

A mixture-of-experts model by Ornith on the Qwen3.5/3.6 hybrid stack (`qwen35moe`). Runs on one Blackwell GPU with the same command as any model: `basalt serve PACK`. The engine runs it as [Qwen3.6-35B-A3B](qwen36-35b-a3b.md), whose geometry it has; next to the other models: [models](index.md). Rounding and quality:
[precision](../precision/qwen35moe.md).

## Pack

One `.basalt` file (20.7 GiB) converted from Ornith's NVFP4 checkpoint
([ornith-ai/Ornith-1.5-35B-A3B-NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4), MIT), with the routed
experts as the checkpoint stores them and the MTP drafter included:

- Download: [Hugging Face](https://huggingface.co/timmyGPT/Ornith-1.5-35B-A3B-Basalt) (`hf download timmyGPT/Ornith-1.5-35B-A3B-Basalt Ornith-1.5-35B-A3B-NVFP4.basalt --local-dir models`).
- Build from the checkpoint: [Ornith-1.5 pack](../model-file/ornith-1.5.md).

## Architecture

The `qwen35moe` architecture at Qwen3.6-35B-A3B's geometry: 40 layers (30 gated delta-net, 10 gated attention), hidden size
2,048, 16 query heads over 2 KV heads 256 wide, 32 value heads, and 256 routed experts per layer (top-8 active) plus one
shared expert. The checkpoint keeps the layers' projections in FP8 and the shared expert and the output head in NVFP4, and
the pack keeps them so.

## Memory and cards

- **Single card only:** the weights take 18.9 GiB of the card and the embedding table 1.0 GiB of RAM; multi-GPU (`peer`
  and `split`) is refused.
- **Context:** `--max-context`, up to 262,144. `--kv fp16` (default) and `--kv int8` are measured with this model.

## Drafting

On by default with the pack's MTP drafter (`--spec` default 8; `--spec 0` turns it off).

## Speed

`basalt-bench --seed 1 -- --kv int8` on an RTX PRO 4000 Blackwell at its 145 W power limit, the mean of two runs:

| Test | tok/s | Draft acceptance | Tokens per draft |
| --- | ---: | ---: | ---: |
| Prompt read, 16K tokens | 12,770 | | |
| Decode, conversation | 283 | 65.5% | 2.04 |
| Decode, structured output | 345 | 73.3% | 4.28 |
| Decode, prose | 261 | 63.1% | 1.57 |
