# Qwen3.6-35B-A3B

**Qwen3.6-35B-A3B is deprecated.** Default builds include its successor [Qwen4-35B-A3B](qwen4-35b-a3b.md).
To run an existing Qwen3.6-35B-A3B pack, [build from source](../building.md#building-only-some-models) with `-DBASALT_MODELS=qwen35moe`.

A mixture-of-experts model built on the Qwen3.5/3.6 hybrid stack (`qwen35moe`). Runs on one Blackwell GPU with the same command as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and quality: [precision](../precision/qwen36-35b-a3b.md).

## Pack

One `.basalt` file (21.1 GiB) converted from the official BF16 checkpoint ([Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Apache-2.0), with routed experts rounded to 4-bit NVFP4 on the GPU and the MTP drafter included:

- Download: [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) (`hf download jesdga/Qwen3.6-35B-A3B-Basalt Qwen3.6-35B-A3B-NVFP4.basalt --local-dir models`).
- Build from a BF16 checkpoint: [model file](../model-file/qwen36-35b-a3b.md).

For a `qwen35moe` checkpoint without a next-token head, the converter accepts a missing or zero `mtp_num_hidden_layers` when there are no `mtp.*` weights. The resulting pack has no MTP drafter.

## Architecture

The `qwen35moe` architecture: 40 layers (30 gated delta-net, 10 gated attention), hidden size 2,048, 32 value heads, and 256 routed experts per layer (top-8 active) plus one shared expert. It shares the GDN, attention, tokenizer, chat dialect, and vision stack with `qwen35`, adding GPU-resident NVFP4 routed-expert FFN kernels for decode and prefill.

## Memory and cards

- **Single card only:** All weights and routed experts stay resident on the main Blackwell GPU (21.1 GiB); multi-GPU (`peer` and `split`) is refused.
- **Context:** `--max-context`, default 8,192, up to 262,144 (past it with `--rope-scaling yarn --rope-scale F`). Supports `--kv fp16` (default), `--kv int8`, `--kv nvfp4` and the experimental `--kv k8v5` (9.1 KiB per position over the 10 attention layers against int8's 10.3; one card, not with `--kv-resident`).
- **Slots:** one request runs at a time unless `--max-running N` asks for up to 64, each slot's cells and recurrent state from the
  KV pool while it holds a conversation ([running](../running.md#concurrent-requests)).

## Drafting

On by default with the pack's MTP drafter (`--spec` default 8; `--spec 0` turns it off). Draft steps run as CUDA graphs, and the draft head scores a reduced candidate vocabulary. Output is bitwise identical to plain decoding.

## Speed

`basalt-bench --seed 1 -r 2` on an RTX 5090 at 400 W, `--kv int8`, the pack's MTP drafter at its default:

| Test | tok/s | Draft acceptance | Tokens per draft |
| --- | ---: | ---: | ---: |
| Prompt read, 16K tokens | 25,517 | | |
| Decode, conversation | 544 | 68.3% | 2.14 |
| Decode, structured output | 1,005 | 98.3% | 6.41 |
| Decode, prose | 503 | 62.3% | 1.94 |
