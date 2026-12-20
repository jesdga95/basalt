# Hy-MT3

Architecture id `hyv3`, file architecture `hy_v3`. Tencent's Hy-MT3-30B-A3B translation model (`tencent/Hy-MT3-30B-A3B`,
Apache-2.0): 102 languages, Italian, Hungarian and English among them. What it supports next to the others: [models](index.md).
Rounding and quality: [precision](../precision/hy-mt3.md).

## Layers

48 layers, hidden width 2,048, vocabulary 120,832, 262,144 positions, each `x + attention(rms_norm(x))` then
`x + mlp(rms_norm(x))`:

- **Attention:** 32 query heads over 4 KV heads of 128 values. Each q and k head is RMS-normed (a weight of 128 values), then
  rotated in the full head, pairs `i` and `i + 64`, with base 11,158,840; scale `1/sqrt(128)`; an FP16 KV cache.
- **Layer 0:** a dense SwiGLU MLP 6,912 wide.
- **Layers 1 to 47:** a sigmoid router with a correction bias (the bias decides which experts are picked, not their weights) takes
  8 of 128 experts; their weights are normalized to sum to 1 and scaled by 2.826. The experts are SwiGLU, 768 wide; one shared
  expert of the same width runs on the same normed row and joins the sum.

## Pack

No published pack yet. From Tencent's BF16 checkpoint:

```sh
python3 tools/convert/convert.py --checkpoint Hy-MT3-30B-A3B --out Hy-MT3-30B-A3B-Q8_0.basalt
```

The projections, the routed and the shared experts are rounded once to Q8_0 (ggml's reference rounding), the head too; the embedding
is BF16 (the engine reads one row a token from the file); norms, the router and its correction bias are F32. A routed expert is one
blob `[gate | up | down]`. The pack is 30.0 GiB. The tokenizer is the `hunyuan-dense` split (the same three expressions as Hy4-flash's),
and the chat template is the release's own. The checkpoint names the tensors `model.layers.N.mlp.router.gate`, `mlp.expert_bias`,
`mlp.shared_mlp` and per-expert `mlp.experts.E.{gate,up,down}_proj`; the pack gives them llama.cpp's `hy_v3` names.

## Running

```sh
basalt serve Hy-MT3-30B-A3B-Q8_0.basalt
```

The routed experts live in the expert tier: all of them in RAM (28.1 GiB, pinned), with copies on the card for as many as it has
room for (114 of 128 a layer on a 32 GB card at 1,024 positions, 113 at 4,096). The dense part, the caches and the window scratch stay
on the main card (1.4 GiB of tensors). `--max-context` sets the positions (default 8,192, up to 262,144); the KV cache is 96 KiB a position.

## Chat

The template's default level is `no_think`: the generation prompt ends `<｜hy_Assistant｜><think></think>` and the reply is the
answer. Tencent's translation prompts (`Translate the following text into {target_lang}. Note that you should **only output the
translated result without any additional explanation**:`) and its sampling (temperature 0.7, top-p 1.0, no top-k, no repetition
penalty, at most 4,096 tokens) are in the model card.

## Limits

- One sequence at a time; no drafting.
- A prompt is read in windows of 8 tokens, 315 tokens/s at 982 tokens ([precision](../precision/hy-mt3.md#speed)).
- The main card alone: `gpu-mode peer` and `split` are refused.
- The tool dialect is not parsed (the template's `<tool_calls>` form); the model is a translator.
- `--kv` takes the default, fp16.
- No image or video input.
