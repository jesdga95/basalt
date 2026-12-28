# Flint 1.1

Recursive's Flint 1.1 (Apache-2.0): a text model with routed experts, trained for 4-bit weights. It runs with the same command
as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md).

## Pack

Built from the release's NVFP4 GGUF and the token embedding of its BF16 checkpoint by
`python3 tools/convert/checkpoint_flint.py --gguf Flint-v1.1-NVFP4.gguf --embedding FILE.safetensors --out flint-v1.1-nvfp4.basalt`.
No weight is rounded.

- Projections, the dense layers' MLP, the shared experts and the head: NVFP4 planes with one FP32 scale per matrix.
- Routed experts: the GGUF's NVFP4 blocks, one blob per expert with its three scales at the end, the up
  scale divided by 1,024 and the down scale times 1,024 (f16 then holds the inner rows).
- Token embedding: the checkpoint's BF16. The GGUF holds a Q8_0 copy, which is not used.
- The pack takes 21.4 GiB.

## Architecture

The `flint` architecture (code in `src/models/flint`):

- **Layers:** 49, width 2,048. The first two have a dense SwiGLU MLP (6,144). The other 47 have 256 experts of 512, top 6, beside
  a shared expert of 1,024. The router scores with a sigmoid, and the chosen scores are normalised to 1.
- **Attention:** 32 query heads and 4 key heads of 128. Queries and keys are RMS-normed with weights, values are not. Each query
  head has a learned sink: one more logit in the softmax whose value is zero.
- **Windows:** 35 layers see the last 513 positions, with rotary positions. The other 14 see the whole context, without rotary
  positions.
- **Caches:** fp16. A window layer keeps a ring of its window and a prompt chunk, a full layer one cell per position: 28 KiB per
  position for all 14.

## Prompt and decode

- **Activations:** the checkpoint is made for 16-bit activations. Every projection and MLP product reads BF16 rows, in the decode
  windows and in the prompt chunks.
- **Decode experts:** the tensor cores with f16 activations and fp32 sums. An entry's bits do not depend on the rows beside it.
- **Prompt:** a read longer than a decode window runs in chunks of up to 2,048 rows. The routed experts run on the FP4 tensor
  cores with each activation as two FP4 terms (about 8 bits).
- **Experts:** the card keeps as many as fit, the rest run on the CPU from RAM. With a 32 GB card all of them fit beside a context
  of 262,144.
- **Batching:** the requests of `max-running` share decode windows; each gets the text it gets alone.
- **Precision:** [where it rounds](../precision/flint.md).
- **Not supported:** drafting (the release has no drafter), more than one card.

## Chat

The model decides itself whether to think, so there are no effort levels. Tool calls use
`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`.
