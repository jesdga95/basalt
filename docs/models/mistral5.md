# Mistral 5 Nano

Mistral's **Mistral 5 Nano Preview** ([Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
Apache-2.0 preview weights): 95B parameters, about 7B active a token, text and images. Runs with the same command as any
model: `basalt serve PACK`. What it supports next to the others: [models](index.md).

## Pack

Built from Mistral's consolidated release (`consolidated-*.safetensors`, `params.json`, `tekken.json`):

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./Mistral-5-Nano-Preview
python3 tools/convert/convert.py \
  --checkpoint ./Mistral-5-Nano-Preview \
  --out models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --workers 16
```

`--no-vision` leaves the image encoder out. The pack is 55.15 GiB with vision.

- Routed experts: MXFP4 as released (the release's E2M1 values and power-of-two scales, packed bit-exact), each expert
  one blob of its up rows and its down rows (no gate).
- Projections the release stores with power-of-two scales per 32 values (attention, shared experts, dense MLPs, the
  indexer's queries, the MTP input projection): MXFP8 with those scales, one rounding from BF16. The DeltaProduct
  projections and the output head: MXFP8 with the smallest power-of-two scale per 32 values, one rounding from BF16.
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding and
  the vision tower: BF16 as stored. Norms, convolutions, residual logits and router biases: F32.
- The tokenizer (Tekken) and the model's settings come from `tekken.json` and `params.json`.

## Architecture

The `mistral5` architecture (code in `src/models/mistral5`):

- **Residual:** three streams. Each sublayer reads a normed mix of them and writes its update back through learned
  read, write and retain weights (a stream forgets at most a tenth a sublayer).
- **Sublayers:** 72 in a fixed pattern: 32 DeltaProduct mixers, 8 sparse attention layers, 28 expert layers (each run
  right after the mixer before it) and 4 dense MLPs.
- **DeltaProduct:** a linear-attention state per head, three Householder steps a token, a short causal convolution in
  front, a gated group norm behind. Its state is the cache: its size does not grow with the context.
- **Sparse attention:** 16 query heads of 256 over one key and value row a position, no rotary positions. A small
  indexer (4 heads of 128) scores every earlier position and the attention reads the best 2,048 of them.
- **Experts:** 512 a layer, sigmoid router, top 10. The experts work in a latent of 768 values: the input projected down,
  each chosen expert's up rows, a capped squared ReLU, its down rows, the weighted sum normed and projected back up,
  beside a shared expert.
- **Head:** the final norm and an untied output head.
- **Drafter:** the release's MTP block: the anchor's embedding beside the model's last state, one attention and expert
  layer of its own, the same head; it chains up to three drafts.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of patches
  merged to one row and projected to the model's width. A picture's rows stand in for its `[IMG]` tokens, one row of
  `[IMG_BREAK]` closing each line and `[IMG_END]` closing the picture. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

- **Prompt:** a read longer than 32 rows runs in chunks of up to 2,048 rows. The MXFP8 projections are W8A8 products on
  the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32 values); the experts are grouped by expert on the
  int8 tensor cores against their MXFP4 bytes in place; the DeltaProduct state is kept as the rows go. Shorter reads run
  as decode windows.
- **Decode:** windows of up to 16 rows. The projections read their weights once a window, the experts run grouped by
  expert, the attention splits each row's chosen keys in chunks and merges them, so a row's result does not depend on the
  rows beside it: drafting gives plain decoding's tokens.
- **Slots:** one request runs at a time unless `--max-running N` asks for up to 64. With several slots decoding
  together, the engine batches one row per slot without drafting. Each row reads and writes its own slot's caches and
  DeltaProduct state. A lone slot can still draft. Every slot reserves its own caches for `--max-context` positions,
  so more slots leave fewer experts on the card. With several slots, the engine allocates records for partially
  accepted windows on demand (about 58 MiB per slot). It budgets for every slot when drafting and two slots otherwise.
  Moving experts between the card and the CPU can change rounding and the tokens picked, even with greedy sampling.

## Memory

The projections, the head and the caches sit on the main card; the embedding stays in RAM. Every routed expert has its
home in page-locked RAM; the card holds copies of as many as its free memory takes beside the caches (about 270 of 512 a
layer on a 32 GB card), placed by the shared expert tier.

- **Decode:** the card computes the experts it holds from a table of their copies; rows routed to the others go to the
  CPU pool through mapped memory while the card computes its own. Experts a conversation keeps routing to are copied to
  the card in place of the ones it stopped using.
- **Prompt:** a chunk reads every expert on the card: each layer's RAM experts are copied to a staging on the card two
  layers ahead of the products. The chunk's buffers and the staging borrow part of the copies while a prompt is read and
  give them back before the conversation decodes.
- **Context:** the cache is small: the DeltaProduct state does not grow, and each attention layer keeps one FP8 row of 528
  bytes and one indexer row of 132 bytes a position, about 5.3 KB a position in all. 262,144 positions take about 1.4 GB.
  `--kv int8` stores the attention rows as int8 with the same scales and bytes instead of FP8.
- **Reserve:** 512 MiB of the card stay free beside the copies (`--vram-reserve-mib`), for the kernels loaded at their
  first launch, the prompt products' pools and the graphs.

## Chat format

The v15 Mistral format: `[SYSTEM_PROMPT]`, the tools as JSON in `[AVAILABLE_TOOLS]` and the reasoning effort in
`[MODEL_SETTINGS]` before the first user turn, `[INST]` user turns, the reply's reasoning between `[THINK]` and `[/THINK]`,
tool calls as `[TOOL_CALLS]name[ARGS]{json}`, and tool results in `[TOOL_RESULTS]`. Earlier replies keep their reasoning.

- Reasoning effort: `low`, `high` (the default) and `max`. `minimal` is `low`, `medium` is `high`, `xhigh` is `max`. The
  model always reasons first; `none` asks for `low`.
- Images: `--vision dynamic` reads them on the main card, borrowing part of the copies while a picture is encoded.

## Flags

- `--max-context N`: default 32,768, up to 1,048,576.
- `--max-running N`: the most requests that run at once (default 1, up to 64).
- `--spec N`: the verify window with the MTP drafter (default 4: the anchor and three drafts); below 2 the drafter is off
  and not loaded.
- `--kv fp8|int8`: the attention cache's rows (default fp8).
