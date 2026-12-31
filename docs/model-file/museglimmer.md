# Muse Glimmer 1.5 pack

The pack (`Muse-Glimmer-1.5-30B-NVFP4.basalt`) is built from Meta's NVFP4 release alone
([meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), Apache-2.0):
NVIDIA Model Optimizer's `MIXED_PRECISION` export of the quantization-aware trained weights.
[checkpoint_museglimmer.py](../../tools/convert/checkpoint_museglimmer.py) is what `convert.py --checkpoint` runs on a
directory whose `config.json` has `model_type` `muse_glimmer`; `--head` and `--dflash2` do not apply. The vision tower is
converted with it, by [checkpoint_museglimmer_vision.py](../../tools/convert/checkpoint_museglimmer_vision.py). `--drafter` adds
Meta's DFlash 2 drafter
([meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant),
Apache-2.0) as `dflash.*` tensors ([checkpoint_museglimmer_drafter.py](../../tools/convert/checkpoint_museglimmer_drafter.py)).

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir Muse-Glimmer-1.5-30B-NVFP4-assistant
python3 tools/convert/convert.py --checkpoint Muse-Glimmer-1.5-30B-NVFP4 --drafter Muse-Glimmer-1.5-30B-NVFP4-assistant \
    --out Muse-Glimmer-1.5-30B-NVFP4.basalt
```

`--name` sets the name the API reports. The conversion reads the release once and takes about a minute.

## Meta's bits, unchanged

Every value in the pack is the release's bytes. Nothing is rounded, requantized or converted to another format. The pack
moves bytes in three lossless ways, and the verify step undoes each one:

- The NVFP4 block scales (one UE4M3 byte per 16 values) are laid out in the 128-row x 4-group tiles of `NVFP4_PLANES`.
  The bytes are the same; only their order changes.
- A layer's `q_proj`, `gate_proj`, `k_proj` and `v_proj` are stacked by rows into one matrix, `attn_qgkv`. Their E2M1
  codes and block scales are copied unchanged. The stack is possible only because the four share one tensor scale
  (`weight_scale_2`), which the converter checks and the release's quantization spec states.
- The token embedding and the output head have 202,048 rows, which is not a multiple of 128. They are padded with zero rows
  to 202,112.
- The vision tower's MXFP8 matrices (E4M3 codes, one UE8M0 scale per 32 values) are laid out as MXFP8 blocks (type 46): per
  128 values the four scale bytes of its 32-value groups, then the 128 codes. A layer's `q_proj`, `k_proj` and `v_proj`
  are stacked by rows into one matrix, `v.blk.N.attn_qkv`, and their biases one after the other.

## What the file holds

The model has 52 layers: 39 sliding-window layers (window 2,048, rotary positions) and 13 global layers (every fourth,
no rotary positions), hidden 6,656, 32 query heads and 2 key/value heads of 128, gated attention, and a SwiGLU MLP of width
19,968.

| Part | Format |
| --- | --- |
| Attention projections (`attn_qgkv`: q, gate, k, v; `attn_output`), MLP (`ffn_gate`, `ffn_up`, `ffn_down`), token embedding, output head | NVFP4 (type 45, `NVFP4_PLANES`): E2M1 codes as stored, then the UE4M3 block scales in tiles; the FP32 `weight_scale_2` as `<name>.scale` |
| The MLP's static activation scales (`input_scale`) | F32 `<name>.input_scale`, as stored (the engine scales the MLP's prompt activations per token, as the model was trained) |
| Norms (a layer's four centered norms, the final norm) | BF16, as stored (the engine applies `1 + w` for the centered norms) |
| Vision attention (`v.blk.N.attn_qkv`, `v.blk.N.attn_out`) and the MLP's second product (`v.blk.N.ffn_down`) | MXFP8 (type 46), codes and scales as stored |
| Vision MLP's first product (`v.blk.N.ffn_up`) | NVFP4 (type 45), as the text model's |
| Vision patch embedding, position table, layer norms, biases, adapter (`v.adapter_fc1`, `v.adapter_fc2`), projection (`v.projection`) | BF16, as stored |

The drafter (`dflash.*`): five non-causal sliding-window layers whose attention and MLP sit inside two-tap dynamic
convolutions, a projection of the outputs of five of the model's layers, and a low-rank candidate selector. It has no
embedding or head of its own; it reads the model's.

When the pack holds the drafter the engine runs it (`--spec`, default 16 with a drafter, 0 without; 0 or 1 turns it
off): each tapped layer's output goes through its block of the projection as the layer ends, in prompt chunks and decode
windows alike, and a draft is one block of 16 rows (the last token, then 15 mask tokens) scored by the model's head before
its multiplier and softcap, as the release scores candidates. The model checks every draft, so greedy output is the same
with or without it.

| Part | Format |
| --- | --- |
| Feature projection (`dflash.fc.0` .. `dflash.fc.4`: the release's matrix over the five layers' outputs side by side, cut into its five column blocks, one per layer, codes and scales unchanged), attention (`attn_q`, `attn_k`, `attn_v`, `attn_output`) and MLP (`ffn_gate`, `ffn_up`, `ffn_down`) projections | NVFP4 (type 45, `NVFP4_PLANES`) as the model's, each with its FP32 `weight_scale_2` as `<name>.scale`; or opt-in `STQ_PAIR1` (types 192..212) |
| Convolutions (`attn_conv` / `ffn_conv`: `.weight` the kernel projection, `.base` the base kernel), norms, selector (`selector.hidden.weight`, `selector.pred`, `selector.succ`) | BF16, as stored; `attn_conv.weight`, `ffn_conv.weight` and `selector.hidden.weight` also accept opt-in `STQ_PAIR1` (types 192..212) |

## Sections

- `gguf`: every text tensor under Basalt's `museglimmer` names; `meta.tensors` gives each one's type, shape, size and move
  (`nvfp4_as_stored`, `weight_scale_2`, `as_stored`).
- `tokenizer/*`: the vocabulary, merges, token types and a tokenizer file, from `tokenizer.json` (byte-level BPE, 200,000
  tokens and 2,048 specials) and the chat template.
- `meta`: the model's settings from `config.json` (`gguf_kv`), the tensor table, the sources (file names, sizes and a
  fingerprint of each shard), the hash of `config.json`, and the license; with the drafter, its settings under
  `museglimmer.dflash.*` and its file and `config.json` in `meta.drafter`.

## Verify

```sh
python3 tools/convert/convert.py --verify Muse-Glimmer-1.5-30B-NVFP4.basalt --checkpoint Muse-Glimmer-1.5-30B-NVFP4
```

reads the pack back against the release it was built from and writes nothing. It checks every section's SHA-256, the sources
and `config.json` against `meta`, the tensor table against the converter's plan, and the tokenizer sections. It then checks
the release's bits independently of the converter: for every pack tensor it undoes the moves above (splits the stack, checks
that the padding rows are zero and drops them, takes the block scales back out of their tiles, splits the MXFP8 blocks back
into codes and scales) and compares the result byte for byte with the release's tensor. It also checks that every text and
vision tensor of the release is in the pack. A pack with the drafter takes `--drafter DIR` as well: the drafter's file and
`config.json` are checked against `meta.drafter`, and every drafter tensor byte for byte the same way. It exits 0 when
everything agrees. `tools/convert/test_checkpoint_museglimmer.py` converts and verifies a small synthetic release and shows
that a flipped byte is refused.

## Text-only IQ3 GGUF

Run one text slot on a single GPU. Native GGUF packs do not support `--adapter`. The converter checks
shapes and types per tensor. The supported Muse Glimmer 1.5 30B targets are

- AtomicChat IQ3_S with IQ3_S embeddings, Q4_K values and a Q6_K output head.
- [Unsloth UD-IQ3_M and UD-IQ3_XXS](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
  with Q4_K embeddings and output head. The projections mix Q4_K, Q5_K, IQ3_S and IQ3_XXS.
  UD-IQ3_XXS also uses IQ2_S in some feed-forward layers.

A matching DFlash 2 Q4_K drafter is optional. Set `target` to the local GGUF path.

```sh
target=Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf
python tools/convert/convert.py --gguf "$target" --drafter dflash-Q4_K.gguf --out muse.basalt
python tools/convert/convert.py --gguf "$target" --drafter dflash-Q4_K.gguf --verify muse.basalt
```

Omit both occurrences of `--drafter` for a target-only pack. Verification repeats the layout changes, compares
the tensor bytes, metadata and tokenizer with the source and checks all section hashes.

The converter marks the pack with `museglimmer.gguf_native`. It preserves the quantized blocks.
For the target Q and K projections it moves whole rows from adjacent rotary pairs to split halves.
DFlash already uses split halves. Its feature projection becomes five matrices split at block boundaries.
The target's constant Q and K factors are checked during conversion. The remaining F32 norms are
already centered in GGUF and are loaded directly. The native prompt path processes up to 512 rows
at a time with MMQ. Verification uses MMVQ with Q8_1 activations. For up to seven draft tokens
plus the anchor use `--spec 8`. Omit the drafter and use `--spec 0` for plain decoding.

## STQ packs

A dense STQ-Trellis (`PAIR1`) pack replaces any or all of the 52 layers' five dense projections (`attn_qgkv`,
`attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`) and/or the DFlash 2 drafter's 51 dense GEMM projections
(`dflash.fc.0..4`, per-layer `attn_q`/`attn_k`/`attn_v`/`attn_output`/`ffn_gate`/`ffn_up`/`ffn_down`,
`attn_conv.weight`/`ffn_conv.weight`, and `dflash.selector.hidden.weight`) with `STQ_PAIR1` blobs while keeping the
token embedding, output head, norms, vision tower, drafter norms, convolution bases, and candidate lookup tables
(`dflash.selector.pred`, `dflash.selector.succ`) in their original formats:

- **Trunk-format independence:** STQ drafter tensors are detected per tensor independently of the trunk format and work
  with NVFP4, MXFP8, and STQ trunks alike (no new CLI flags). Within a drafter layer, `ffn_gate` and `ffn_up` must use
  the same format (`STQ_PAIR1` or NVFP4). Existing packs with stock NVFP4/BF16 drafters incur zero extra VRAM or runtime
  overhead.
- **Section & types:** STQ projection tensors live in the `stq` section under the same tensor names (`<name>.weight`)
  with type IDs `192..212` corresponding to `rate_n = 24..64` (step 2, 1.50 to 4.00 bpw) and shape `[K, rows]`.
  All `STQ_PAIR1` drafter matrices are packed into a single 4 KiB-aligned device slab, and pure-STQ drafters skip the
  cuBLAS prompt scratch (`wb_` and `blas_ws_`).
- **Metadata:** `meta.stq` records the STQ format metadata and per-projection layout (`stq.layout`); `attn_qgkv` keeps the
  same stacked `[q, gate, k, v]` row layout as the NVFP4 pack.
- **Verification:** `tools/convert/verify_museglimmer_stq.py` checks section hashes, tensor shapes, `STQ_PAIR1` byte
  lengths, and optional dequantization against a BF16 checkpoint (`tools/convert/test_verify_museglimmer_stq.py`).
- **Rate maps:** The published 4-tier lineup on
  [Hugging Face](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) replaces all 260 projections
  (`52` layers × `attn_qgkv`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`) with adaptive mixed-bitrate allocation
  (attention allocated `0.50 bpw` higher than MLP on average): `3.50bpw-Attn4.00` (`4.00` attn / `3.00–4.00` MLP,
  weighted avg `3.59 bpw`), `3.00bpw-Attn3.50` (`3.25–3.75` / `2.50–3.625`, avg `3.09 bpw`), `2.50bpw-Attn3.00`
  (`2.75–3.25` / `2.00–3.125`, avg `2.59 bpw`), and `2.00bpw-Attn2.50` (`2.25–2.75` / `1.625–2.625`, avg `2.09 bpw`).

## 8-bit packs

A pack built from a BF16 checkpoint holds the text model as MXFP8 (type 46: per 128 values four UE8M0 scale bytes, then
128 E4M3 codes; shape `[K, rows]`) and `general.file_type` 46:

- **Tensors:** `token_embd.weight` and `output.weight` (the vocabulary padded with zero rows to whole tiles of 128), and
  per layer `attn_qgkv`, `attn_output`, `ffn_gate_up` (gate's rows, then up's) and `ffn_down`. The norms are the
  checkpoint's BF16 bytes. There are no tensor scales, input scales or separate `ffn_gate` and `ffn_up`: a pack that
  mixes the two formats is refused at open, by the tensor's name.
- **Tower and drafter:** the `v.` tensors are those of the NVFP4 release given with `--vision-from` and the `dflash.`
  tensors those of `--drafter`, byte for byte as in the NVFP4 pack. `meta.vision` records the release they came from
  (its `config.json` hash and shard fingerprints).
- **Metadata:** `meta.checkpoint` names the BF16 checkpoint and the rounding; the text tensors' provenance is
  `mxfp8_own`.
- **Verification:** `convert.py --verify PACK --checkpoint BF16_DIR --drafter DIR --vision-from NVFP4_DIR` repeats the
  conversion and compares every text tensor with it, and compares the tower and the drafter with their releases byte for
  byte. `tools/convert/test_checkpoint_museglimmer_mx8.py` converts and verifies a small synthetic checkpoint, checks
  every code against the nearest E4M3 value and shows that a changed byte is refused.
