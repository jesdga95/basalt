# Muse Glimmer 1.5 pack

The pack (`Muse-Glimmer-1.5-30B-NVFP4.basalt`) is built from Meta's NVFP4 release alone
([meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), Apache-2.0):
NVIDIA Model Optimizer's `MIXED_PRECISION` export of the quantization-aware trained weights.
[checkpoint_museglimmer.py](../../tools/convert/checkpoint_museglimmer.py) is what `convert.py --checkpoint` runs on a
directory whose `config.json` has `model_type` `muse_glimmer`; `--drafter`, `--head` and `--dflash2` do not apply. The text
model only: the vision tower is not converted yet.

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir Muse-Glimmer-1.5-30B-NVFP4
python3 tools/convert/convert.py --checkpoint Muse-Glimmer-1.5-30B-NVFP4 --out Muse-Glimmer-1.5-30B-NVFP4.basalt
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

## What the file holds

The model has 52 layers: 39 sliding-window layers (window 2,048, rotary positions) and 13 global layers (every fourth,
no rotary positions), hidden 6,656, 32 query heads and 2 key/value heads of 128, gated attention, and a SwiGLU MLP of width
19,968.

| Part | Format |
| --- | --- |
| Attention projections (`attn_qgkv`: q, gate, k, v; `attn_output`), MLP (`ffn_gate`, `ffn_up`, `ffn_down`), token embedding, output head | NVFP4 (type 45, `NVFP4_PLANES`): E2M1 codes as stored, then the UE4M3 block scales in tiles; the FP32 `weight_scale_2` as `<name>.scale` |
| The MLP's static activation scales (`input_scale`) | F32 `<name>.input_scale`, as stored (the engine scales the MLP's prompt activations per token, as the model was trained) |
| Norms (a layer's four centered norms, the final norm) | BF16, as stored (the engine applies `1 + w` for the centered norms) |

## Sections

- `gguf`: every text tensor under Basalt's `museglimmer` names; `meta.tensors` gives each one's type, shape, size and move
  (`nvfp4_as_stored`, `weight_scale_2`, `as_stored`).
- `tokenizer/*`: the vocabulary, merges, token types and a tokenizer file, from `tokenizer.json` (byte-level BPE, 200,000
  tokens and 2,048 specials) and the chat template.
- `meta`: the model's settings from `config.json` (`gguf_kv`), the tensor table, the sources (file names, sizes and a
  fingerprint of each shard), the hash of `config.json`, and the license.

## Verify

```sh
python3 tools/convert/convert.py --verify Muse-Glimmer-1.5-30B-NVFP4.basalt --checkpoint Muse-Glimmer-1.5-30B-NVFP4
```

reads the pack back against the release it was built from and writes nothing. It checks every section's SHA-256, the sources
and `config.json` against `meta`, the tensor table against the converter's plan, and the tokenizer sections. It then checks
the release's bits independently of the converter: for every pack tensor it undoes the moves above (splits the stack, checks
that the padding rows are zero and drops them, takes the block scales back out of their tiles) and compares the result byte
for byte with the release's tensor. It also checks that every text tensor of the release is in the pack. It exits 0 when
everything agrees. `tools/convert/test_checkpoint_museglimmer.py` converts and verifies a small synthetic release and shows
that a flipped byte is refused.
