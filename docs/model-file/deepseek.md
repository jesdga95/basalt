# DeepSeek packs

## DeepSeek pack

- `dense`: F32 and BF16 tensors. `gguf`: quantized non-expert tensors. `experts`: routed experts per layer.
- `engram`: the Engram table alone (IQ4_NL rows of 144 bytes, Q2_0 rows of 72, Q4_K rows of 144, Q5_K rows of 176,
  Q6_K rows of 210, MXFP4 rows of 136 in the NVFP4 pack, or MXFP8 rows of 264: type 43, one E8M0 scale then 32 E4M3
  codes per 32 values), 2 MiB aligned.
- `vision/mmproj`: present only when built with `--mmproj`; the engine and `basalt-vision --model FILE.basalt` read it in place.
- `dspark/gguf`: DeepSeek's DSpark drafter. Attach it to an existing pack without copying weights:

```sh
python3 tools/convert/convert.py --dspark DRAFTER.gguf --into PACK.basalt --undo-dir DIR
```

Add `--replace-dspark` to replace an existing drafter in a single-file pack. Before writing, the converter checks
that the GGUF data starts inside the file and that tensors with known byte counts fit. It appends the new drafter
and keeps the old bytes for rollback.

`--roll-back --into PACK.basalt --undo-dir DIR` restores the previous drafter and file size. It checks the saved
section ranges and the old drafter's digest before restoring a committed replacement. If writing the replacement
record was interrupted, rollback can discard the partial append only while the original pack header is intact.
Use a separate undo directory for each attachment or replacement and roll them back in reverse order.
When making a new pack, `tools/resplit.py --out DIR` compacts the gaps left by a replacement.

## Separate Engram GGUF input

For a backbone split into N GGUF shards and an architecture-owned Engram companion declaring itself shard N+1 of N+1,
pass every backbone shard in order with repeated `--gguf` arguments, followed by the companion. For example:

```sh
python3 tools/convert/convert.py \
    --gguf backbone-00001-of-00002.gguf --gguf backbone-00002-of-00002.gguf \
    --gguf engram.gguf --out model.basalt
```

The converter validates the backbone's split metadata separately, accepts only architecture-owned tensors in the companion,
and checks its combined tensor count. The table is copied into the pack's existing `engram` section; this does not add an
external-table runtime option or change its row values.

## DeepSeek native pack

From DeepSeek's release ([deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214),
or `-1017`) alone, with `--checkpoint`. Every tensor holds the released values exactly:

| Release | Pack |
|---|---|
| routed experts: MXFP4 (I8 E2M1 pairs, an E8M0 scale per 32) | `experts`: ggml MXFP4 (type 39), bit for bit; layout v5 |
| FP8 projections: E4M3, a UE8M0 scale per 32 x 32 block | `gguf`: MXFP8 (type 46), the codes as stored and each block's scale on each of its 32 rows; BF16 where the engine reads BF16 (the indexer's `attn_q_b`) |
| embedding, output head, other BF16 | `gguf`: BF16 as stored; F32 (widened) where the engine reads F32 (norms, routers, hyper-connection weights) |
| Engram tables: E4M3, an E8M0 scale per 32 | `engram`: type 43 rows of 264 bytes (per 32 values the scale, then the codes); the gate the product of its query and key weights, in F32 |
| DSpark drafter `mtp.*` | `dspark/gguf`: a `dflash` GGUF with the same tensors as llama.cpp's drafter; projections MXFP8, experts MXFP4, Markov tables BF16 |
| `vision.*`, `aligner.*`, `image_*` | `vision/mmproj`: a `deepseek41v` clip GGUF, BF16 matrices and F32 vectors (the fused `mlp.w1` split into gate and up) |

The metadata, tokenizer and Engram hash constants (primes, layer multipliers, compressed token map) come from `config.json`,
`tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`, as llama.cpp's converter computes them. The engine
runs the MXFP8 projections on tensor cores: decode on `native_mmvq` (each 32-value block an exact f16 MMA against the Q8_1
activations), prompts on the FP8 block-scaled GEMM (`mxf8f6f4`, MXFP8 activations); the BF16 output head on `native_mmvq`'s
BF16 rows (bf16 MMA), the BF16 embedding rows read as stored.

`--stream-shards` lets the shards arrive while it runs (downloaded in file order by another process) and deletes each once
used, so the disk holds the output and a shard or two: all 48 shards are read, the two Engram shards last. For 1214 the pack is about
476 GiB: experts 268.9, Engram 188.8, `gguf` 9.5, `dspark/gguf` 7.4, `vision/mmproj` 0.9.

```sh
python3 tools/convert/convert.py --checkpoint DeepSeek-V4.1-Flash-1214 --stream-shards \
    --out DeepSeek-V4.1-Flash-1214.basalt --name DeepSeek-V4.1-Flash-1214
```
