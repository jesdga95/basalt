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

`--roll-back --into PACK.basalt --undo-dir DIR` reverts it.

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

## DeepSeek FITQ 2.0 pack

From a FITQ 2.0 safetensors folder (container version 2) with `--fitq`:

```sh
python3 tools/convert/convert.py --fitq DeepSeek-V4.1-Flash-1214-FITQ2 --stream-shards \
    --out DeepSeek-V4.1-Flash-1214-FITQ2.basalt --name DeepSeek-V4.1-Flash-1214-FITQ2
```

All supported FITQ 2.0 tensors are copied without re-quantization; `streams` are transposed from `input_major` to
`output_major` (`[n_out / 16, n_in / 16, W]` `u32`):

| Source | Pack |
|---|---|
| routed experts (`fq0p5..fq6`) | `experts`: types `240..254`, layout v8 (per-expert types), fixed 16B-aligned tail (`gu_s_row`, `dn_s_row`, `gu_sign_in`, `gu_sign_out`, `dn_sign_in`, `dn_sign_out`, `units[4]`) |
| dense projections (`attn`, `shared`, `engram_kv`, `output.weight`) | `gguf`: types `240..254` or `plain8` (`255`) with a 32-byte `FitqMatHeader` (`magic`, `rot_in`, `rot_out`, `unit_bits`, `groups`, `n_out`, `n_in`) |
| `token_embd.weight` (`int8row`) | `gguf`: type `256`, rows of `[F16 scale | U8 q[d]]` decoded as `scale * (q - 128)` |
| Engram tables (`packedrow`) | `engram`: types `260..274` (`[F16 scale | u32[W]]`, 256 values/row); `meta.engram.fitq_unit` stores the code unit |
| indexer `wk`/`wq_b`, `vision.*`, `aligner.*` | reconstructed in FP64 and stored as BF16 (`gguf` and `vision/mmproj`; omit vision with `--no-vision`) |
| `mtp.*` (DSpark drafter) | `dspark/gguf`: converted natively as FITQ 2.0 projections, `ffn_fitq_exps.weight` routed experts, and BF16 Markov tables; override or splice an existing drafter with `--dspark` or `--sections-from` |

See [docs/precision/fitq.md](../precision/fitq.md) for arithmetic, activation quantization, and validation details.
