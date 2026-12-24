# DeepSeek packs

## DeepSeek pack

- `dense`: F32 and BF16 tensors. `gguf`: quantized non-expert tensors. `experts`: routed experts per layer.
- `engram`: the Engram table alone (IQ4_NL rows of 144 bytes, Q5_K rows of 176, Q6_K rows of 210, MXFP4 rows of 136
  in the NVFP4 pack, or MXFP8 rows of 264: type 43, one E8M0 scale then 32 E4M3 codes per 32 values), 2 MiB aligned.
- `vision/mmproj`: present only when built with `--mmproj`; the engine and `basalt-vision --model FILE.basalt` read it in place.
- `dspark/gguf`: DeepSeek's DSpark drafter. To attach it to a single file that has no drafter, without copying weights, run

```sh
python3 tools/convert/convert.py --dspark DRAFTER.gguf --into PACK.basalt --undo-dir DIR
```

Use a new undo directory and keep it until you have checked the result. The converter checks the size and SHA-256
of the bytes it appends against the drafter it inspected before it switches the section table. Keep the pack and
drafter unchanged during the conversion. To undo the append, run

```sh
python3 tools/convert/convert.py --roll-back --into PACK.basalt --undo-dir DIR
```

To replace a drafter or add one to a multipart pack, write a separate pack. Pass the first part or the single input file.

```sh
python3 tools/convert/convert.py --splice BASE-01.basalt --dspark DRAFTER.gguf --out NEW.basalt
```

Allow space for a full copy on the output filesystem. The converter checks the drafter's geometry, projections, expert
triples and token IDs against the target before copying. It updates the metadata and reads back every section of
every output part, including the vision projector, to verify its SHA-256 before publishing. The input files stay intact.
The [drafter formats](../models/deepseek41.md#drafting) can differ from the target's quantization.

Use `--max-part-gb` to limit each output part. The converter splits and verifies the copy in a temporary directory
before publishing the numbered files, with `NEW-01.basalt` last. Use a fresh output name for a new set of parts.
`--force` permits replacing only the path given to `--out`. Existing sibling parts and split journals block the conversion
even for a single-file result. Finish an interrupted split before reusing its name.

An abrupt stop can leave a `.dspark-splice-*` directory or later parts without part 01. Retry with a fresh output name.
An interruption just after replacement can also leave a complete new pack. Check all its sections before removing
any leftover files.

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
