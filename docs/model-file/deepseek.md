# DeepSeek packs

## DeepSeek pack

- `dense`: F32 and BF16 tensors. `gguf`: quantized non-expert tensors. `experts`: routed experts per layer.
- `engram`: the Engram table alone (IQ4_NL rows of 144 bytes, Q5_K rows of 176, Q6_K rows of 210, MXFP4 rows of 136
  in the NVFP4 pack, or MXFP8 rows of 264: type 43, one E8M0 scale then 32 E4M3 codes per 32 values), 2 MiB aligned.
- `vision/mmproj`: present only when built with `--mmproj`; the engine and `basalt-vision --model FILE.basalt` read it in place.
- `dspark/gguf`: DeepSeek's DSpark drafter. Attach it to an existing pack without copying weights:

```sh
python3 tools/convert/convert.py --dspark DRAFTER.gguf --into PACK.basalt --undo-dir DIR
```

`--roll-back --into PACK.basalt --undo-dir DIR` reverts it.

## DeepSeek NVFP4 pack

From NVIDIA's checkpoint ([nvidia/DeepSeek-V4.1-Flash-1017-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4)),
with the tokenizer, metadata, vision projector and DSpark drafter of a DeepSeek pack (`--sections-from`). The routed experts move
bit for bit; the FP8 projections (32 x 32 block scales) become Q8_0 of their exact values, BF16 where the base pack reads BF16;
the MXFP4 Engram rows are kept; each tensor is checked against the base pack's. `--stream-shards` lets the shards arrive while
it runs (downloaded in file order by another process) and deletes each once used, so the disk holds the output and a shard or
two. The routed experts' shards and those holding the other tensors and the Engram tables are needed; the drafter
and vision shards are not.

```sh
python3 tools/convert/convert.py --sections-from DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt --checkpoint nvidia-ds \
    --stream-shards --out DeepSeek-V4.1-Flash-1017-NVFP4.basalt --name "DeepSeek-V4.1-Flash-1017 NVFP4"
```

## DeepSeek native pack

From DeepSeek's release ([deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214),
or `-1017`) alone: `--checkpoint` without `--sections-from`. Every tensor holds the released values exactly:

| Release | Pack |
|---|---|
| routed experts: MXFP4 (I8 E2M1 pairs, an E8M0 scale per 32) | `experts`: ggml MXFP4 (type 39), bit for bit; layout v5 |
| FP8 projections: E4M3, a UE8M0 scale per 32 x 32 block | `gguf`: MXFP8 (type 46), the codes as stored and each block's scale on each of its 32 rows; BF16 where the engine reads BF16 (the indexer's `attn_q_b`) |
| embedding, output head, other BF16 | `gguf`: BF16 as stored; F32 (widened) where the engine reads F32 (norms, routers, hyper-connection weights) |
| Engram tables: E4M3, an E8M0 scale per 32 | `engram`: type 43 rows of 264 bytes (per 32 values the scale, then the codes); the gate the product of its query and key weights, in F32 |
| DSpark drafter `mtp.*` | `dspark/gguf`: a `dflash` GGUF with the same tensors as llama.cpp's drafter; projections MXFP8, experts MXFP4, Markov tables BF16 |
| `vision.*`, `aligner.*`, `image_*` | `vision/mmproj`: a `deepseek41v` clip GGUF, BF16 matrices and F32 vectors (the fused `mlp.w1` split into gate and up) |

The metadata, tokenizer and Engram hash constants (primes, layer multipliers, compressed token map) come from `config.json`,
`tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`, as llama.cpp's converter computes them. Running it needs
MXFP8 dense matrix kernels for decode and prompt, a BF16 output head and BF16 embedding rows.

`--stream-shards` works as for the NVFP4 pack: all 48 shards are read, the two Engram shards last. For 1214 the pack is about
476 GiB: experts 268.9, Engram 188.8, `gguf` 9.5, `dspark/gguf` 7.4, `vision/mmproj` 0.9.

```sh
python3 tools/convert/convert.py --checkpoint DeepSeek-V4.1-Flash-1214 --stream-shards \
    --out DeepSeek-V4.1-Flash-1214.basalt --name DeepSeek-V4.1-Flash-1214
```
