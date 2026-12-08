# `.basalt` model file

One file holds everything the engine, the server and the vision sidecar load: weights, tokenizer and chat template, MTP or DSpark
drafter, 8-bit hyper-connection copies, vision projector, and the GGUF metadata with default sampling. Flags and the expert profile are
not in it.

- **Layout:** a 64 KiB header (magic `BASALTMF`, version 2, up to 511 named sections with offset, size and SHA-256), then sections aligned
  to 2 MiB. Authoritative: [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Versions:** the engine reads version 2 only. Version 1 files convert with
  [tools/migrations/basalt_v1_to_v2.py](../tools/migrations/README.md), without a download. What changed:
  [file format changes](basalt-file-changelog.md).

## Build a pack from a GGUF

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--ple-gguf FILE] [--compat-bf16] [--name NAME]
```

`--help` describes every input. `--compat-bf16` converts GGUF projections stored as BF16 in another type. A pack built this way
without the official tuned drafter is slower than the official file.

`--ple-gguf FILE` takes the PLE n-gram table from a standalone GGUF byte for byte (type and shape as stored: a BF16 table
stays BF16, whose rows the engine reads natively; a Q8_0 or IQ4_NL table also works and makes a smaller pack) instead of
the model shards' copy; `--verify` needs the same flag.
The BF16 table is about 18 GiB (19.2 GB) larger than the shards' Q8_0 copy, with 256-byte direct-I/O rows; the Qwen4
page has the memory and device-path details.

A Qwen4 GGUF whose last block is llama.cpp's next-n block gets that block as the engine's `mtp/dense`, `mtp/dense.index`
and `mtp/experts` sections; the trunk's `qwen4exp.block_count` drops by one and `nextn_predict_layers` stays. Those packs
need `--compat-bf16`: the trunk's hyper-connection `*_down_inject` and `ssm_beta_alpha` are stored Q8_0, and the engine
reads them as BF16. Their BF16 attention, GDN and shared-expert projections are rounded once to Q8_0 in `gguf` (the
engine's native dense path needs quantized blocks); `meta.conversions.gguf` records it and `--verify` repeats it.
See [Qwen4-35B-A3B pack](model-file/qwen4-35b-a3b.md#from-unsloths-gguf).

Each pack's sections, inputs and converter command are on the page for its model.

## DeepSeek pack

Sections, the DSpark drafter and how to attach it: [DeepSeek packs](model-file/deepseek.md#deepseek-pack).

## DeepSeek NVFP4 pack

Built from NVIDIA's checkpoint: [DeepSeek packs](model-file/deepseek.md#deepseek-nvfp4-pack).

## Flash-Next packs

NVFP4, QAD and FP4-Local: [Flash-Next packs](model-file/qwen38-flash-next.md).

EXL3 (converted from an ExLlamaV3 checkpoint): [Flash-Next EXL3 pack](model-file/qwen38-flash-next.md#flash-next-exl3-pack).

## Qwen3.8-27B pack

Sections, both checkpoints and the `NVFP4_PLANES` tensor type: [Qwen3.8-27B pack](model-file/qwen38-27b.md).

## Qwen3.6-35B-A3B pack

Built from the BF16 checkpoint with GPU-quantized NVFP4 routed experts: [Qwen3.6-35B-A3B pack](model-file/qwen36-35b-a3b.md).

## Qwen4-35B-A3B pack

Sections, the calibrated experts and the int8 dense copy: [Qwen4-35B-A3B pack](model-file/qwen4-35b-a3b.md). The published pack: [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt); how to run it: [guide](models/qwen4-35b-a3b.md).

## Hy4-flash NVFP4 pack

The NVFP4 pack: [Hy4-flash packs](model-file/hy4-flash.md#hy4-flash-nvfp4-pack). The test pack from a Q4_K_M GGUF is on the same page.

## Inkling 2 Mini pack

[Inkling 2 Mini pack](model-file/inkling2.md).

## Gemma 4 pack

[Gemma 4 pack](model-file/gemma4.md).

## ERNIE-5.5-Flash pack

[ERNIE-5.5-Flash pack](model-file/ernie55.md).
