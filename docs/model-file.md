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
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--compat-bf16] [--name NAME]
```

`--help` describes every input. `--compat-bf16` converts GGUF projections stored as BF16 in another type. A pack built this way
without the official tuned drafter is slower than the official file.

Each pack's sections, inputs and converter command are on the page for its model.

## Any source, recognised by itself

```sh
python3 tools/convert/convert.py --source PATH --out MODEL.basalt [--work-dir DIR] [other options]
```

`--source` stands for `--gguf`/`--mmproj`, `--checkpoint` or `--exl3` and recognises what it is given
([source_formats.py](../tools/convert/source_formats.py)):

- a GGUF, or the first part of a split one (the other parts and an `mmproj` beside it are found), or a folder holding one;
- an Ollama model by name (`qwen3:8b`, `namespace/model:tag`) or its manifest file: its model blob and projector blob are GGUFs
  (`OLLAMA_MODELS` or `~/.ollama/models`);
- a checkpoint directory in BF16, FP8 or NVFP4 (read by `--checkpoint` as it is), or an EXL3 one (`--exl3`);
- a GPTQ (2, 4 or 8 bits, act-order, both zero conventions), AWQ (GEMM, 4 bits) or MLX (any bits, mixed per layer, stacked experts)
  checkpoint: read back to a BF16 checkpoint in `--work-dir` (as large as the model in BF16; delete it afterwards), then converted
  like one. The pack is then quantized from the quantizer's own weights, so it is never closer to the original model than that
  checkpoint was: convert the original BF16 checkpoint when there is one.

EXL2 and the other weight-only formats (compressed-tensors, bitsandbytes, HQQ, AQLM, quanto, EETQ) are recognised and refused with
what to convert instead. The architecture must still be one the converter knows.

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
