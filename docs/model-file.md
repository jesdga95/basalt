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

## DeepSeek pack

Sections, the DSpark drafter and how to attach it: [DeepSeek packs](model-file/deepseek.md#deepseek-pack).

## Gyro pack

A Gyro GGUF stores its routed experts in a block-Hadamard-rotated basis: the encoder replaced each expert weight `W`
by `W * diag(s) * H_b^T` per block of `b` input columns, with `H_b` the normalized Sylvester-Walsh-Hadamard matrix and
`s` a +/-1 sign vector. The weights are the APR trellis formats (types 144-149: `TQ2_T`, `TQK6`, `TQK7`, `TQP5`, `TQP6`
and `TQP7` - a Gyro-M pack uses `TQ2_T` on every layer, a Gyro-L pack `TQK6` gate/up and `TQK7` down), so a folded expert
is not readable as it sits.

Since `H_b` is orthonormal and symmetric, `W x = W' (H_b (s * x))`: every activation that enters a folded weight - the
gate/up input `x` and the down input `h` - goes through `H_b (s * x)` before it is quantized, on every path (CPU and
GPU, decode and prompt). The pack carries the transform in `experts.hadamard`, which the converter writes from the
source's `prism.hadamard.*` metadata, and its `experts.layout` is version 9, which says the experts are folded. A pack
with one and not the other is refused at start, as is a block that does not divide an input it would rotate: a path
that cannot apply the rotation refuses the pack rather than run the weights in the wrong basis.

Nothing else changes - convert a Gyro shard exactly like any other:

```sh
python3 tools/convert/convert.py --gguf GYRO-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out GYRO.basalt
```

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
