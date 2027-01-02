# `.basalt` model file

One file holds everything the engine, the server and the vision sidecar load: weights, tokenizer and chat template, MTP or DSpark
drafter, 8-bit hyper-connection copies, vision projector, and the GGUF metadata with default sampling. Flags and the expert profile are
not in it.

- **Layout:** a 64 KiB header (magic `BASALTMF`, version 2 for one file and 3 for parts, up to 511 named sections with offset, size and SHA-256), then sections aligned
  to 2 MiB; a pack too large for one file comes in [parts](#packs-in-parts). Authoritative: [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Versions:** a pack of one file is written as version 2, so older engines read it; a pack in parts is version 3 in every file, which an older engine refuses with its version error. Version 1 files convert with
  [tools/migrations/basalt_v1_to_v2.py](../tools/migrations/README.md), without a download. What changed:
  [file format changes](basalt-file-changelog.md).
- **Integrity checks:** the engine checks every section's SHA-256 once at the load boundary, before a loader reads any weight, and refuses a section with no digest or a byte that does not match the header, naming the section and both hashes. Sections hash in parallel, using SHA-NI when the CPU supports it. A file longer than its declared `file_bytes`, and a part longer than its table size, are refused when opened. Metadata-only reads and `--gpu-plan` do not hash sections.

## Packs in parts

Hugging Face takes files of up to 500 GB, so a larger pack comes in parts: `NAME-01.basalt`, `NAME-02.basalt`, and so on. A pack
that fits in one file stays a plain `NAME.basalt`; the engine reads it as a pack of one part.

- **Run part 1.** `--model NAME-01.basalt` is the only part `--model` takes; the engine finds the others beside it by
  replacing the trailing `-01` with `-02`, `-03`, ... in the same folder, and nothing else. Another part passed to
  `--model` fails with `NAME-02.basalt: not part 1`. Keep the parts together and under those names when you download or move them.
- **What a part holds.** A section is never split, so each part holds whole sections. Part 1 holds the header and the index:
  each section's part and offset in that part's file, and every later part's size and the pack's id. Every other part has a short
  header of its own (its number, the pack's id and its own sections), so the engine tells a file of another pack from a part
  of this one. A missing part fails with `NAME-02.basalt: missing`, a part of another pack with `NAME-02.basalt: not this pack`,
  a short one with `NAME-02.basalt: truncated`. The layout is in [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Convert.** `tools/convert/convert.py --max-part-gb N` (default 480, in GB of 10^9 bytes) cuts a pack larger than N at section
  boundaries into parts, filling each part in section order. One section larger than N is an error naming it.
- **Re-split an existing pack** without reconverting; every section arrives byte for byte and is checked against its hash:

```sh
python3 tools/resplit.py PACK-01.basalt --out DIR --max-part-gb 480     # new files in DIR; a large limit joins the parts
python3 tools/resplit.py PACK.basalt --in-place --max-part-gb 480       # cut one file where it lies, no second copy
```

  `--in-place` moves the later parts out of the file's tail chunk by chunk, reading each chunk back from the disk before it
  shortens the file; run the command again to continue after an interruption.
- **Tools.** `verify_pack.py`, `tools/model_file.py` and the server read a pack of parts through part 1 and count it once, with its
  size the parts together. Tools that add a section to a pack (`--into`) or take a pack as input (`--sections-from`, `--splice`)
  read one file: join the parts first with `resplit.py`. The [PLE splice](#replace-a-qwen-n-gram-table) accepts part 1 directly.
- **Verification memory.** The standard verifier checks tensor bytes in bounded reads. It takes an optional memory
  budget with `python3 tools/convert/verify_pack.py PACK.basalt --gguf SOURCE.gguf --max-ram 4G`. The budget limits
  worker buffers (at least `64M`), with interpreter and metadata overhead additional. On Windows the option also
  caps the process working set; when the token refuses the cap the tool warns and the run continues under the
  worker budget. Packs converted from the special BF16 source format use a separate verifier and
  require omitting `--max-ram`. They need `--hf-dir` when the GGUF lacked tensors that came from the checkpoint.

## Build a pack from a GGUF

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--compat-bf16] [--name NAME]
```

`--help` describes every input. `--compat-bf16` converts GGUF projections stored as BF16 in another type. A pack built this way
without the official tuned drafter is slower than the official file. `--mmproj` takes the projector as llama.cpp's converter
writes it: a model whose encoder reads its matrices as BF16 or F32 (qwen4exp) gets them rewritten on the way into the pack
(`pack_vision.projector_target_type`), so an F16 projector is not a problem.

Each pack's sections, inputs and converter command are on the page for its model.

## DeepSeek pack

Sections, the DSpark drafter and how to attach it: [DeepSeek packs](model-file/deepseek.md#deepseek-pack).

## DeepSeek native pack

Built from DeepSeek's release: [DeepSeek packs](model-file/deepseek.md#deepseek-native-pack).

## Flash-Next packs

NVFP4, QAD and FP4-Local: [Flash-Next packs](model-file/qwen38-flash-next.md).

EXL3 (converted from an ExLlamaV3 checkpoint): [Flash-Next EXL3 pack](model-file/qwen38-flash-next.md#flash-next-exl3-pack).

## Replace a Qwen n-gram table

For Flash-Next and Qwen4 MoE, take `per_layer_token_embd.weight` from a GGUF or another pack of the same trained model.
The experts can use different formats. Check the old and new table types and byte difference with `--dry-run`:

```sh
python3 tools/convert/convert.py --splice BASE.basalt --ple TABLE.gguf --out NEW.basalt --dry-run
python3 tools/convert/convert.py --splice BASE.basalt --ple DONOR.basalt --out NEW.basalt
```

Either donor works with either command. Use part 1 for a split pack. The header check compares shapes and available
lookup and vocabulary metadata. Matching headers alone cannot identify a fine-tune. The write copies the stored rows
without rounding, updates offsets and checksums and keeps every other tensor byte for byte. Allow space for a full
new pack. For a safetensors source, use [`--ple-q`](model-file/qwen4-35b-a3b.md) instead.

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

## Mistral 5 Nano pack

[Mistral 5 Nano pack](model-file/mistral5.md).

## Muse Glimmer 1.5 pack

[Muse Glimmer 1.5 pack](model-file/museglimmer.md).
