# Convert and identify a checkpoint

[Adding a model](../adding-a-model.md) · Next [Execution](execution.md)

Read the [pack format](../../model-file.md) and the nearest converter. Start with a target-only text
pack where the architecture allows it. Add optional sections independently so a failed conversion or
incorrect prediction can be traced to one input.

## Map the source

1. Pin the source revision and inspect the shard index, configuration, tensor headers, tokenizer, template
   and license. Resolve tied weights and optional sections before reading large payloads.
2. For each tensor family record source name, layer range, dimensions, orientation, dtype, scale layout,
   destination section and the loader that consumes it. Account for fused gate/up tensors, transposes,
   padded vocabularies and the difference between a logical tensor and its physical rows.
3. Check [architecture dispatch](../../../tools/convert/arch/__init__.py). Import and register a new
   rule when needed. Assert which rule is selected for every input spelling. The registry lookup can
   fall back to `qwen4exp`, so a successful lookup alone proves little.
4. Reject incompatible dimensions, missing tensors, unexpected duplicates, mismatched tokenizer or
   side inputs and unsupported quantization before allocating the complete model. Preserve source
   provenance, required license text, protocol metadata and layout information.
5. Stream large experts and embedding tables in output order where practical. Budget temporary disk
   space and peak host memory. Convert from the floating-point source directly to the chosen format.
6. Check section bounds, offsets, alignment, byte counts and metadata against the reader. Confirm that
   an absent optional section is handled and that a malformed supplied section produces an error.

Compare the [Hy4 pack layout](../../model-file/hy4-flash.md), [BF16 reader](../../../tools/convert/hy4flash_bf16.py)
and [Qwen4 pack stages](../../model-file/qwen4-35b-a3b.md). Some existing packs have several source
formats. Verify the intended input route before copying a conversion command.

## Test without a full checkpoint

Build a small synthetic shard set with distinguishable nonzero rows, separate head and embedding shards,
first and last expert layers and missing optional sections. Check names, bytes and shapes after conversion.
Exercise wrong configurations, truncated sections, bad offsets, swapped inputs and corrupt data. Test dry
runs and verification where available. Follow [Hy4 conversion tests](../../../tools/convert/test_convert_hy4flash.py)
and [Qwen4 fixtures](../../../tools/convert/qwen4moe_fixture.py).

On the real pack compare representative first, middle and last rows from every distinct layout with
the original weights after the intended transform. Check what the loader places on the device as well
as what the converter writes. A byte-perfect copy can still be interpreted with the wrong stride.

## The model registry

[registry_table.cpp](../../../src/models/registry_table.cpp) lists releases independently of the build.
[src/program/model_registry.cpp](../../../src/program/model_registry.cpp) matches metadata and reads
the quant. The display name does not select the model. A build with one adapter can identify another
model's pack without running it.

- Register the community name, `general.architecture` and optional alias, `gguf_kv` prefix, layer
  count, width and routed expert count (zero for dense). Use the loader's dimensions. Check unknown shapes.
- Put a more specific release before the fallback for identical shapes. Match a stable integer in
  `hf_config`. Hy4.1 uses `dfly_logit_correction_rank` of 128. Test both releases, including a
  target-only pack, so identification does not depend on loading a drafter.
- Set the community KV choice when int8 is unavailable or experimental. Test the real pack with
  `model_registry_test PACK` and add shape and quant cases to [registry tests](../../../tests/program/model_registry_test.cpp).
- Quant normally comes from the gate/up format with the most bytes in `experts.layout`, otherwise the
  largest quantized dense type by bytes. For mixed layers record the main expert type in
  `meta.quantized_from.expert_variant` and check the combined label such as `Q6_K-Q5_K`.
  Add a `format_label` override only for a name that differs from ggml's.

## Publish accurate metadata in the change

Keep `MODELS` in `tools/check_benchmarks.py` and [models.json](../../models/models.json) aligned
with the registry. Run `tools/test_model_registry.py` and `tools/test_model_metadata.py`.

| Entry | What to check |
| --- | --- |
| Registry name, `type`, `maxContext` | Exact community name, `moe` or `dense`, trained length |
| `input`, `maxGpus`, `expertsInRam` | Actual modalities, largest supported GPU mode and RAM capability |
| `guide`, `pack` | Model guide and published Hugging Face URL, or `null` for an unpublished pack |
| `packs`, `recommend` for published packs | Only this release's files, smallest first, supported `kv` values in preference order and `context` at most `maxContext` |
| Optional `successor` | A newer replacement of the same type with a pack |

Document the conversion recipe, supported configurations and [measured precision](precision.md).
Use the release name consistently across the model guide, pack specification and precision page.
