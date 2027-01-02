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
- For mixed expert formats check [quant selection](../../../src/program/model_registry.cpp).
  A UD tag can take precedence over a recorded mix. Without either, a mix lacking a strict byte
  majority can yield `Unknown`. Without an expert layout, the largest quantized dense type by
  bytes normally wins. For mixed layers record the main expert type in
  `meta.quantized_from.expert_variant` and check the combined label such as `Q6_K-Q5_K`.
  Add a `format_label` override only for a name that differs from ggml's.

## Publish accurate metadata in the change

Keep `MODELS` in `tools/check_benchmarks.py` and [models.json](../../models/models.json) aligned
with the registry. Check all derived tables using the [integration matrix](#integration-matrix).

| Entry | What to check |
| --- | --- |
| Registry name, `type`, `maxContext` | Exact community name, `moe` or `dense`, trained length |
| `input`, `maxGpus`, `expertsInRam` | Actual modalities, largest supported GPU mode and RAM capability |
| `guide`, `pack` | Model guide and published Hugging Face URL, or `null` for an unpublished pack |
| `packs`, `recommend` for published packs | Only this release's files, smallest first, supported `kv` values in preference order and `context` at most `maxContext` |
| Optional `successor` | A newer replacement of the same type with a pack |

Document the conversion recipe, supported configurations and [measured precision](precision.md).
Use the release name consistently across the model guide, pack specification and precision page.

## Integration matrix

Run from the repository root. Use pytest to collect the metadata functions. Direct execution of
`python3 tools/test_model_metadata.py` can exit successfully without running a test.

```sh
python3 -m pytest -q tools/test_model_registry.py tools/test_model_metadata.py tools/test_bench_fixtures.py
python3 tools/flags/gen.py --check
bash tools/check_model_layering.sh
```

Report collection and result counts, failures and skip reasons for each test suite. Check new cases
appear in the collected tests. For path examples below substitute the actual architecture, test and
build directories. Check that newly added sources are tracked when running checks based on `git ls-files`.

| When | Source and dependent files | Verification and expected result |
| --- | --- | --- |
| Every release | `src/models/registry_table.cpp`, `tests/program/model_registry_test.cpp`, `tools/check_benchmarks.py` and `docs/models/models.json` | Registry and metadata tests above agree. Run `ctest --test-dir build -R '^model_registry_test$' --no-tests=error` and check the real pack's name and quant |
| Every release | [README](../../../README.md), [model index](../../models/index.md), model guide and catalog | Metadata tests resolve the guide, context, pack links and inputs. Check [adapter parsing](../../../tools/test_model_metadata.py) for GPU counts and KV formats |
| Documented results | [Precision index](../../precision/index.md), precision page and [pack documentation](../../model-file.md) | Follow links, compare recipes to the converter and trace results to recorded runs |
| New architecture | `cmake/models.cmake`, guarded targets, adapter factory and sources | [Build with and without the ID](../../building.md#building-only-some-models). Only the selected build registers the adapter |
| New architecture or shared code | `tools/check_model_layering.sh` and [Python rules](../../../tools/check_model_layering.py) | Inspect manual owner lists and name patterns for coverage, extend where needed and run the layering check. Shared targets must remain independent |
| New or changed pack route | Converter registration, tensor mapping and pack reader | Run the relevant suite, for example `python3 -m pytest -q tools/convert/test_convert_hy4flash.py` for Hy4. Confirm positive and negative cases and real rows |
| Flags or changed support | `data/flags.toml` and generated files | Run [generation](execution.md#register-an-architecture-once) then `--check` above. Expect no stale files |
| Tokenizer or fixture changes | `data/bench/`, architecture fixtures and [actual token lengths](validation.md#prepare-inputs-and-runs) | Run fixture tests above and verify upstream IDs and boundary lengths separately |
| Protocol or template changes | `serve/models/`, template fixtures and dialect tests | Run `python3 -m pytest -q serve/tests/test_reasoning_effort.py` and the relevant encoder and dialect suites. Check the advertised tiers and streamed output |
