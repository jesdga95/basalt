# Expert cache policy packages

A package replaces the RAM expert tier's LRU victim selection without changing expert arithmetic. It supplies its own inference architecture, weights, and training behavior. Basalt supplies routing and cache-history observations through a stable native ABI; it does not know how a policy computes scores.

Only DeepSeek currently supplies the runtime inputs. The default remains LRU. Packages are an opt-in diagnostic, not an automatic performance improvement or a universal prediction model.

## Package layout

A directory contains:

- `policy.json`: format version, runtime ABI, platform-neutral library basename, weights filename, architecture name and definition, and training definition.
- The native runtime library and its weight file.
- `architecture.json`: architecture name, input contract, and enough structure for a reader to understand the network and tensor layout.
- `training.json`: the package-local Python module and training entry point, with the training recipe.
- The training module. It may have its own dependencies; Basalt does not import or run it.

All paths in these JSON documents are filenames within the package, not arbitrary paths. Architecture names must agree between the manifest, definition, and runtime. Invalid tensor shapes, non-finite values, missing files, incompatible ABI versions, and unsupported feature requirements refuse startup. Model-sized expert allocations do not depend on the package's weight size.

Native libraries and training code run with the user's process privileges. Load only packages you trust. Inference reads the package but does not write it, launch a training process, or load Python.

The source tree includes the retained DeepSeek model in `policies/gru_residual/package/`. Installation places that directory's files and the native runtime together under `lib/basalt/expert_policy/gru-residual-v1`. Use that installed directory directly, or export another package with the trainer. The reference layout is:

```
policy.json
architecture.json
training.json
training.py
basalt_expert_policy_gru_residual.so       # or the corresponding Windows DLL
weights.rmodel
```

## Runtime boundary

`include/basalt/expert_policy/abi.h` is the C ABI. A runtime exports `basalt_expert_policy_v1`, returning a table of creation, destruction, reset, layer-start, and candidate-score functions. The entry point declares its architecture and required inputs:

- Selected expert IDs, layer and token indices.
- Recency, previous reuse gap, two usage windows, cumulative use, profile rank, current-set overlap, and candidate residency.
- Optional raw router scores and selection bias.
- Optional bounded router-input and prompt-feature vectors.
- Whether scalar single-token rows are required and whether concurrent sessions are unsupported.

These are semantic observations, not the reference network's internal 128-column feature encoding. A package chooses its own normalization, state, recurrence, and score calculation. A new architecture or training algorithm that uses this contract needs no Basalt source change. Widening the semantic input contract requires an ABI version change.

Basalt calls `start_layer` before recording that layer's selected experts, then scores eviction candidates. Equal scores retain LRU tie-breaking. A non-finite score or failed layer input falls back or refuses the request rather than silently producing an invalid cache decision. Package state is allocated at startup; the expert tier's RAM and VRAM budgets remain independently fixed.

`policies/gru_residual/` is the reference runtime. Its version-6 weight file contains a per-layer GRU, multi-horizon reuse heads, and a bounded residual correction over a frozen context model. It needs 16 router-input values, 56 prompt features, scalar decode rows, and one session. Prefill, wide windows, unsupported prompts, and unsupported model configurations stay on LRU. There is no speculative prefetch or live weight update.

Enable it explicitly:

```sh
basalt --model MODEL.basalt --diag-tier-package INSTALL/lib/basalt/expert_policy/gru-residual-v1 [other model flags]
```

Add `--diag-tier-guard` for the best-effort degradation guard. It measures local throughput, read pressure, and policy overhead, not counterfactual LRU speed in the same interval. It does not guarantee improvement in every interval. `POLICY` in the engine log reports package inference, victim-selection, and projection time separately.

## Capture

Expert traces and raw router traces are separate, bounded diagnostic writes. Normal inference does not write them. See [diagnostics](../configuration/diagnostics.md) for their flags and [the trace pipeline](../../tools/expert_cache/README.md) for corpus capture, causality, and validation requirements.

## Training and export

`tools/expert_policy/train.py` loads the package's declared training entry point. NumPy and CPU PyTorch are offline dependencies, not engine dependencies. Use whole-request splits, keep held-out tasks out of fitting and normalization, and do not use future generated tokens as current inputs.

Train the frozen context stage:

```sh
python3 tools/expert_policy/train.py policies/gru_residual \
  --mode base --corpus BASE_CORPUS --output CONTEXT --epochs 5 --threads 8
```

Select the checkpoint with validation replay, not training loss alone. Fit the bounded RMSProp residual on a sequential adaptation corpus:

```sh
python3 tools/expert_policy/train.py policies/gru_residual \
  --mode residual --corpus BASE_CORPUS --adaptation-corpus ADAPTATION_CORPUS \
  --checkpoint CONTEXT/epoch-N.pt --output RESIDUAL --threads 8 \
  --runtime BUILD/basalt_expert_policy_gru_residual.so
```

The residual uses delayed labels that never cross unresolved request boundaries, a fixed reservoir with stored soft logits, bounded memory, and periodic optimizer resets on source changes. Training occurs offline. Freeze and validate its exported artifact before using it at runtime.

Export an already trained adapter without retraining:

```sh
python3 tools/expert_policy/train.py policies/gru_residual \
  --mode export --corpus BASE_CORPUS --checkpoint CONTEXT/epoch-N.pt --adapter ADAPTER.pt \
  --runtime BUILD/basalt_expert_policy_gru_residual.so --output PACKAGE_DIR
```

The runtime library is platform-specific. Rebuild it for the target rather than copying a Linux library to Windows. A package may instead ship another architecture's native implementation and training entry point with the same ABI.

A candidate package still needs real score parity, greedy token and raw-router identity against LRU, bounded resource checks, and cold ABBA measurements at a stated power limit and fixed expert placement. One workload's read or throughput improvement does not establish a universal win or a default-policy change.
