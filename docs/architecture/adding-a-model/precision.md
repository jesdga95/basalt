# Establish correctness and select a pack

[Adding a model](../adding-a-model.md) · Next [Conversion](conversion.md)

Choose the independent reference before optimizing. Preserve a revision of the first correct Basalt
implementation, its pack and its placement. The reference measures fidelity to the checkpoint.
The Basalt revision isolates the effects of subsequent changes.

## Establish the arithmetic

For each operation write down its upstream source, input and weight types, accumulator, rounding points
and output type. Check actual runtime defaults, including values inferred from a tensor's dtype.

- Trace residual order, normalization epsilon, reduction precision and activation functions.
- Check attention scaling, RoPE positions and masks on both sides of a window boundary.
- Compare router scores before bias, selected IDs and weights after normalization. Check ties and groups.
- Trace embedding scales, hash history, recurrent updates, KV conversion and cache reads.
- Include vocabulary masking, head precision and the drafter's correction order.

Pin checkpoint and tokenizer revisions, upstream code, inference settings and the reference generation
command. Save input IDs, positions and selected intermediate rows. Check known prompts against the
upstream implementation and inspect free generation, including punctuation, whitespace and non-English
text. Resolve disagreements between references before optimizing for a score. An incorrect default in the
[Hy4 Engram gate](../../precision/hy4-flash.md#the-engram-gates-epsilon) made better text score worse
against an earlier base.

## Localize the first difference

| Step | Compare on the same inputs |
| --- | --- |
| Tokenization | Exact IDs, special tokens, segmentation, stop markers and prompt boundary |
| Loaded weights | Selected source rows, strides, transforms and dequantized values |
| Operations | Random and adversarial inputs at real geometry against a double-accumulating CPU reference |
| Layers | First layer, each distinct layer kind and transitions between kinds, including state before and after |
| Full target | Logits, top-k IDs, margins and first greedy mismatch with drafting off |
| Prompt | Sequential decode against whole and chunked prefill at identical absolute positions |
| Generation | Fresh, restored and edited conversations, repeated slots and real tool calls |
| Draft | Independent proposal rows and committed tokens against the target, following [drafting](drafting.md) |

On divergence, feed the same token history to both implementations. Find the first differing layer,
then compare its inputs, scale, reduction, output and state updates. A near tie can explain a token flip.
Report the margin and investigate the underlying logit change. Do not compare subsequent rows after
the two runs consume different tokens.

## Build a reference that covers the workload

Follow [reference generation](../../precision/quality-suite.md#build-a-reference). Check family detection
and token roles in [common.py](../../../tools/quality_suite/common.py) and conversation generation in
[gen.py](../../../tools/quality_suite/gen.py). The current family handlers cover Gemma 4 and Qwen4.
For another family, implement its markup and role masks before generating the suite. Inspect the rendered
IDs and scored spans for a tool turn, reasoning prefix and assistant response. Check that the saved
top-k cut preserves the score within the [bias check](../../precision/quality-suite.md#bias-check).

Use a separate reference for each release whose target weights or semantics differ, even when the
architecture ID is shared. Record the reference checksum, evaluated rows, exclusions and context limit.
[WikiText KLD](../../precision/quality.md#wikitext-kld) can catch early regressions. A smoke slice checks
the pipeline and misses long conversations. For changed numerics follow the full
[quality gate](../../precision/quality-suite.md#gate) and [contribution rules](../../../CONTRIBUTING.md).
If family support or full evidence is missing, report that gap and keep the recommendation pending.

## Choose precision by tensor family

Begin with the highest-fidelity practical configuration for the intended deployment. Quantize once
from floating-point source weights, at conversion or from stored floating-point weights at load.
Keep calibration and evaluation data disjoint. Record calibration sources, sampling, language and
code coverage, expert hit counts and treatment of rarely selected experts.

| Change one factor where practical | Inspect |
| --- | --- |
| Expert format, layer split or calibration | Per-layer sensitivity, routing, quality by category and resident copies |
| Dense or attention projection | Cumulative drift and long-context predictions |
| Router precision | Changed selections and selected weights |
| Embeddings, Engram or PLE | Rare IDs, history boundaries, lookup cost and representation error |
| Output head | Near ties, logit error, traffic and freed space |
| KV storage | Context-dependent error, memory growth and attention time |
| Drafter | Proposal agreement, acceptance, verification cost and space displaced |

Decode never uses W4A4. For new NVFP4 experts compare 16-bit tensor-core tiles with q8_1 at the
actual decode shapes in ABBA order. Use the 16-bit path where at least as fast, as required by
[CONTRIBUTING](../../../CONTRIBUTING.md). Evaluate prompt activation changes separately on long
and short inputs. See [Qwen4 activations](../../precision/qwen4-35b-a3b.md#activations).

For each candidate record file and loaded sizes, GPU and RAM use, residency, paired quality by category,
prefill, decode and acceptance. Isolate arithmetic at fixed placement, then measure normal placement.
If a candidate cannot share the same placement, state the confound. Select the fastest candidate that
preserves quality against the strongest validated option that fits. Keep measured losses opt-in and
publish the cost. See [release decisions](validation.md).
