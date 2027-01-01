# Three ways to add a model

[Adding a model](../adding-a-model.md)

These are historical comparisons under different conditions. Use them to choose experiments.
The numbers do not set thresholds for a new port.

## Hy4-flash added a new architecture

The [model guide](../../models/hy4-flash.md) and [pack specification](../../model-file/hy4-flash.md)
cover absorbed MLA, indexing, Engram and vision. The first
[kernel parity work](https://github.com/jesdga95/basalt/commit/0cc0802e62) preceded the
[adapter and token forward](https://github.com/jesdga95/basalt/commit/183b8aec69).
Private CPU experts gave way to [the shared tier](https://github.com/jesdga95/basalt/commit/290f860d45).
Map independent operations to shared code during [assessment](assessment.md).

- **Reference semantics.** The [Engram gate](../../precision/hy4-flash.md#the-engram-gates-epsilon)
  used an epsilon large enough to swamp small keys. With the old BF16-epsilon base, switching to FP32
  epsilon made KLD worse while improving perplexity. A harness of generated text went from three or
  four stray answers in 48 to zero. Test small keys and free generation before trusting a reference.
- **Bandwidth and fit.** The [Q8_0 head](../../precision/hy4-flash.md#the-output-head) saved about
  348 MB and raised automatic residency from 133 to 137 copies per layer on the measured card.
  At 130 fixed copies the 50-chunk mean KLD changed by 0.00001. Compare like placements first.
- **Reuse inside a kernel.** [Sharing prompt attention tiles across heads](https://github.com/jesdga95/basalt/commit/fc3188e808)
  reduced repeated loads while retaining summation order. The commit reports smaller improvements
  across the whole 16K prompt than in the kernel. Measure both.
- **Persistent state.** [Conversation checkpoints](https://github.com/jesdga95/basalt/commit/29c5e7b299)
  separated running rings and indexer rows from parked latent rows and pooled keys. Classify buffers
  before testing slot reuse. Validate the [vision path](../../../src/models/hy4flash/vision_test.cpp)
  and [DFly2 block](../../../src/models/hy4flash/dfly_parity.cpp) independently.

## Hy4.1-flash extended an existing release family

[The port](https://github.com/jesdga95/basalt/pull/4492) reused the Hy4 backbone. The
[registry](../../../src/models/registry_table.cpp) checks logit correction rank before falling back
to Hy4. Test the shared shape with and without the extra discriminator.

- **Conversion.** [Direct BF16 conversion](../../models/hy41-flash.md#convert-from-bf16) can make
  a target-only pack. Verify fused experts, Engram tables and optional sections independently.
  Build a separate BF16 reference for this release.
- **Pack selection.** In the [100-chunk comparison](../../precision/hy41-flash.md#against-the-bf16-reference)
  the standard 17 Q6_K and 24 Q5_K layers changed top-1 by −0.07 ± 0.18 percentage points relative
  to all Q6_K, yet increased mean KLD by 0.00999 ± 0.00437. The all-Q6_K run used an earlier
  engine, placement varied and only one Q6_K/Q5_K split was tested. Repeat controlled comparisons
  before attributing a difference to layer selection.
- **Draft verification.** DFly2.1 changed correction and block semantics. Use
  [real-weight validation](../../../src/models/hy4flash/dfly_real.cpp) before measuring acceptance.
  In the [long-context checks](../../precision/hy41-flash.md#checking-dfly21-at-long-context),
  changing NVFP4 residency from 5,289 to 5,699 copies changed a greedy pick at row 10 with drafting
  disabled in both runs. Match placement before diagnosing a draft error.

## Qwen4-35B-A3B generalized an existing architecture

[Initial preparation](https://github.com/jesdga95/basalt/pull/1242) reused Flash-Next readers.
[Pack-derived geometry](https://github.com/jesdga95/basalt/commit/6027e546df) moved assumptions
about routing, GDN and PLE into metadata. Check the earlier shape as well as the new one. Follow
[checkpoint and GGUF routes](../../model-file/qwen4-35b-a3b.md) through the loader. Verify the
[Qwen4 encoder](../../../serve/tests/test_qwen4_encoder.py) even when adapter selection succeeds.

- **Calibration.** In the [expert rounding study](../../precision/qwen4-35b-a3b.md#expert-rounding)
  mean KLD fell from 0.1191 to 0.0966 over 139,711 assistant rows. The endpoints changed expert
  rounding and n-gram format. Compare intermediate rows to isolate each factor. Calibration sources
  were separate from the evaluation conversations.
- **Different workloads.** In the [activation study](../../precision/qwen4-35b-a3b.md#activations)
  W4A4 decode raised KLD from 0.0718 to 0.1074. Prompt FP4 products showed little measurable cost
  on short kinds but long prompt KLD was 0.0611 against 0.0537 with 16-bit activations.
  Test long inputs that actually trigger the optimized path.
- **Path coverage.** The [checkpoint study](../../precision/qwen4-35b-a3b.md#checkpoints-inside-a-message---prompt-cache-every)
  primed each prompt with a regular request before scoring a resume. A fresh quality request alone
  would miss that path. Apply the same principle to draft, peer and batched execution.
