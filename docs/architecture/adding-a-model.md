# Adding a model

Before writing a kernel, identify the arithmetic the checkpoint expects, the bytes each token moves
and the hardware the model should fit. Decide how to verify all three. Keep the first correct target
as a baseline so later changes can be measured against it.

Read [CONTRIBUTING](../../CONTRIBUTING.md) for project requirements. The milestones below let a port
land in stages. A working development build can still have open questions about quality or speed.

## Before running the port

Follow the [agent workflow](adding-a-model/agent-workflow.md) to check whether the model driving
the session runs in the cloud or locally. Reserve resources for a local session and continue testing
with the remaining capacity. [Check for existing BF16 weights and a Quality Suite v2 or WikiText
KLD reference](adding-a-model/agent-workflow.md#check-for-a-bf16-pack-and-quality-reference)
before starting integration. If neither the BF16 pack nor the quality reference has been created,
ask whether to create both first and wait for the user's decision. Keep a record of evidence across runs.
Use [troubleshooting](adding-a-model/troubleshooting.md) to isolate failures.

Never infer full support from coherent text, skipped tests, matching partial scores or one timing.
Keep failing paths visible. Preserve the independent reference, test coverage and quality requirements
when optimizing. Report only configurations actually verified.

## Choose the integration path

Compare the upstream forward pass and tensor index with existing implementations. Start at the top
and follow the first matching row. Check the tokenizer, chat protocol, vision and drafter separately.

| What changed? | Start with | Example |
| --- | --- | --- |
| Same backbone and operations, new release | Extend conversion and registry matching, isolate variant behavior | [Hy4.1-flash](adding-a-model/examples.md#hy41-flash-extended-an-existing-release-family) |
| Different dimensions or layer schedule using existing operations | Read geometry from metadata, validate both shapes | [Qwen4](adding-a-model/examples.md#qwen4-35b-a3b-generalized-an-existing-architecture) |
| Existing shared stack fits | Supply geometry, weights and model-specific behavior | [Qwen3.5 dense](../../src/models/qwen35) |
| New mathematics or execution requirements | Add an adapter and implement missing operations using shared infrastructure | [Hy4-flash](adding-a-model/examples.md#hy4-flash-added-a-new-architecture) |

## Work from checkpoint to recommendation

| Milestone | Evidence before moving on |
| --- | --- |
| 1. [Assess the architecture](adding-a-model/assessment.md) | Pin source revisions, map operations to shared components and estimate fit |
| 2. [Budget performance](adding-a-model/performance.md) | Predict the limiting stage for decode and prefill, and choose a measurement for each |
| 3. [Establish precision](adding-a-model/precision.md) | Check upstream semantics, token IDs, intermediate rows and independent BF16 reference |
| 4. [Convert the pack](adding-a-model/conversion.md) | Validate synthetic inputs, real weights, registry identity and a target-only load where supported |
| 5. [Execute the target](adding-a-model/execution.md) | Reconcile allocations, verify kernel parity, compare logits and confirm chunked prompt behavior |
| 6. [Optimize and compare](adding-a-model/performance.md#decide-whether-the-change-wins) | Save a correct baseline, measure the critical path and [compare pack precision](adding-a-model/precision.md#choose-precision-by-tensor-family) |
| 7. [Verify drafting](adding-a-model/drafting.md) when supported | Check proposals, rollback, committed tokens and the end-to-end gain at matched placement |
| 8. [Exercise serving](adding-a-model/serving.md) | Check protocol, tools, conversation isolation, restoration and applicable modalities |
| 9. [Validate the release](adding-a-model/validation.md) | Show full applicable quality evidence, representative hardware results and the reason for each recommendation |

## Integration checklist

- [ ] For a new architecture, register the adapter, guard model-specific build targets and check
      [selected builds](../building.md#building-only-some-models). Reuse existing registration for another release of the same architecture.
- [ ] Check the [integration matrix](adding-a-model/conversion.md#integration-matrix), conversion,
      flags, fixtures and the server's dialect selection. Check both old and new releases.
- [ ] Account for [KV and startup memory](adding-a-model/execution.md#the-kv-floor). For supported modes
      check [batching](batching.md#adding-batching-to-a-model), [continuous batching](continuous.md#porting-a-model)
      and [multiple GPUs](multi-gpu.md#adding-a-mode-to-a-model).
- [ ] Prove correctness and performance separately. Use fixed placement to isolate a change and automatic
      placement to measure what users get. Report the configurations that remain untested.
- [ ] Update the model guide, pack specification, precision page and [model catalog](../models/models.json).
      Link evidence in the [PR template](../../.github/PULL_REQUEST_TEMPLATE.md). For staged work, name
      the completed milestone and remaining checks.

Recommend the highest-fidelity practical configuration for the intended hardware. Prefer speed among
candidates that meet the [quality gate](../precision/quality-suite.md#gate). Keep measured quality
costs explicit and opt-in. The [three worked examples](adding-a-model/examples.md) show why a promising
kernel measurement, a single quality metric or a successful first conversation can each miss a problem.
