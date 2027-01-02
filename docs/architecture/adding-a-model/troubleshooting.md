# Diagnose a model port

[Adding a model](../adding-a-model.md) · [Agent workflow](agent-workflow.md)

## Find the first divergence

1. Preserve the failing input IDs, configuration, placement, revision, pack and reference hashes.
   Reproduce the smallest failing prefix in a fresh session. Keep the original failure for regression.
2. Feed identical history to the reference and candidate. Record the first differing position, logits,
   top candidates and margin. After a token mismatch teacher-force the same continuation on both sides.
3. Compare embedding rows, layer inputs and residual outputs in order. At the first differing layer,
   inspect normalization, position transforms, attention, selected experts and weights, activation
   and state writes. Check source rows against the device layout before blaming arithmetic.
4. Isolate one factor at a time. Compare sequential and chunked execution, then restore each feature
   needed to reproduce the failure. Verify that diagnostics still exercise the failing path.
5. Add a regression case, rerun it with the original settings and check adjacent shapes and existing
   models sharing the change. Record failed hypotheses and remaining differences.

## Choose the next experiment

| Symptom | Isolate first |
| --- | --- |
| Wrong first token | Diff rendered bytes and IDs, embedding rows, tied head and vocabulary map |
| First token correct, next wrong | Compare absolute positions, masks and the first KV write and read |
| Divergence after several tokens | Inspect convolution history, recurrent updates, ring wrap and cache indexing |
| Long prompts only | Check actual length, RoPE scaling, sparse selection and chunk boundaries |
| Drafting only | Match placement, replay reference proposals and inspect the first rejected row and next state |
| Second conversation only | Compare fresh and reused slots, position-zero resets, saved cells and host head |
| Multiple cards only | Check ownership, device selection, transfers, waits and reduction order against one card |
| Good KLD but malformed text | Inspect reference semantics, tokenizer segmentation, stop IDs and streaming parsing |
| Good mean with extreme outliers | Replay worst rows, inspect rare experts and change one layer's precision at a time |
| Good short quality, poor long quality | Hold KV fixed while varying prompt precision, then reverse the experiment |
| Concurrent or cancelled requests only | Vary row order, inspect scratch ownership, cache loans and the first reused slot |
| Repeated tools fail | Compare the serialized prior call and tool result with a fresh upstream rendering |

## Separate speed and capacity failures

| Observation | Discriminating check |
| --- | --- |
| First run works, later loads fail | Compare live allocations, pinned pages and worker counts after each teardown |
| Throughput decays during generation | Plot window time, acceptance, KV growth, expert residency and host paging against position |
| Fast prefill, poor interactive latency | Measure decode gaps while another slot reads a long prompt and returns borrowed space |
| Near-capacity refusal or unexpected spill | Reconcile per-allocation rounding, transient overlap and host mappings with the plan |
| Faster kernel, slower release | Compare call counts, exposed time, workspace displacement and actual generated lengths |

Continue with the [performance loop](performance.md#optimize-one-exposed-cost-at-a-time).
If the cause remains unresolved, record the smallest reproducer, affected configurations and missing
evidence. Keep the affected recommendation pending.
