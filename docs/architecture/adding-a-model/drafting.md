# Verify a speculative decoder

[Adding a model](../adding-a-model.md) · Next [Serving](serving.md)

Begin with the validated target running alone. A target can score well while a broken drafter
proposes unusable tokens. A verifier can also accept the right tokens and leave the wrong state.

## Trace one block

1. Check the optional shard, tensor names, shapes, quantization and metadata. Identify shared and
   independent embeddings and output heads. Account for converted weights, graph buffers, temporary
   logits, proposal rows and the drafter's KV in the [memory plan](execution.md#allocate-by-lifetime).
2. Identify the anchor, absolute position, target layer taps, saved selections and draft vocabulary.
   Test mapping both ways, including invalid entries and special tokens. See the
   [Qwen4 DFlash 2 vocabulary tests](../../../tests/models/qwen4exp/dflash2_vocab_test.cpp).
3. Write down which rows run together and which depend on the last proposed token. Capture values
   before and after correction, confidence decisions and the reason each block stopped.
4. Verify proposals against the target. Track accepted rows, replacement or bonus token, committed
   length, history, penalties, cache and recurrent state. Discard rejected work before the next window.
   Test cancellation, EOS and the final partial block with little context remaining.

Hy4 [DFly2](../../../src/models/hy4flash/dfly.hpp) applies hidden correction. Hy4.1
[DFly2.1](../../models/hy41-flash.md#drafting) corrects logits. A full eight-row verification window
has an anchor and up to seven proposals. Batched base logits still require sequential correction when
later picks depend on earlier ones. Check the released variant before inheriting the parent's defaults.

## Test three independent properties

**Proposal parity.** Use nonzero synthetic inputs and actual weights. Compare hidden rows, scores,
confidence and greedy proposals for every supported width. On a mismatch replay with reference token
history to separate the first local difference from propagated errors. Compare the packed section with
the source shard and check the actual loaded form. See [synthetic parity](../../../src/models/hy4flash/dfly_parity.cpp),
[real-weight checks](../../../src/models/hy4flash/dfly_real.cpp) and [Qwen4 MTP](../../../tests/models/qwen4exp/dmtp_parity_test.py).

**Verification and rollback.** Exercise full acceptance, first rejection, middle rejection, last
rejection and early confidence exit. Continue generation after each case and compare against a fresh
target run on the committed prefix. Where supported, [diagnostics](../../configuration/diagnostics.md)
include `--spec-oracle` for a known continuation and `--spec-corrupt` for forced errors.
For sampling, verify the intended target distribution and constraints separately from greedy identity.

**End-to-end identity.** Follow the [Hy4.1 long-context procedure](../../precision/hy41-flash.md#checking-dfly21-at-long-context).
Use the same pack, prompt IDs, context, KV and greedy settings. Disable suffix lookup to isolate the
drafter. Choose a placement that fits with it loaded. Apply the
[architecture-specific controls](validation.md#choose-placement-for-the-question) and compare actual
expert distribution in both logs. Compare the complete emitted token sequences with drafting off and on. Confirm
that verification windows really ran. The CLI's `--diag-logits` forces single-row execution and would
invalidate this comparison. Repeat at short and long contexts and after a restore.

## Decide whether drafting helps

Use the same [benchmark conditions](validation.md) for target-only and drafted runs. Then measure
the delivered defaults, including any prompt lookup and displacement of resident experts.
For each workload report window time, passes/s, proposals and acceptance by position, and

```text
tokens per window = total emitted tokens / completed verification windows
generation tok/s  = total emitted tokens / generation seconds
```

Count windows that produced no accepted proposals. Distinguish lookup hits from drafter launches
with serve `--draft-log` where supported. Inspect a separate diagnostic run. A higher acceptance
rate can still cost time if extra head reads or wider verification outweigh the tokens saved.
