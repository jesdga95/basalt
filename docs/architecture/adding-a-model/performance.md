# Budget and measure the critical path

[Adding a model](../adding-a-model.md) · Next [Precision](precision.md)

Choose the intended deployment and workload in the [assessment](assessment.md). Estimate time per
decode window and per prompt chunk before fixing the weight layout. Measure the same stages as soon as
the first correct target runs. Keep that revision available for comparisons.

## Price the work

Use sustainable bandwidth and arithmetic rates measured for similar sizes, memory locations and types.
Label estimates when measurements are missing. For a stage with independent arithmetic and memory work
the optimistic time in seconds is

```text
memory time   = bytes crossing the memory interface / sustainable bytes per second
compute time  = operations / sustainable operations per second
transfer time = bytes crossing the link / measured link bytes per second
stage bound   = max(memory time, compute time)
```

Draw the dependencies from input readiness to the next token. Add serialized costs, including exposed
transfer time, launches and waits. Count overlapping work once along the longest dependent path.
Concurrent operations can contend for the same bandwidth. Verify overlap in a trace.

| Stage | Count or measure | Design question |
| --- | --- | --- |
| Dense projections and vocabulary head | Matrix bytes including scales, reads per window, rows and FLOPs | Can multiple rows share a weight read? |
| Attention | KV bytes actually visited, index traffic, query groups, context and tile reloads | Can heads share a cache tile without changing the reduction? |
| Routing | Scores, top-k, synchronization and dispatch time | Does a host decision stall the next layer? |
| GPU experts | Distinct experts touched, rows per expert and active weight bytes | Are grouped tiles occupied at real window widths? |
| RAM experts | Host reads, vector throughput, worker waits and result copies | Can CPU work overlap the resident branch? |
| Peer experts | Input and output transfers, link direction and completion waits | Is there enough work to hide transfers? |
| PLE or Engram | Unique rows, locality, latency and cache misses | Can the next prompt chunk's rows be fetched early? |
| Draft and sample | Proposals, acceptance by position, reductions and host waits | How many tokens are emitted for this extra work? |

For example, the [Hy4 head](../../precision/hy4-flash.md#the-output-head) shrank from 742 to 394 MB.
For one full uncached read the estimated saving in milliseconds is `348 / bandwidth_in_decimal_GB_per_s`.
Multiply by actual head reads per window. A shared target and draft head can change that count.
The free space also changed expert residency. Measure both effects separately.

## Design the two workloads

**Decode.** Start at one row and include the window widths the drafter actually produces. Look for
repeated activation quantization across projections, redundant matrix reads, launch gaps and host
round trips. Check pointer stability across graph capture, replay, slot reuse and cache growth.
Verify identical per-token behavior at different row positions before accepting a fusion.

**Prefill.** Test existing matrix products at real widths, alignment and short tails. Check grouping
after routing, cache tile reuse, chunk overlap and peak scratch space while expert slots are lent.
Try one row below, at and above each dispatch boundary. Measure decode again after any prompt change.
A larger workspace can displace experts even if the decode kernel is untouched.

## Diagnose before changing code

Use the [diagnostic flags](../../configuration/diagnostics.md) supported by the selected model and binary.
For example, CLI `--stats` shows host waits. CLI `--stage-timing` requires `--no-capture`.
Serve `--profile` and `--trace-ring` can expose stage times and gaps. Qwen4's `--decode-timing`
is model-specific. Remove profiling and restore normal capture for timing comparisons.

| Observation | Next measurement |
| --- | --- |
| GPU gaps between short kernels | Count launches and locate host waits or device synchronizations |
| Busy memory interface, little arithmetic | Compare effective bytes with the minimum reads and check reloads |
| RAM-heavy decode stalls | Check per-tier hit counts, CPU bandwidth, worker placement and paging |
| Poor peer scaling | Compare exposed link time and barriers with compute saved on the main card |
| Slow short prompts | Separate fixed setup, allocation and underfilled products |
| Slow long prompts | Plot KV traffic, chunk boundaries, growth steps and expert evictions |
| Faster kernel, flat end-to-end result | Multiply the saving by calls per window and inspect overlap |
| Faster windows, fewer tokens per second | Compare accepted drafts, output lengths and emitted tokens per window |

## Optimize one exposed cost at a time

Before tuning, record the user's latency or throughput goal if given, intended fit, workloads and
the comparison that would demonstrate useful progress. Measure the baseline spread. Keep separate
tables for decode windows and prompt chunks, with consistent units and shapes within each.

| Stage | Optimistic time and basis | Measured time | Exposed time | Bottleneck and remaining opportunity |
| --- | --- | --- | --- | --- |
| Dense projections | | | | |
| Attention and KV | | | | |
| Routing and experts by tier | | | | |
| Embedding lookup | | | | |
| Output head and sampling | | | | |
| Drafting | | | | |
| Host waits and launch gaps | | | | |
| End-to-end and unexplained remainder | | | | |

1. Start with a correct target. Match each stage to the [operation inventory](assessment.md#compare-implementations-before-writing-a-kernel).
   Reconcile the non-overlapping exposed times with wall time. Trace any large unexplained remainder.
2. Rank costs by recoverable time on the critical path. For example, halving a fully exposed 2 ms
   stage in a 20 ms window can save 1 ms, or 5% of window time, at unchanged acceptance.
3. Test one justified change against its predecessor. Check parity, applicable quality, matched ABBA,
   memory and normal placement. Record negative results, including shifts in decode cost after prefill work.
4. Keep a change only when the intended benefit survives run variation and the quality and decode
   requirements hold. Revert unsuccessful experiments in your own work and reprofile the winning path.
5. Continue while an actionable change within scope could materially improve the delivered workload.
   For each remaining large gap give a measurement showing the limiting resource, a rejected experiment,
   or a concrete blocker and next test. If a comparable engine is much faster, local improvement alone
   leaves that gap open. Explain it before recommending the configuration.

Stop when the agreed goals are met and remaining plausible gains are bounded by measured limits,
run variation or evidence from rejected alternatives. Without a numeric goal, use those bounds and
the strongest matched comparison. If resources prevent a decision, report the unresolved work.

## Decide whether the change wins

1. Use the [placement controls](validation.md#choose-placement-for-the-question) to isolate numerical
   effects. Keep diagnostic runs separate from representative performance ABBA.
2. Separately test normal automatic placement to see whether saved memory improves the delivered configuration.
3. Where available, compare another engine on the same hardware, checkpoint, precision, context, token IDs,
   output length, power limits, offload and drafting settings. Record engine revisions and quality evidence.
   If settings differ, describe the differences and keep the comparison informational.
4. When no matched engine exists, use the correct Basalt baseline, related operations and measured hardware
   limits. Investigate unexplained gaps. Report the limiting stage and the evidence for that conclusion.

Use the [validation matrix](validation.md) for the release decision. Keep one winning fast path.
A speed claim needs measured end-to-end evidence even when the estimated saving is large.
