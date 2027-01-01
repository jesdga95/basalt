# Validate a release configuration

[Adding a model](../adding-a-model.md) · [Worked examples](examples.md)

Pick a representative Blackwell card with RAM as needed. Include the main additional placement when
relevant. Name the exact pack, deployment and workload being recommended. Keep unsupported or untested
combinations visible. Follow [CONTRIBUTING](../../../CONTRIBUTING.md#what-every-change-must-include)
for each change, including intermediate PRs.

## Establish comparisons

| Baseline | What it answers |
| --- | --- |
| Independent BF16 reference for this release | How faithfully does the target reproduce the checkpoint? |
| First correct Basalt revision, then the previous build for regressions | What did the implementation change? |
| Matched external engine where available | How competitive is the delivered configuration at comparable quality? |

For the first port record why no previous Basalt build exists. Save the first correct target before
optimizing. Do not attribute an improvement to code when the checkpoint, prompt or quant also changed.

## Prepare inputs and runs

Use the release's tokenizer. Put architecture-specific IDs under `data/bench/<arch>`. The
[fixture resolver](../../../src/program/engine_session.cpp) falls back to the parent directory
when an architecture directory is absent. For a different tokenizer sharing an architecture use
`--fixtures` to select verified IDs. Decode fixtures each hold one prompt ending at the generation
header. Check `python3 -m unittest tools.test_bench_fixtures` and compare the IDs with upstream.

For prefill supply three lines of comma-separated IDs in `prefill.ids` for the prefix, body and suffix.
Optional `decode-prefix.ids` identifies the common prefix before concurrent decode varies the content.
Without it, concurrent clients can send identical prompts. Check that a concurrency test exercises
the intended mix of independent and shared prefixes.

`-p` is a nominal depth. The [benchmark scales the body](../../../src/program/bench_main.cpp)
and [adds four nonce IDs](../../../src/program/bench_sessions.cpp) to avoid a prefix hit.

```text
actual tokens = prefix + 4 + max(1, round(body × depth / 16384)) + suffix
```

Lengths are token counts, with positive half ties rounded up. For example, the Hy4 fixture with
19 prefix, 14,115 body and 17 suffix IDs produces 7,098 tokens at `-p 8192`. Record actual prompt,
read and reused token counts from the result. For exact boundary tests use explicit token sequences
and confirm the dispatch. For external comparisons match the actual input IDs and lengths.

For initial checks start from the repository root with a fresh log directory for each invocation.
Replace pack and reference paths and ensure room for the actual prompt and continuation.

```sh
bin/basalt-bench --model PACK.basalt -p 8192 -t conv,struct,prose --seed 1 --logs run-default
bin/basalt-bench --model PACK.basalt --quality ref.safetensors --smoke --logs run-smoke
```

Configure target-only execution, context and placement explicitly before comparing builds.

## Verify quality coverage

Removing `--smoke` alone can still omit long conversations. Both collectors default to 5,120 tokens.
For the [native suite](../../precision/quality-suite.md#score-a-basalt-pack), set `--quality-max-context`
to cover the reference and check any engine `--max-context` override. For
[basalt_score.py](../../../tools/quality_suite/basalt_score.py), set `--max-context` directly.
Use a reference appropriate to the supported context. Declare the evaluation set before running.

| Coverage check | Record for A and B separately |
| --- | --- |
| Conversations | Reference total and expected IDs, evaluated IDs, excluded count and reasons |
| Assistant positions | Expected and scored rows after role selection, including category totals |
| Context | Requested and effective limits, longest prompt and count actually exercising the long path |
| Truncation | Missing reference IDs in the candidate top-k, how scores are bounded and whether that matters |
| Perplexity | Count of target tokens outside stored top-k excluded from PPL and effect on interpretation |

Use a **unique, empty output directory for each collection**, including retries. The Python collector
replaces `rows.txt` but can leave old `conv_*.txt` files. Save engine revision and executable checksum,
pack and reference checksums, full command, expected IDs and actual output IDs with each run.
Require successful completion and verify file membership and row coverage before expanding a wildcard.
Discard interrupted or contaminated runs from release evidence. Recollect in a new directory.

Label incomplete coverage **partial** even if both sides match. The [paired scorer](../../../tools/quality_suite/score.py)
can compare two identical subsets. A successful comparison does not prove full reference coverage.
For fresh row files from the Python collector, compare candidate A against baseline B as follows.

```sh
python3 tools/quality_suite/score.py ref.safetensors --basalt A/conv_*.txt --basalt2 B/conv_*.txt
```

The [paired result](../../precision/quality-suite.md#paired-ab) reports A minus B. Lower KLD and
higher top-1 are better. The paired output covers KLD and top-1. Score each side separately for its
PPL ratio and uncertainty. For a bitwise-neutral change check
[greedy identity](../../precision/quality.md#greedy-identity) and applicable frozen hashes.

## Choose placement for the question

Read [placement](../../configuration/placement.md) and the adapter's supported flags before running.
For dense models without tiers record device placement and cache settings instead.

| Question | Controls and evidence |
| --- | --- |
| Numerical isolation | Match expert IDs by layer and tier, execution device and arithmetic. Check initial placement and changes during the run |
| Greedy identity | Use architecture-specific controls below, fixed input and greedy settings. Confirm the same execution path except for the factor being tested |
| Performance ABBA | Pin comparable production capacity and placement, keep normal execution enabled and verify actual distribution. Separate diagnostic timing |
| User-facing speed | Run normal defaults without diagnostic freezes. Record promotions, spill and actual placement |
| Memory optimization | At fixed placement isolate arithmetic. Then show how automatic placement changes copies, hit rates and end-to-end cost |

- On supported shared tiers, `--diag-tier-vram` and `--diag-tier-ram` control per-layer capacity.
  `--diag-tier-frozen` suppresses bus fetches and promotions. Initial fills can still differ, some
  growth paths can refuse and missed experts may run on a different processor.
- Qwen4 and Flash-Next reject those diagnostics. `--expert-cache` sets a total, not a distribution.
  For isolation use `--adapt-swaps 0` and, for an adaptive peer, `--peer-adapt-swaps 0`.
  Inspect actual maps or logs. Equal counts alone cannot prove identical expert sets.
- Neither `--reproducible` nor a frozen tier represents normal user-facing timing. If full placement
  cannot be verified or matched, label the comparison confounded and state the difference. Do not
  attribute it solely to the kernel or drafter.

## Exercise the paths that can change the answer

| Scenario | Evidence |
| --- | --- |
| One card, target only | Logit and token checks, ms/window, passes/s, peak GPU and RAM use |
| Normal automatic placement | Actual residency, spill, time to first token and delivered throughput |
| Short, medium and long prompts | Setup time, prompt tok/s, decode after prefill, retrieval and quality by length |
| Dispatch boundaries | One below, at and above chunk, window and sparse-selection transitions, including final tails |
| Conversation, structured output and prose | Emitted count, generation tok/s, window timings and acceptance by fixture |
| Code, multilingual, reasoning and tools | Per-category quality and free generation, including valid structured output |
| Drafting | [Proposal parity, rollback and matched greedy output](drafting.md) |
| Conversations | Fresh, cached, edited, parked, resumed and reused slots against isolated runs |
| Batching | Unequal lengths, different row positions, concurrent isolation, latency and aggregate throughput |
| Additional placement | [GPU conformance](../multi-gpu.md#conformance), quality and exposed transfer time |
| Images and video | Preprocessing, embeddings, positions and response checks |
| Pressure | Near-capacity VRAM, realistic RAM pressure, paging, last fitting allocation, clean refusal and successful next request |
| Startup and teardown | Repeat cold starts and load/unload cycles. Compare startup time, memory and resource recovery |
| Sustained generation | Run a realistic extended workload. Compare early and late speed, memory, acceptance and output integrity |
| Exact context limit | Exercise the last valid position, a partial verification window and the first invalid request |
| Mixed traffic | Measure interactive latency and decode gaps during concurrent prefill. Cancel a request and reuse its slot |
| Batching determinism | Reorder identical rows and change batch width. Check each committed continuation at controlled placement |
| Repeated tools and rare text | Replay multi-turn calls, Unicode boundaries and multilingual IDs through streaming and non-streaming paths |
| Invalid inputs | Reject damaged, truncated and incompatible packs before serving. Confirm clean subsequent startup |
| Shared changes | Repeat affected parity, quality and performance checks on older supported geometries |

Record applicability, workload duration, actual repetitions and missing coverage. Confirm that the
measured path ran, especially for threshold-dependent optimizations. Use [troubleshooting](troubleshooting.md)
to reproduce outliers before averaging them away.

## Record evidence reviewers can reproduce

- Identify candidate and baseline revisions, pack checksum, converter settings, reference checksum,
  corpus, tokenizer, command, configuration and raw output or durable artifact link.
- Record GPU models and power limits per card, CPU, RAM, KV type, slots, prompt and output lengths,
  generation settings, drafter and suffix lookup. Record actual per-layer placement and promotions.
- For performance claims run cold first measurements in the same session in A, B, B, A order.
  Preserve benchmark warm-up and fixture order. Pin the same expert placement and report all four
  measurements per workload. Keep profiling separate. Report automatic placement in a separate series.
- Check timing spread, actual generated lengths, acceptance and reciprocal consistency of passes/s
  and ms/window over the same interval. Investigate implausible bandwidth or a placement change.
  Repeat inconclusive comparisons before claiming a win. Keep disk-spill results separate.
- For changed numerics publish full assistant-row mean KLD, top-1 and PPL ratio with uncertainty,
  paired differences, per-category results and outliers. Update the model's precision page.

## Decide what to recommend

Resolve reference, correctness and state failures first. Compare practical packs at the intended
fit using [precision selection](precision.md#choose-precision-by-tensor-family). A default must keep
mean KLD and top-1 the same or better within the suite's paired error bars. Investigate category
regressions, especially long prompts, even when the overall average looks stable.

Choose speed among qualifying configurations. Explain the limiting stage, remaining gaps against
[hardware and comparable engines](performance.md), and why alternatives lost. Document measured
lossy choices as opt-in. If evidence is incomplete, identify the achieved milestone and pending
checks in the PR. Recommend only the configurations substantiated by the results.
