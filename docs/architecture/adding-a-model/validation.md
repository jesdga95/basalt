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

For example, on a pack with room for an 8K prompt and its continuation, start from the repository
root with a fresh log directory for each invocation. Replace the pack and reference paths.

```sh
bin/basalt-bench --model PACK.basalt -p 8192 -t conv,struct,prose --seed 1 --logs run-default
bin/basalt-bench --model PACK.basalt --quality ref.safetensors --smoke --logs run-smoke
```

These are initial checks. Configure the target-only control, context and placement for the chosen
model before comparing builds. For the full evaluation use the
[quality suite](../../precision/quality-suite.md#score-a-basalt-pack) without `--smoke`.
Set the context high enough to include the intended long conversations in both runs. Verify actual
row counts and exclusions. For row files produced by `basalt_score.py`, compare candidate A with
baseline B on the same reference and positions.

```sh
python3 tools/quality_suite/score.py ref.safetensors --basalt A/conv_*.txt --basalt2 B/conv_*.txt
```

The [paired result](../../precision/quality-suite.md#paired-ab) reports A minus B. Lower KLD and
higher top-1 are better. Report PPL ratio as well. For a bitwise-neutral change check
[greedy identity](../../precision/quality.md#greedy-identity) and applicable frozen hashes.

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
| Pressure | Last fitting allocation, clean refusal, reclamation and successful next request |

Record applicability and missing coverage. For changed shared paths repeat affected checks on existing
models. Confirm that the measured path ran, especially for threshold-dependent optimizations.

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
