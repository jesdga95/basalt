<!--
One topic per pull request. State what changed and the evidence for it.
Read CONTRIBUTING.md first; it is the rulebook.
Write "n/a" and the reason for a section this change does not touch.

A community benchmark row is its own kind of pull request: fill "Community benchmark row" and delete the rest.
A code change: delete "Community benchmark row" and fill the rest.
-->

## Community benchmark row

<!-- Only for a run submission. The bench writes the file; do not edit its numbers by hand. -->

- [ ] This PR holds only `docs/community/runs/<slug>/<id>.json`, with no code or doc change

- Model and pack:
- `--submitter` name, as it will appear (one name, no spaces, at most 40 characters):
- Command, with `CUDA_VISIBLE_DEVICES` if you set it:
- File added or updated:
- `python3 tools/check_benchmarks.py --fix docs/community` result:
- GPU power limit in watts, per card, as the row records it:
- This setup already has a run in the folder, so this file replaces it: yes / no

The `community` workflow validates the folder and `community review` merges a row that passes it. No parity, microbench or quality section applies to a row.

## What this changes

<!-- The behaviour before and after. Name the model or the area. -->

## Why

<!-- The bug, the failure or the measurement. Link the issue if there is one. -->

## Change type

- [ ] Kernel or CUDA (needs a parity test and a microbench)
- [ ] Engine code outside the kernels (needs `basalt-bench` before and after)
- [ ] Changed numerics (needs the quality suite and the precision page)
- [ ] Python server, tools or CI (needs tests)
- [ ] Docs only

## Evidence

Fill the rows the change needs. For the rest write "n/a" and why.

| Check | Result |
| --- | --- |
| Parity (new or changed kernel) | max abs and rel error against the kernel it replaces, and against the CPU reference; output unchanged across batch and window width and token position |
| Microbench | µs per call, and GB/s or TFLOP/s against the bytes or FLOPs it moves |
| `basalt-bench` | ms per decode window and passes/s, before and after |
| Quality | greedy identity, or mean KLD, top-1 agreement and PPL ratio with error bars |
| Docs | the `docs/precision/` page updated with fresh numbers, or why none is needed |

## Benchmark conditions

<!-- Only when the PR makes a performance claim. -->

- Candidate revision:
- Baseline revision:
- Command and configuration:
- GPU power limit (W):
- Expert placement, pinned the same in both builds:
- ABBA, four numbers in run order:
- Raw output or durable artifact link:

## Tests run

<!-- The command and its result. If a test is missing, say why. -->

## Not in this PR

<!-- Follow-ups split out of this change, to keep it one topic. -->

## Checklist

- [ ] Commits are `area: what it does`, and each one builds. The branch is rebased on main, so the diff shows only this change.
- [ ] No new flag, or a default that replaces the old path after a measured run on the hardware where it is picked.
- [ ] Shared code stays model-agnostic, and other models keep their output and speed.
- [ ] Docs updated where the change alters behaviour or numbers.
- [ ] No personal names, serving configurations or hardware names in comments, messages or docs.

### New models and significant variants only

Follow [Adding a model](https://github.com/jesdga95/basalt/blob/main/docs/architecture/adding-a-model.md).
Give a result and evidence link or point to the matching row above. Mark missing checks pending
and explain inapplicable rows. For staged work give the milestone and remaining work under Not in this PR.

| Check | Result or artifact |
| --- | --- |
| Checkpoint revision, independent reference and shared assumptions | |
| Architecture reuse and new operations | |
| Pack checksum, conversion and loaded weights | |
| CPU and GPU parity at real shapes | |
| Quality coverage, exclusions and precision page | |
| Worst outliers and long-context behavior | |
| Matched placement ABBA and actual distribution | |
| Automatic placement, memory, prefill and decode | |
| Critical-path breakdown and remaining opportunities | |
| Draft proposals, rollback and identity | |
| Tokenizer, serving, state and optional capabilities | |
| Recommended configuration, alternatives and untested cases | |
