# Running a model port as an agent

[Adding a model](../adding-a-model.md) · [Troubleshooting](troubleshooting.md)

Start with the user's intended checkpoint, deployment and deliverable. Read the project instructions
and [contribution rules](../../../CONTRIBUTING.md). Check the branch, worktree, existing implementations,
open issues and PRs before proposing overlapping work. Preserve unrelated edits.

## Before heavy runs

Inspect active GPU processes, inference services and other users' work.
Record free and total VRAM per card, power limits, available host RAM and free
space on each relevant volume. Include checkpoint shards, conversion intermediates, final packs,
reference rows and logs in the peak disk estimate. Check existing paths before writing.

If you don't already know where the model driving this workflow runs, ask once before a heavy
build, conversion or hardware run.

> Is a cloud model driving this workflow so we can dedicate all available local resources to
> testing the new model?

- If a cloud model drives the workflow, use all available local CPU, RAM and GPU capacity for
  testing after accounting for other active workloads.
- If a local model drives the workflow or the answer is unclear, reserve enough CPU, RAM and VRAM
  to keep the session running. Continue with the remaining resources without requiring a switch.
  Work on source, fixtures and CPU tests while a GPU is occupied. Record contention and
  defer measurements that require isolation. A smaller run establishes only what it exercised.
- Preserve active services, files and power settings. Get explicit authorization before disrupting
  a workload, changing power limits or replacing existing artifacts. Do not terminate the service
  carrying the current session. State exactly what resource is constrained and what can still run.

## Check for a BF16 pack and quality reference

Before starting a conversion or generating reference data, check existing artifacts and the model's
precision page. Ask the user about anything still unknown.

> Has a BF16 pack already been created for this exact model release, or is the original BF16
> checkpoint available? Has anyone used it to generate a Quality Suite v2 reference or a WikiText
> KLD base? If so, where are the weights and reference files?

Track the weights and the generated reference separately. Verify the model revision, tokenizer,
generation settings and recorded checksums before reusing a reference.

- [Quality Suite v2](../../precision/quality-suite.md#build-a-reference) uses the original BF16
  checkpoint with vLLM to generate a `.safetensors` reference. It does not require a BF16 GGUF.
- [WikiText KLD](../../precision/quality.md#reproduce-the-reference) typically uses a BF16 GGUF
  with `llama-perplexity` to generate a `.kld` base.

Reuse a verified reference even if the original weights are no longer local. If only the weights
exist, follow the applicable generation procedure. If neither is available, continue independent
work and record the missing inputs. A reference file alone does not establish that the candidate
was scored. Record the [quality checks](precision.md#build-a-reference-that-covers-the-workload)
actually run and any remaining coverage gaps.

## Keep a handoff record

Use the conversation or an existing benchmark workspace outside the tracked tree. Update after each
milestone, failed experiment or change of baseline. Keep one row per configuration when results differ.

| Area | Status | Revision and evidence | Remaining work |
| --- | --- | --- | --- |
| Architecture and reuse | Pending | | |
| BF16 weights and quality reference | Pending | | |
| Conversion and loaded weights | Pending | | |
| Kernel parity | Pending | | |
| Target inference | Pending | | |
| Precision and pack choice | Pending | | |
| Performance | Pending | | |
| Drafting | Pending | | |
| Serving and state | Pending | | |
| Long context | Pending | | |
| Multi-GPU | Pending | | |

Use **Pending** before work, **Implemented** for code alone, **Tested** once a run has results and
**Verified** only after checking expected behavior and evidence. Use **Blocked** with the failing
dependency and recovery step, or **Not applicable** with a reason. Missing hardware is a coverage gap.
Record failures even when a later attempt succeeds.

On resume, compare the current revision, binary, pack, reference and configuration with the record.
Revalidate affected results after changes. Record commands and counts of collected, passed, failed and
skipped tests, including skip reasons. A zero exit with no tests collected proves nothing about a port.

## Reject shortcuts

- Keep failed cases reproducible. Never hide a failure by disabling a capability, relaxing tolerances,
  changing the reference to favor the candidate or silently narrowing the workload. Justify any corrected
  reference or numerical bound independently and rerun affected comparisons.
- Coherent output, synthetic parity and smoke scores each cover only part of correctness. Use
  [independent references](precision.md) and [verify coverage](validation.md#verify-quality-coverage).
- Separate code, pack, placement and hardware changes. Never attribute a combined result to one of them.
  A single timing or tok/s alone cannot establish a win. Keep lossy settings opt-in.
- Report the strongest claim the evidence supports. Identify skipped configurations, remaining
  performance opportunities and the next experiment. A staged contribution can leave work open.
- Keep artifacts local unless the user authorizes publication. Do not push branches, open PRs,
  upload packs or share logs without authorization. Review logs for sensitive content before sharing.
