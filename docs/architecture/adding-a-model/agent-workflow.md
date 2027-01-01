# Running a model port as an agent

[Adding a model](../adding-a-model.md) · [Troubleshooting](troubleshooting.md)

Start with the user's intended checkpoint, deployment and deliverable. Read the project instructions
and [contribution rules](../../../CONTRIBUTING.md). Check the branch, worktree, existing implementations,
open issues and PRs before proposing overlapping work. Preserve unrelated edits.

## Before heavy runs

Inspect active GPU processes, inference services and other users' work. Check whether a local model
serves this session. Record free and total VRAM per card, power limits, available host RAM and free
space on each relevant volume. Include checkpoint shards, conversion intermediates, final packs,
reference rows and logs in the peak disk estimate. Check existing paths before writing.

If the choice is still open, ask once before a heavy build, conversion or hardware run.

> Is a cloud model available for this coding session so we can dedicate local resources to the model
> tests? We can also continue locally and work around active workloads.

- If the user chooses cloud, confirm the session has moved before depending on freed resources.
  Recheck usage. A cloud session alone does not stop a local server or authorize uploading data.
- If the user declines, has no cloud option or has not replied, continue locally within available
  resources. Work on source, fixtures and CPU tests while a GPU is occupied. Record contention and
  defer measurements that require isolation. A smaller run establishes only what it exercised.
- Preserve active services, files and power settings. Get explicit authorization before disrupting
  a workload, changing power limits or replacing existing artifacts. Do not terminate the service
  carrying the current session. State exactly what resource is constrained and what can still run.

## Keep a handoff record

Use the conversation or an existing benchmark workspace outside the tracked tree. Update after each
milestone, failed experiment or change of baseline. Keep one row per configuration when results differ.

| Area | Status | Revision and evidence | Remaining work |
| --- | --- | --- | --- |
| Architecture and reuse | Pending | | |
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
