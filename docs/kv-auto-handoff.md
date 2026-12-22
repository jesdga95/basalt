# KV pool auto — handoff for reviewers

State: 22 December 2026. Two local worktrees carry this work; neither is
pushed. The main worktree at `basalt-opt-nano-nvfp4-fp4prompt` belongs to
parallel NVFP4 work and is not touched by these branches.

| Worktree | Branch | Base | Builds |
| --- | --- | --- | --- |
| `/srv/community-repos/basalt-kv-candidate-ae6a14cd8` | `wip/kvpool-fixes` (tip `b04a40b9c`) | `ae6a14cd8` (Mistral5 KV pool growth, itself on the local NVFP4 line) | `museglimmer;mistral5` |
| `/srv/community-repos/basalt-qwen4-kvauto` | `wip/qwen4-kv-pool-auto` (tip `aa571c949`) | upstream `main` `e08642ebe` | `qwen4exp` |

## What the work does

- Mistral5: the default elastic pool budget grows from one conversation to
  every slot's context (pages still backed on demand, expert lending
  arbitrates), so the default mode no longer parks conversations while
  VRAM sits free. `--kv-pool full|N` remains an explicit held floor.
- `--kv-pool auto` everywhere: `auto` parses as its own value
  (`kKvFloorAuto`). On the shared request it is elastic `on`. Qwen4 reads
  the options directly and, in the plan, keeps the context exact while
  every expert stays resident beside it; under that pressure it streams
  with a working set sized from what is left once the experts are
  resident (clamped to [20480, context] cells). `auto` holds no floor on
  any path (`kv_floor_held`).
- Review fixes on the Mistral5 line: reject `context_length <= 0` packs,
  count only fresh KV pages against the expert tier (`floor_covers`),
  refused plans count no host/peer experts, no-VMM sizing counts one
  whole context per slot.

## Commits to review

Mistral5 (`wip/kvpool-fixes`, oldest first): `1a02e3f9c` pack context
check, `9130c21f8` fresh-page tier accounting, `24a6cd399` refused-plan
accounting, `c9f61fdb4` no-VMM pool sizing, `cc3d24d8a` `auto` parse,
`b04a40b9c` `kv_floor_held` + serve parser.

Qwen4 (`wip/qwen4-kv-pool-auto`): `dc7eb773b` `auto` as a value,
`bd56eba4c` plan-side working-set sizing, `aa571c949` auto holds no floor.

## Measured evidence (raw artifacts stay outside the repos)

- RTX PRO 6000 ABBA, binary `c9f61fdb4`, 10 sessions x 262144, 360 s/arm:
  `on` now has zero pool-short/idle-spill/no-room/wait/preempt events
  (was 90/105/27/33/8 under the one-context cap) and matches `full`
  TTFT within ~4-7%. `/srv/llm-cache/logs/mistral5-kvauto-abba-20261222/`
  (the first attempt that used a resolved Python symlink is kept as
  `mistral5-kvauto-abba-20261222-failed-resolve/`). The two later core
  commits (`cc3d24d8a`, `b04a40b9c`) do not change Mistral5 `on`/`full`
  behaviour: `auto` parses, the shared request maps it to `on`, and no
  Mistral5 sizing site consumes `kv_floor_held` differently.
- RTX PRO 4000 ABBA, ctx 65536: `on` beats `full` by ~23% matched TTFT
  (the floor evicts expert homes 103 -> 50/layer); zero pool-short in
  both modes. `/srv/llm-cache/logs/mistral5-kvfloor-abba-rtx4000-20261222/`
- Qwen4 `--gpu-plan`, ctx 262144 int8, 1 slot: exact KV 3095.2 MiB.
  `auto` on the RTX PRO 4000 picks the 20480-cell streamed minimum
  (664.9 MiB, expert homes 5407 -> 6845); on the RTX PRO 6000 it stays
  exact (10240/10240 experts). Live serve smoke on the RTX PRO 4000 with
  `--kv-pool auto` loads and answers (serve currently runs auto as
  elastic exact; see open items).
- Design record: `/srv/llm-cache/logs/basinkv-qwen4-spike-20261222/DESIGN.md`,
  `/srv/llm-cache/logs/kvpool-general-concept-20261222/DEEPSEEK-CONCEPT.md`,
  `/srv/llm-cache/logs/kvpool-general-concept-20261222/ASTRA-REVIEW-TASKS.md`
  (second review: adopt with corrections, 11 ordered tasks).

## Build and test

```sh
# Mistral5 candidate
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
      "-DBASALT_MODELS=museglimmer;mistral5" -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build --parallel 8
ctest --test-dir build -R '^(kv_floor_test|kv_reservoir_test|memory_plan_test|tier_policy_test|pool_floor_room_test|mistral5_kv_ensure_test|elastic_array_test)$'

# Qwen4
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
      -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build --parallel 8
ctest --test-dir build -R '^(kv_floor_test|kv_reservoir_test|memory_plan_test)$'
```

Serve needs a Python with the locked packages: pass the venv of a full
build (for example `/srv/community-repos/basalt-opt-nano-nvfp4-fp4prompt/.venv/bin/python`)
via `--python`, un-resolved (not through a symlink target).

## Open items (in order)

1. Consolidate with open upstream PRs before any new code: #3213
   (Mistral5 floors + all-slot cap; overlaps this candidate), #3303
   (Mistral5 streaming; its one-shared-context tail bound must be
   reconciled with any all-slot cap), #1608 (Qwen VRAM arbiter).
2. Intent contract: keep `auto` separate from held-floor semantics in
   every consumer; golden plan results before/after.
3. Qwen4 serve mirror: `engine_run` must make the same auto decision as
   the plan (currently serve runs auto as elastic exact).
4. Measurement campaign (working-set/pool sweeps, hit-rate and PCIe
   telemetry) before any threshold is trusted; Astra task list applies.
5. DeepSeek41: its free-based budget already matches the generalized
   formula; align the upper clamp and verify plan/start identity.
6. Basalt-Ada ports last, per model, once the Ada host is reachable
   (SSH currently resets/times out) and each port is measured there.
7. Upstream submission only with explicit owner approval, on the
   consolidated base, with greedy-identity and quality gates run.

Hard limits respected so far: no push anywhere, no PR, no service left
stopped (the RTX PRO 4000 Nano service was restored after each test
window), and the RTX PRO 6000 is left free for the parallel NVFP4 work.
