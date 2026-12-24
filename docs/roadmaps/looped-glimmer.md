# Looped Glimmer — recurrent-depth looping for Amuse-Glummer 30B (Muse Glimmer 1.5)

Status: **active**, started 2026-12-23 (Rob).
Ground truth for this project: this file, plus the branches of this fork (`maplepaladin73/basalt`).
Upstream: `jesdga95/basalt` — read-only (fetch/merge only; never push).
Local checkout on robert2: `/home/robert/repos/basalt`.
Kanban goal: `goal-glimmer-loop` (workspace `queue/goals.json`); task tag `goal-glimmer-loop`.
Live serving row: `wiki/live-capabilities.md` (**Glimmer** = `robert2-5090/muse-glimmer-1.5-unbound`, `:8011`, `basalt-muse.service`).

## Objective

1. **Primary.** Make Amuse-Glummer 30B v1 ("glummer", TheDrummer's writing tune of Muse Glimmer 1.5 30B,
   dense) run with recurrent-depth **looping** in Basalt: freeze the base weights, add the loop adapter
   (gated per-pass LoRAs + cross-pass mixer + LoopCD exit), and iterate until the looped model **beats the
   unlooped baseline on reasoning benchmarks** and recovers any quality lost to the tune. Maximise capability
   for this model at the cost of speed.
2. **Secondary.** Best tools and data around the model: n-gram / PLE memory, MTP / DFlash-2 draft calibration,
   and any other knowledge boost that fits.

## The model (ground truth from `meta-models/Muse-Glimmer-1.5-30B` config + Basalt docs)

| | Muse Glimmer 1.5 30B | Amuse-Glummer 30B v1 (our pack) |
|---|---|---|
| Params | 29.6B dense (text ~27.9B) | text decoder from the tune |
| Layers | 52 | 52 |
| Hidden / MLP | 6,656 / 19,968 SwiGLU | same |
| Attention | GQA 32 q heads, 2 kv heads of 128 | same |
| Layer pattern | 39 sliding-window (2,048, RoPE θ 500000) + 13 global NoPE | same |
| Global layers | 0-based indices 3, 7, ..., 51 (every 4th) | same |
| Vocab / head | 202,048, softcap 20 | same |
| Context | 1,048,576 | 262,144 × 4 lanes in serving |
| License | Apache-2.0 | tune's licence (TheDrummer) |

Our pack: `~/basalt/models/Amuse-Glummer-30B-v1-NVFP4.basalt` (17.98 GiB, SHA-256 24cf16df…a186): text
decoder from `TheDrummer/Amuse-Glummer-30B-v1`, embeddings / lm_head / vision / DFlash-2 drafter from the
stock Glimmer 1.5 NVFP4 pack. Stock pack kept for rollback: `Muse-Glimmer-1.5-30B-NVFP4.basalt`.
Serving: Basalt v0.10.0 prebuilt, `spec 16`, `kv nvfp4`, `vision dynamic`, `max-running 4`, `kv-pool full`,
`vram-reserve-mib 3000`.

**Tune caution.** Amuse-Glummer is a fine-tune, so its benchmark row is not stock Glimmer 1.5's. We must
measure both packs and keep both rows in this file.

## What Basalt has today (checked 2026-12-23, main `ce19afda4`)

- No loop support in `src/models/museglimmer`. Loop support lives in open upstream PRs, not main.
- PR **#2534** (open, `chuSS:pr-1845-m-v073`) = "Shared looped-adapter core from #1845, caught up to main":
  shared core `src/model/loop/` (visit schedule, checkpoint reader, fixed-order row kernels), flags
  `--loop-adapter`, `--loop-passes`, per-model hooks in `src/models/qwen4exp/loop/hooks.cpp`, LoopCD.
  1 pass is bit-identical to the build without the adapter; 3 passes ≈ 1.63–1.72× a decode window.
  Only qwen4exp has hooks; "models without loop hooks refuse it".
- Related: #1219 (gynchiii, open), #2497 (adaptive gate + 1× cache, open), #1161 (draft), #1845/#1439
  (closed), #1427 (deepseek41, closed). #1107/#1414 are the tracking issues.
- We merged #2534 into our branch `loop/shared-core` — one conflict in
  `src/program/serve/session_engine.cpp`: the PR added `state_identity` to the disk-cache identity text;
  upstream main now uses `session().disk_identity_extra(extra)`. Resolution: take main's mechanism.
  **Follow-up:** fold the loop identity into `qwen4exp`'s `disk_identity_extra` so a looped session does
  not reuse an unlooped disk cache.

## Design inputs (external evidence)

### GLM-5.4 (Z.ai, 2026-11-23) — first flagship loop transformer
- 78 stored layers → 106 layer applications/token: 26-layer prelude (once) + 28-layer loop block (layers
  27–54, shared weights, **2 passes**) + 24-layer coda (once).
- **Added after pre-training by continued training**, not from scratch (tested at 1B/4B/30B first).
- Per-token gates per pass: `x1 = x0 + β1(h1 − x0)`; pass 1 builds context (small gate), pass 2 opens (full update).
- KV: pass 2 borrows the pass-1 sparse top-k cache + 128-token sliding window; sparse-attention indices reused.
- 30B iso-parameter ablation (~10% extra training compute, 200K SFT, thinking on):
  AIME25 +11.3, GPQA-Diamond +8.7, AA-LCR +7.3, MMLU-Pro +3.4, IFBench +3.3; outputs −2% to −15% tokens.
- Looping buys **reasoning** (math, science, long context), not knowledge recall.

### Looped Qwen3.8-27B retrofit (2026-11-27 → 12-04) — the closest blueprint
- Base 100% frozen; **240 MB adapter (0.23%)**: zero-init gated adapters before each pass, cross-pass
  mixer anchored back to layer 23, **LoopCD-Hidden exit** (extrapolate along the hidden-state delta between
  the last two passes; zero extra FLOPs), calibrated MTP head (810 MB).
- Loop block: middle 16 of 64 layers (24–39), 1–4 passes via runtime flag.
- Frozen-base results: LiveCodeBench v6 72.6→78.9, AIME 2025 73.3→90.0 @24k, AIME 2024 83.3→93.3 @24k,
  MMLU-Pro 86.0→89.3, GPQA gate-50 68→82 (4 passes); 50–90% fewer tokens; wall-clock 3.7× faster.
- Also worked on 1.76-bit quantised weights (looping compensates quantisation loss).

### Inkling 2 Mini (Thinking Machines, 2026-11-20)
- 24 stored layers → 48 applications (middle 12 × 3 passes, prelude/coda 6 once). Loop built into training;
  learned gate starts closed. "Looping doesn't enable its weights to store more facts."

### Training-free looped transformers (arXiv 2605.23872)
- Naive block reapplication usually **degrades** performance; only a damped, ODE-like refinement works.
  +1–3 pp gains without any adapter; the adapter training is what buys the big gains.

### RK: prior art summary
GLM-5.4's method (post-hoc continued training) was tested at 30B; Qwen3.8's retrofit (frozen base + small
adapter) is the strongest precedent and the one we follow. No published Glimmer loop retrofit exists (searched
2026-12-23).

## Design decisions (to be confirmed in the design task)

- Loop block placement: a **middle block of the 52 layers**, aligned to the global-layer boundary
  (every 4th layer is global NoPE). Candidate: 16–26 layers, e.g. 26 layers = 52→78 applications (~1.5×)
  or 16 layers = 68 (~1.31×); start small (2 passes), then test 3.
- Per-pass LoRA targets (Glimmer): attention q/k/v/o + MLP gate/up/down, norms untouched; the shared core
  applies LoRAs to FP32 product rows with one rounding on exit (qwen4exp contract).
- Gate + cross-pass mixer: learned per-token gate with zero init (adapter at 0 → identity), mixer anchored
  to the pre-loop hidden state.
- LoopCD exit (optional flag), off by default until validated.
- KV: the prompt runs once; decode passes reuse the frames (sliding layers window 2,048; 13 global layers).
  Verify per-pass KV layout for museglimmer (dense, no MoE) matches the qwen4exp hook contract.
- Bit-parity invariant: `--loop-passes 1` (and no adapter) must equal the build without the change.

## Workflow — PRs (Rob, 2026-12-23)

Every change to this fork goes through a PR on `maplepaladin73/basalt`, one PR per kanban task. No direct pushes
to `main` from tasks. `loop/glimmer` is retired (content is on `main` @ d335e2396).

1. `git fetch origin && git checkout main && git pull --ff-only`; branch `loop/<task-id>-<slug>`.
2. Commit on the branch, push to our fork (`origin`).
3. Open the PR: `gh pr create --repo maplepaladin73/basalt --base main --head <branch> --title "<area>: <change>"
   --body "task-<id>; what changed; tests run + results"`.
4. Tick the roadmap in the same PR and add a Log line with the PR number/URL; put the PR URL in the kanban task note.
5. Verification passes → `gh pr merge --repo maplepaladin73/basalt --squash --delete-branch`. Fails → leave the PR open
   and say so.

## Roadmap

**Priority (Rob, 2026-12-23 16:05):** get the loop path running and the loop adapter trained first. No dedicated
benchmark-harness project: use published benchmarks as the baseline and keep the post-training check quick (a short
exam-style run). More thorough testing only if looping + adapter training works and shows a real gain.


### Phase 0 — Setup (2026-12-23)
- [x] Fork `jesdga95/basalt` → `maplepaladin73/basalt`; clone to `~/repos/basalt`; upstream remote
      fetch-only (`upstream` push URL `DISABLED`).
- [x] Fetch PR #2534 head (`loop/shared-core-pr2534`), merge onto our main → branch `loop/shared-core`
      (`3bf8d15b7`), conflict resolved as above. Not built yet.
- [x] Kanban goal `goal-glimmer-loop` + roadmap items.
- [x] CUDA 13.4 pip toolkit found at `~/inkling-2-mini-abliterated-ingine/.cuda-toolkit/nvidia/cu13`:
      no install gate. `tools/flags/gen.py` needed `by_hand = true` on `loop-adapter` after the merge;
      flag table regenerated. Configure OK with `-DBUILD_TESTING=ON` (5 loop tests registered).

### Phase 1 — Build + baseline
- [x] **No install needed:** configure passes with the pip-installed CUDA 13.4 toolkit left by the
      inkling-2-mini work: `~/inkling-2-mini-abliterated-ingine/.cuda-toolkit/nvidia/cu13` (nvcc 13.4.92,
      cccl, cudart, cublas, nvvm). Configure command:
      `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=<tk>/bin/nvcc -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON`
      (system nvcc 12.9 is too old; release workflow pins 13.0.2).
- [x] Build `loop/glimmer` on robert2 and run `ctest -R "loop|dec_commit_parity"` — **6/6 pass** 2026-12-23
      (`qwen4exp_loop_session_test`, `dec_commit_parity`, `dec_commit_parity_loop`, `loop_kernels_parity`,
      `loop_schedule_test`, `loop_checkpoint_test`), 3.5 s total, ran beside the live :8011 serve (small tests).
      Build fixes from the dsh worker merged: leftover merge-conflict markers resolved (`0490be54a`), qwen4exp
      solo weight save/restore (`d911b4e96`). Need `-DBASALT_MODEL_QWEN4EXP=ON` for `qwen4exp_loop_session_test`.
      Note: the dsh sandbox has no CUDA device; GPU tests were run here.
      **2026-12-23 build fix (`0490be54a` on `loop/glimmer`, pushed to fork):** the merge `3bf8d15b7` had
      committed unresolved conflict markers in 4 files (`include/basalt/models/qwen4exp/decode/verify.hpp`,
      `expert_dispatch.hpp`, `src/models/qwen4exp/decode/expert_dispatch.cpp`,
      `src/models/qwen4exp/decode/verify/record_inputs.cpp`), so `libmodel_qwen4exp_engine.a` /
      `qwen4exp_loop_session_test` / `dec_commit_parity` could not compile; `usage_weight` was also still the
      scalar main API in `serve/solo.cpp` and `tests/core/expert_dispatch_test.cpp` while the loop side had
      made it per-layer `std::vector<float>`. Resolved as the per-layer vector (loop side), both `verify_types.hpp`
      and `loop_hooks.hpp` included, `slots_arena_bytes(..., qsa_extra = 0)`, `gdn_commit_finish(..., max(solo_max_t, T), "gdn_commit_finish@window_graph")`;
      `serve/solo.cpp` series weight and `expert_dispatch_test.cpp` weight checks adapted to the vector;
      follow-up `d911b4e96` makes the solo series weight save and restore the loop's per-layer weights.
      **5-test result (workspace clone build of `0490be54a`..`d911b4e96`, `ctest -R 'loop|dec_commit_parity'`):**
      `loop_schedule_test` PASS, `loop_checkpoint_test` PASS (71/71), `qwen4exp_loop_session_test` PASS,
      `loop_kernels_parity` SKIPPED (`no CUDA device` — exit 77), `dec_commit_parity_loop` FAILED to start
      (`no CUDA-capable device is detected`; the GPU test could not run because this dsh sandbox exposes no
      `/dev/nvidia*`). All 5 binaries build; the 3 CPU tests pass, the 2 GPU tests need a run on robert2's 5090.
- [x] **Baseline (2026-12-23, 5090 maintenance window: basalt-muse.service stopped 14:24-14:46 EST, restarted after).**
      Quality suite v2, assistant rows, `--kv int8 --spec 0 --quality-max-context 36864 --quality-boot 2000`,
      ref `~/basalt/quality-refs/muse-glimmer-1.5-30b/ref_glimmer15_bf16_assistant.safetensors`
      (HF `jesdga/basalt-quality-v2`, 323 MB), Basalt v0.10.0 (`a4cfc94f79`), 417 convs / 322,164 rows, ~8.5 min per pack:
      | pack | KLD mean ± SE | top-1 | PPL ratio |
      |---|---:|---:|---:|
      | `Muse-Glimmer-1.5-30B-NVFP4.basalt` (stock) | 0.04925 ± 0.00121 | 93.09% | 1.0707 ± 0.0019 |
      | `Amuse-Glummer-30B-v1-NVFP4.basalt` (tune) | 0.5161 ± 0.0078 | 77.90% | 1.8171 ± 0.0164 |
      Stock matches the docs (0.0493 / 93.09%); the tune is ~10.5x stock's KLD (missing_ref_ids 13.57M vs 5.67M).
      Amuse-Glummer is the baseline the looped model must beat; closing the gap to stock is the "recover quality" target.
      Raw: `~/basalt/quality-refs/runs/amuse/full.json`, `~/basalt/quality-refs/runs/stock-full.json`.
      Command (per pack): `basalt-bench --model <pack> --kv int8 --spec 0 --quality <ref> --quality-max-context 36864 --quality-boot 2000 -o json`
- [x] Confirm the `disk_identity_extra` follow-up (loop identity in the disk cache key): `Session::disk_identity_extra`
      now appends `loop <Config::identity>` (adapter content hash + effective T) when the museglimmer adapter is on
      (`loop_identity_words`, task-bf7e263b, PR #5).

### Phase 2 — museglimmer loop hooks (design → implement)
- [x] Design doc `docs/roadmaps/looped-glimmer-design.md` (2026-12-23): core `[18,34)` 16 layers (T=2 default),
      7+1 LoRA targets, gate/mixer, LoopCD, prefill-once with per-visit KV (rejects shared KV), 5090 budget
      (T=2 ~28.8 GiB used / 3.4 GiB free), implementation checklist §8, test plan §9. Plus 'Design inputs — pending PRs'
      section in this file (#1219/#2497/#1161/#1427 review).
- [x] Implement `src/models/museglimmer/loop/` hooks + layout staging; `--loop-adapter` / `--loop-passes`
      accepted (1 pass bit-identical; models without hooks still refuse).
      - [x] 1/4 `loop_model_spec` (52 layers, n_embd 6656, hc 1, bounds 4..48, 7+1 targets, `target_at`) and the
            per-visit KV slot hooks (`loop_slot`, `loop_extra_global`/`loop_extra_window`, `loop_extra_cells`,
            `loop_extra_bytes`, `loop_steps`) in `include/basalt/models/museglimmer/loop_hooks.hpp`,
            `src/models/museglimmer/loop/hooks.cpp` (task-b914b3c3, PR #3).
      - [x] 2/4 checkpoint wiring (design §8 step 3): `loop_checkpoint_read` (shared v3 reader against the museglimmer
            spec, gates folded there), `loop_device`, `loop_adapter_upload` arena, `loop_identity_words`; `plan()`
            reads `--loop-adapter` before the split, uploads on the core's card, sets `ModelDesc::state_identity`;
            `split_place` refuses a cut inside the core; `finish_flags` checks `--loop-passes` needs `--loop-adapter`
            (task-bf7e263b, PR #5).
      - [x] 3/4 layout wiring + decode forward (design §8 steps 2, 4): `pool_cells` / `kv_floor_shape` / session caches
            account for the extra slots; `Session::layers` runs `loop_steps`, reads/writes each visit's own KV slot,
            applies entry/mixer kernels, q/k/v/o/gate/up/down LoRA deltas (gate/up as two FP32 products, one bf16 round),
            `save_anchor` / `save_mprev`, final-visit drafter taps; T=1 / no adapter keeps the base path
            (task-5bedd076, PR #6).
      - [x] 4/4 prompt path + graphs (design §8 steps 5-6): `PromptPath::forward_loop` runs the visit list (pass 0 the
            stock arithmetic; extra passes stage the target projections' FP32 rows, the entry/mixer kernels, the
            q/k/v/o/gate/up/down deltas, each visit its own KV slot; prefill-once, coda once on the final pass);
            `PromptPath::bytes`/layout, plan and vision room count the loop buffers; the decode graph captures the
            whole visit list and a shape whose capture fails falls back to eager (task-2b3f548f, PR #7).
      - [x] 5/5 flags + save/restore (design §8 steps 8-9): `loop-adapter`/`loop-passes` declared on museglimmer and
            qwen4exp only (other models refuse them as no loop hooks; `--loop-passes` without `--loop-adapter`
            refused; one pass returns the base path; above the checkpoint's trained passes refused); the conversation
            store carries the adapter's extra global slots (`loop_store_slots` in `save_cells`/`restore_cells`/
            `cells_bytes`; extra window slots travel in the ring checkpoint); save/restore round-trip test in
            `loop_prompt_test` (restore == uninterrupted run, dropping extra slots diverges) plus new
            `museglimmer_loop_flags_test` (task-e8c91473, PR #9).
- [x] Parity + unit tests for the new hooks; `ctest -R loop` still green.
      - [x] `museglimmer_loop_spec_test`, `museglimmer_loop_slots_test` (CPU; §7 numbers: 288 MiB global +
            48.375 MiB window per lane at T=2) pass — `ctest -R museglimmer_loop` 2/2 (task-b914b3c3, PR #3).
      - [x] `museglimmer_loop_ckpt_test` (CPU, 57 checks): reader vs the museglimmer spec, folded entry/mixer/LoRA-B
            gates at slot(pass-1)/slot(T-1-pass), identity vs T and content, upload arena, `loop_device`, refusals —
            `ctest -R museglimmer_loop` 3/3, `ctest -R loop` 8/8 (task-bf7e263b, PR #5).
      - [x] `museglimmer_loop_parity_test` (CPU, 54 checks): decode slices, synthetic delta once per target slice vs
            FP32 reference, T=1 visit list, zero-init T=2 adapter logits hash == unlooped — `ctest -R museglimmer_loop`
            4/4, `ctest -R loop` 9/9 (task-5bedd076, PR #6).
      - [x] `museglimmer_loop_prompt_test` (CPU, 24 checks): real-shape T=2/T=3 visit list and slot ownership;
            miniature prompt-vs-decode agreement (prefill-once == decode within rounding), chunked prompt == one
            chunk, looped != unlooped — `ctest -R museglimmer_loop` 5/5, `ctest -R loop` 10/10
            (task-2b3f548f, PR #7).
      - [x] save/restore round-trip (task-e8c91473, PR #9) — `ctest -R museglimmer_loop` 6/6, `ctest -R loop` 11/11.

### Phase 3 — Evaluate training-free loop (Light, no adapter)
- [ ] Run 2-pass / 3-pass on the frozen base with a zero-init adapter; measure benchmark deltas, token counts,
      tok/s. Expected small (+1–3 pp) per arXiv 2605.23872 — the point is to confirm the plumbing and the
      speed penalty.

### Phase 4 — Train the loop adapter
- [x] Training harness (PyTorch) that mirrors the Basalt loop contract (per-pass LoRAs, fan-in scale 1/√T,
      cross-pass mixer) and exports the adapter checkpoint + `loop_config`.
      - [x] 1/3 mirror core: `training/loop_glimmer/` config, LoRA/entry/mixer modules, visit math and CPU unit tests
            (task-4320da30, PR #8).
      - [x] 2/3 NVFP4 base pack loader (`training/loop_glimmer/base.py`: `meta.tensors` via `tools/model_file.py`,
            NVFP4_PLANES `to_bf16` dequant) and the v3 `gated_workspace` export (`export.py`: `.safetensors` +
            `loop_config` `.json` sidecar, raw unfolded gates/rows, the reader's acceptance checks) with CPU tests
            (task-2060194b).
      - [x] 3/3 training driver: `dataset.py` (SFT jsonl reader: prompt/answer through the Amuse chat template,
            assistant-token mask, seq truncation, packing-free batching), `train.py` (frozen NVFP4 base via
            `base.BasePack`, `mirror.LoopAdapter` forward/backward with per-visit activation checkpointing, CE on
            assistant tokens + KL anchor to the unlooped base, AdamW LR groups per plan §3.1, warm-up + cosine,
            `--freeze-lora-steps` gate warm-up, `ckpt_<step>` via `export.py` every N steps, `gate_diagnostics`
            logging, resume) and `test_train.py` (tiny synthetic config, CPU) (task-ac6bfa00).
- [x] SFT data pipeline (plan §2): `training/loop_glimmer/sft/` — `pools.py` (seeded synthetic pools, bucket mix
      math 30 / logic 20 / coding-bugfix 25 / coding-algorithm 15 / agent-tool 10 + retention 15–25 %),
      `verifiers.py` (exact/sympy math, logic solvers, AST + subprocess code checks with fail-before/pass-after,
      agent/tool structural validator), `teacher.py` (deepseek-v4.1-flash JSON verdicts, concurrency ≤4, retry/backoff),
      `sampler.py` (on-policy Glummer :8011, k 4–8, temp 0.8, top_p 0.95), `dedup.py` (BenchmarkDedup),
      `build.py` (CLI + provenance) and `test_sft.py` (stubbed HTTP, no network) (task-d338a986).
      - [x] Pilot fixes: `sampler.py` falls back to k sequential n=1 requests on the :8011 400
            "n: only 1 choice per request" and builds the teacher trace `<think>reasoning</think>\nanswer`
            from `reasoning_content`; `verifiers.py` normalises formatting (`**bold**`, code fences,
            `\\boxed{}`, trailing punctuation, `\\frac`/`\\sqrt`) before exact match; `build.py` records
            raw-sample verifier pass counts in `run_summary.json` (`verifier_stats`) (task-d2751da6).
- [ ] Train v1 adapter on the **5090** (Rob 2026-12-23 16:37: use the 5090 for training, not the Spark pair); evaluate looped vs baseline on the benchmark suite. Training needs the 5090 to itself: :8011 (Glimmer) is stopped for the training window and restarted after.
- [ ] Iterate: pass count, block size, targets, gate shape, LoopCD ω.

### Phase 5 — Maximise capability
- [ ] Repeated evaluation loop; keep only what beats the baseline; report per change.
- [ ] Update `wiki/live-capabilities.md` and the serving config when the looped model wins.

### Phase 6 — Secondary boosts
- [ ] DFlash-2 drafter calibration for the looped model (looping shifts final hidden states; MTP acceptance
      drops, like Looped Qwen3.8's 810 MB MTP calibration).
- [ ] n-gram / PLE memory: study Qwen3.8-Flash-Next's off-accelerator n-gram embedding tables and the
      Engram/n-gram branch; evaluate for Glimmer; adopt only with measured gains.
- [ ] Tool/data support: the best draft, KV and context settings for the looped pack.

## Verification

- Build + loop tests: `cmake --workflow --preset release` in `~/repos/basalt`, then `ctest -R loop`.
- Every claim in this file names a command, a path or a source.
- 1-pass identity: `basalt-bench` greedy identity, loop off vs `--loop-passes 1`.

## Log

- 2026-12-23: Fork + clone; PR #2534 merged to `loop/shared-core` (`3bf8d15b7`); roadmap created; kanban
  goal + tasks posted. Toolchain gap found: no CUDA 13 toolkit (gate for Rob).
- 2026-12-23 PR #6 (task-5bedd076): museglimmer loop decode forward on the visit list with per-visit KV slots,
  entry/mixer, LoRA deltas and the CPU parity test; `ctest -R museglimmer_loop` 4/4, `ctest -R loop` 9/9.
- 2026-12-23 PR #7 (task-2b3f548f, https://github.com/maplepaladin73/basalt/pull/7): museglimmer loop prompt path
  (`PromptPath::forward_loop`, prefill-once, per-visit slots), loop buffers in `PromptPath::bytes`/plan, capture-safe
  visits with per-shape eager fallback, CPU prompt-vs-decode agreement test `museglimmer_loop_prompt_test`
  (`ctest -R museglimmer_loop` 5/5, `ctest -R loop` 10/10).
- 2026-12-23 (later): loop tests 3/5 pass (schedule, checkpoint 71/71, kernels parity); baseline run in the 5090
  window: stock Glimmer NVFP4 KLD 0.04925 / top-1 93.09% (matches docs), Amuse-Glummer KLD 0.5161 / top-1 77.90%; :8011
  restarted 14:46 EST. Dispatch lanes repointed from dead :8892 to the DeepSeek :8000 serve.

## Design inputs — pending PRs

Reviewed 2026-12-23 via `gh pr view` / `gh pr diff` on `jesdga95/basalt` (PRs #1219, #2497, #1161, #1427).
Baseline for comparison: PR #2534, already merged into `loop/shared-core` — generic visit schedule, v3
checkpoint reader (core LoRAs, optional coda LoRAs, per-pass gates), fixed-order row kernels, LoopCD kernel;
it refuses `loop_cd_omega != 0` in the shared reader, has no adaptive gate or 1x cache, and does not adopt
Strata's schema.

- **#1219 — qwen4exp loop adapter, v4 checkpoints (open).** Beyond #2534: v4 `delta_rms_match` (tanh
  gates + per-stream RMS-matched low-rank delta combine) and sparse `HCCrossPassMixer`; a built-in
  per-token LoopCD-Hidden schedule (omega holds through early thinking, decays linearly over 6000..14000
  generated tokens, zeroes at `</think>`; staged per row as `h_cd_omega_`/`m_cd_omega_`); conversation-cache
  identity hashing adapter file + pass/core/coda/CD settings; DFlash 2 taps gated across passes; refuses
  `--gpu-mode split`. *Dense Glimmer:* the per-token LoopCD decay/shutoff schedule is model-agnostic and
  reusable for any LoopCD exit; v4 checkpoint support is compatibility only. MoE/GDN/QSA plumbing does not
  apply; cache isolation is our existing `disk_identity_extra` follow-up.
- **#2497 — adaptive gate + 1x cache (open, stacked on #2534).** Beyond #2534: per-token early exit from
  the 4-stream Hyper-Connection syndrome after passes 0/1 with `--loop-tau-p1` / `--loop-tau-p2`
  (defaults 2.536153 / 2.607781; prompt path always full passes); `--loop-cache-1x` snapshots/restores the
  pass-0 GDN/QSA slots so later passes reuse them and keep pass-0 recurrent state; `--loop-cal-dump` /
  `--loop-stats`; reader accepts zero-LoRA sidecars and `[passes, hc, n_embd]` gate tensors. *Dense
  Glimmer:* early exit is the idea worth porting, but the syndrome is defined on Hyper-Connection streams
  and museglimmer is a plain dense residual stack with shared KV — we need an equivalent confidence signal
  (e.g. residual change between passes or a learned gate) and thresholds calibrated on our pack. 1x cache
  is mostly redundant: the prompt runs once and passes reuse the KV frames, so per-pass state is small;
  keep only if state growth is measured.
- **#1161 — draft loop adapter for Qwen3.8 (open, superseded by #1219).** Per-pass gate formula
  `1 + pass_delta[slot(p-1)] + rem_delta[slot(T-1-p)]`, `--loop-cd-ref prev|first` (chooses the first-pass
  anchor vs the previous pass as LoopCD reference), one extra GDN/QSA ring per visit, version-3-only reader,
  refuses layer split and batch windows, no batched prompt extra passes. *Dense Glimmer:* `cd_ref` is a
  free LoopCD design knob; the rest is subsumed by #1219/#2534.
- **#1427 — DeepSeek-V4.1-Flash loop adapter (closed, self-contained, not on shared core).** Strict
  `sushi-dsv41-loop-v1` loader (refuses `delta_rms_match=true`, unknown `lora_round`, passes above
  `trained_passes`); grouped 8-group `wo_a` LoRA kernel; per-pass SWA KV rings in pooled memory counted in
  `kv_floor_bytes` and turn checkpoints; `ModelDesc::state_identity` hashing adapter fingerprint + passes +
  core/coda + `cd_omega`; tier layer-slot weights composed multiplicatively with passes; prefill skip depth
  scaled by effective depth; CUDA-graph headroom reserve with eager fallback. Same `--loop-cd-omega` decay
  schedule as #1219. *Dense Glimmer:* state-identity hashing and depth-scaled prefill/tiering are useful
  patterns; per-pass KV rings should not be needed because Glimmer passes share frames.
- **Strata dual coda / per-token cd_omega.** None of the four diffs implements `strata_dual_coda_loop_v1`
  or a dual coda; #2534's description names it as a 15-target schema with per-token `cd_omega` that the
  shared core does not adopt (and #2534 rejects `loop_cd_omega != 0`). Per-token omega here is only the
  fixed decay schedule (#1219/#1427) or per-row staging (#1219). Learned per-token omega or dual coda
  would be new local work, not an upstream lift.
- 2026-12-23 evening: 6/6 loop tests pass on robert2; design doc committed; pending-PR review committed; built
  with -DBASALT_MODEL_QWEN4EXP=ON.
- 2026-12-23 evening (task-b914b3c3, PR #3): museglimmer loop hooks 1/4 — `loop_model_spec` and the per-visit KV
  slot hooks (`loop_slot`/`loop_extra_global`/`loop_extra_window`/`loop_extra_cells`/`loop_extra_bytes`/`loop_steps`)
  in `include/basalt/models/museglimmer/loop_hooks.hpp` + `src/models/museglimmer/loop/hooks.cpp`; CPU tests
  `museglimmer_loop_spec_test` and `museglimmer_loop_slots_test` pass (`ctest -R museglimmer_loop`, 2/2).
- 2026-12-23 evening (task-bf7e263b, PR #5): museglimmer loop hooks 2/4 — checkpoint wiring: `loop_checkpoint_read`
  (shared v3 reader, spec-checked, gates folded), `loop_device`, `loop_adapter_upload`, `loop_identity_words`;
  `--loop-adapter`/`--loop-passes` read before the split and uploaded on the core's card, `ModelDesc::state_identity`
  and `Session::disk_identity_extra` carry the adapter hash + T; CPU test `museglimmer_loop_ckpt_test` (57 checks) passes
  (`ctest -R museglimmer_loop` 3/3, `ctest -R loop` 8/8).
- 2026-12-24 (task-d338a986, PR #12): SFT data pipeline — `training/loop_glimmer/sft/` (`pools.py`, `verifiers.py`,
  `teacher.py`, `sampler.py`, `dedup.py`, `build.py`) + `test_sft.py`; `unittest discover -s training/loop_glimmer`
  146 tests OK (61 in `test_sft.py`), dry-run CLI writes `dedup_report.json`; report
  `research/loop-glimmer/sft-pipeline.md`. No generation run, no downloads.
- 2026-12-24 (task-d2751da6): SFT pilot fixes — `sampler.py` n=1 sequential fallback when :8011 400s on n>1 and
  `<think>`-wrapped teacher trace from `reasoning_content`; `verifiers.py` `normalize_answer` before exact
  match; `build.py` `verifier_stats` (raw-sample pass counts) in `run_summary.json`; +12 tests in
  `test_sft.py`; `unittest discover -s training/loop_glimmer` 158 tests OK (73 in `test_sft.py`); report
  `research/loop-glimmer/sft-fixes.md`. No generation run, no :8011/:8000 calls.
