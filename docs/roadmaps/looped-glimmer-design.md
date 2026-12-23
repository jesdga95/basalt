# Looped Glimmer — design: museglimmer loop hooks

Status: design (2026-12-23). Companion to [`looped-glimmer.md`](looped-glimmer.md) (ground truth for the project).
Scope: `src/models/museglimmer/` hooks into the shared looped adapter (`src/model/loop/`, from PR #2534 merged on
`loop/shared-core`, commit `3bf8d15b7`). No new shared-core code in this design; where the shared core is
missing something the gap is named, not worked around.

## 1. The shared-core contract (what museglimmer has to supply)

A looped adapter is a small trained overlay on a frozen pack. The shared core owns the schedule and the math:

- **Flags and config** (`src/model/loop/flags.cpp`, `include/basalt/model/loop/schedule.hpp`): `--loop-adapter
  PATH` and `--loop-passes N` (N ≥ 1, needs an adapter; 1 pass is the unlooped path bit for bit).
  `Config` holds `passes` (T), `core_lb`, `core_le`, `coda`, `mixer_layers`, `n_slots`/`max_slot`, and
  `identity` (adapter content hash + effective pass count, used to key persisted conversations).
- **Visit schedule** (`src/model/loop/schedule.cpp:schedule`): layers split into prelude `[0, core_lb)`, core
  `[core_lb, core_le)`, coda `[core_le, n_layers)`. Pass 0 visits every layer once; passes `p ≥ 1` revisit only
  the core with `Visit::pass = p`, `Visit::entry` on the core's first visit, `Visit::lora = (p-1)*CL + i`,
  `Visit::mixer` on `Config::mixer_layers`, `save_anchor` on entering `core_lb`, `save_mprev` after `core_le-1`,
  and `materialize` where the next visit reads R whole. `Visit::final` marks a layer's last visit of the token.
  `coda` layers after the core may carry coda LoRAs (sets `(T-1)*CL + k`).
- **Checkpoint reader** (`src/model/loop/checkpoint.cpp`, schema v3 `gated_workspace`): validates `core_start`,
  `core_end`, `coda_lora_layers`, `max_passes`/`max_trained_passes`, `entry_rank`, `mixer_rank`, and refuses
  what it does not implement (`loop_cd_omega != 0`, `delta_rms_match=false`, unsupported terms). It takes a
  `ModelSpec` from the model: `n_layers`, `n_embd`, `hc`, `min_core_lb`, `max_core_le`, the LoRA **targets**
  (name, in, out), a `target_at(layer, target)` predicate, and `nonzero_lora`.
- **Device math** (`include/basalt/model/loop/kernels.hpp`, `src/model/loop/kernels.cu`, `src/model/loop/adapter.cpp`):
  FP32 fixed-order row kernels `loop_lora_rows` (y += B·(A·x)), `loop_entry_rows` (workspace entry from ANCHOR
  and M), `loop_mixer_rows` (cross-pass mixer from M), `loop_grms`, `loop_gemm`, `loop_f16_rows`. The adapter
  tables are one device arena (`Adapter::upload`), with per-pass gates folded on the host
  (`fold_gate`, `fold_lora_b` in `schedule.cpp`).
- **Hooks a model must supply** — the qwen4exp reference is `src/models/qwen4exp/loop/hooks.cpp` and
  `include/basalt/models/qwen4exp/loop_hooks.hpp`:
  1. `loop_model_spec(g)` — geometry, core bounds, target list, target availability.
  2. `loop_steps(g, adapter, lb, le)` — the schedule's visits mapped to the model's **state slots** (extra
     attention/recurrent state per extra visit).
  3. `loop_extra_*` — how many extra state slots the stage carries (KV/state sizing, layout, batch slots).
  4. `loop_checkpoint_read`, `loop_adapter_upload`, `loop_device` — load-time wiring.
  5. The forward paths: prompt (`PromptPath`) and decode (`Session::layers`/`body`), plus graphs and
     session save/restore, must run the visit list, apply the entry/mixer/LoRA kernels, read/write each
     visit's own KV state, and keep the no-adapter and 1-pass paths bit-identical.

museglimmer is dense (no MoE experts, no GDN/QSA recurrence), so its only per-visit state is **attention KV**:
one slot per (core layer, visit ordinal). That single fact drives sections 6 and 7.

## 2. Model geometry and layer classification

Verified against `docs/models/museglimmer.md` §Architecture and the loader (`src/models/museglimmer/pack.cpp:82`,
`Geometry::swa` loaded from `attention.sliding_window_pattern`; conversion writes it at
`tools/convert/checkpoint_museglimmer.py:386`):

| Property | Value |
|---|---|
| Layers | 52, dense, single residual stream (`hc = 1`) |
| Width / MLP | `n_embd = 6656`, `n_ff = 19968` (SwiGLU) |
| Attention | 32 query heads, 2 KV heads, `hd = 128` (q/k/v/o; sigmoid output gate in the stacked `qgkv`) |
| Window layers | 39, sliding window 2048, RoPE θ 500000, ring `ring_cells(2048) = 4128` positions (`model.hpp:ring_cells`) |
| Global layers | 13, no RoPE, full-context cache; 0-based indices **3, 7, …, 51** (`l % 4 == 3`) |
| Vocab / head | 202048 rows, softcap 20 |
| Context (serving) | 262144 × 4 lanes, `--kv nvfp4` (global layers NVFP4, window rings fp16; `kernels.hpp:layer_kv`) |
| Drafter taps | layers 1, 13, 25, 37, 49 (`model.hpp:kTaps`) |

### 2.1 Loop block placement

Decision: **core `[18, 34)` = 16 layers**, 2 passes by default (68 visits/token, 1.31×; test 3 passes = 84 visits,
1.62×). The block is the middle 16 layers, symmetric inside the 52, and its boundaries fall on the 4-layer
window/global period:

| Block | Layers | Window | Global (`l % 4 == 3`) |
|---|---|---:|---:|
| Prelude | `[0, 18)` = 0–17 | 14 | 4 (3, 7, 11, 15) |
| **Core** | **`[18, 34)` = 18–33** | **12** | **4 (19, 23, 27, 31)** |
| Coda | `[34, 52)` = 34–51 | 13 | 5 (35, 39, 43, 47, 51) |
| Total | 52 | 39 | 13 |

`min_core_lb = 2` (embedding + layer 1's DFlash tap stay out) and `max_core_le = n_layers - 1` are the shared-core
style bounds; for Glimmer set `min_core_lb = 4` and `max_core_le = 48` so both ends keep at least one global layer
out and all DFlash taps outside the core stay valid (tap 1 < l, taps 49 ≥ max_core_le). The tap at layer 25 is
inside the core: the drafter reads the **final** visit of layer 25 (`Visit::final`), matching
`docs/precision/looped-adapter.md` §State and memory ("DFlash uses the final core visit's taps").

Alternatives kept for the training sweep (the checkpoint names the core, so no code change to try them):
- **26 layers `[14, 40)`**, T=2 → 78 visits (1.50×), 7 global + 19 window in the core. 2.27 GiB extra KV at 4 lanes
  (section 7) — still fits.
- **12 layers `[20, 32)`**, T=2 → 64 visits (1.23×), 3 global + 9 window.

The core must be chosen before training; at run time `core_lb/core_le/mixer_layers` come from the checkpoint's
`loop_config` and are checked against `ModelSpec`.

## 3. Per-pass LoRA targets (museglimmer)

Targets are checkpoint `ModelSpec::targets` entries; `target_at(layer, t)` is true for every core layer for both
layer kinds (Glimmer has no layer-type-specific projections, unlike qwen4exp's QSA/GDN split). LoRAs apply only on
`Visit::lora >= 0` visits, i.e. passes `p ≥ 1` in the core (plus coda layers if `coda_lora_layers > 0`). Pass 0,
the prelude and the coda (default `coda_lora_layers = 0`) carry none.

| # | Target name | in | out | Where the delta is added |
|---:|---|---:|---:|---|
| 0 | `self_attn.q_proj` | 6656 | 4096 | slice `[0, 4096)` of the stacked `qgkv` product (`x.qg`), before `attn_prep` |
| 1 | `self_attn.k_proj` | 6656 | 256 | slice `[8192, 8448)` of `qgkv`, before `attn_prep` (so before the KV write and RoPE) |
| 2 | `self_attn.v_proj` | 6656 | 256 | slice `[8448, 8704)` of `qgkv`, before `attn_prep` |
| 3 | `self_attn.o_proj` | 4096 | 6656 | the `o` product rows (`x.tmp` FP32) before `add_norm_pack` |
| 4 | `mlp.gate_proj` | 6656 | 19968 | the MLP gate product rows, before SwiGLU |
| 5 | `mlp.up_proj` | 6656 | 19968 | the MLP up product rows, before SwiGLU |
| 6 | `mlp.down_proj` | 19968 | 6656 | the `down` product rows (`x.mlp` FP32) before `ffn_end` |

Optional extra target, off unless the training sweep asks for it: `self_attn.gate` (6656 → 4096), slice
`[4096, 8192)` of `qgkv` (the sigmoid output gate). It is listed here because the qgkv stack is one matrix; the
required list from the project is q/k/v/o + gate/up/down.

Notes for the implementation (all in `src/models/museglimmer/`):
- Stacked `qgkv` is one NVFP4 product (`w.qgkv`, rows `2*qd + 2*kd = 8704`). The shared core's `loop_lora_rows`
  writes `y += B·(A·x)` into a dense output with an `ld`; the hooks pass the slice pointer (`x.qg + offset`) and
  the slice width, so one base product still feeds all four slices.
- Decode path, NVFP4 pack: `product()` writes FP32 rows (`x.qg`, `x.tmp`, `x.mlp`), so a delta can be added in
  place with no extra rounding. The MLP is the exception: the NVFP4 path fuses gate/up + SwiGLU in
  `wg::gemm(c.epi = SwiGLU, c.act_out = x.act_h)` (`session_forward.cpp:body/layers`). On a `Visit::lora >= 0`
  visit that has a gate/up LoRA, run gate and up as two FP32 products, apply the deltas, then SwiGLU and round `act_h`
  to bf16 once. Pass 0 keeps the fused path bit for bit.
- Prompt path (`src/models/museglimmer/prompt.hpp`): products are W4A4 on FP4 tensor cores and the MLP is fused.
  Applying LoRAs to FP32 product rows needs the prompt chunk to stage the target projections' FP32 rows (as
  qwen4exp's prompt route does; `docs/precision/looped-adapter.md` §Arithmetic). This is the largest prompt-path
  change and is a named checkpoint in section 9.
- Norms are untouched (centered RMS norms, `1 + w`, stay as loaded).
- Folded per-pass gates come from the checkpoint reader (`fold_lora_b`: `B_eff = B·(1 + g_pass + g_rem)·alpha/rank`);
  no gate math lives in the model hooks.

Parameter size at rank 16, 16 core layers: per layer `125,952 × 16 × 4 B = 7.69 MiB`, total **123.0 MiB** (+ entry
1.2 MiB + 4 mixers 3.3 MiB; ≈ 127 MiB). At rank 8: 61.5 MiB for the LoRAs, 0.6 + 1.6 MiB for entry/mixers.

## 4. Gate and cross-pass mixer

Shared-core semantics (`include/basalt/model/loop/schedule.hpp`, `kernels.hpp:LoopEntry/LoopMixer`):

- **ANCHOR** = the residual R entering `core_lb` on pass 0 (`Visit::save_anchor`).
- **M** = the residual after `core_le - 1` of the previous pass (`Visit::save_mprev`). It changes only at the end
  of a pass: pass `p` reads pass `p-1`'s exit for its whole traversal.
- **Entry** (`Visit::entry`, first visit of each pass `p ≥ 1`), `loop_entry_rows`:
  `R = ANCHOR + gs·(match(GRMS(M), ANCHOR) − ANCHOR) + gm·match(B A [GRMS(M); GRMS(ANCHOR)], ANCHOR)`.
  `gs`, `gm` are per-channel vectors `[n_embd]`; `A: [rank, 2·n_embd]`, `B: [n_embd, rank]`. The gates are
  `tanh(base + pass_row[p-1] + rem_row[T-1-p])` folded on the host (`fold_gate`), with `n_slots` per-pass rows
  of `gs/gm` (schema v3 `per_pass_conditioning`).
- **Mixer** (`Visit::mixer >= 0`, before a listed core layer's visit), `loop_mixer_rows`:
  `R = R + dk·R + g·match(B A GRMS(M), R)`; `g`, `dk` per-channel `[n_embd]`, also folded per pass. The no-pass
  conditioning case multiplies by the base gate only.

Glimmer choices:
- Single residual stream (`hc = 1`, `n_embd = 6656`) → all vectors are 6656 floats, entry `A` is
  `[rank, 13312]`.
- **Mixer layers: `{19, 23, 27, 31}`** — the four global layers inside the core `[18, 34)`. They are the
  natural aggregation points (no RoPE, full context) and match the qwen4exp pattern of four mixers on
  `mixer_layers` listed explicitly in the checkpoint (`loop_config` carries the list; any subset of core layers
  is accepted). A sweep may try `{21, 25, 29}` or every 4th layer; no code change.
- **Zero init = no adapter contribution**: with `B = 0` and all gate rows 0 (the checkpoint reader skips zero-B
  LoRAs and folds gates to 0), entry gives `R = ANCHOR` and mixers give `R = R`. So the adapter-off build, a
  1-pass run, and a 2-pass zero adapter all run the frozen graph; only a trained adapter changes R.
- Where the residual lives: both paths keep R in FP32 rows — decode `x.x` `[R][E]` (`session_internal.hpp`),
  prompt `x_rows()` `[kChunk][E]` (`prompt.hpp`) — so the entry/mixer kernels read and write in place with no
  widening. ANCHOR and M are kept as separate FP32 copies (`[rows][6656]`): decode 16 rows ≈ 0.4 MiB each,
  prompt 2048 rows = 52 MiB each (52 × 2 = 104 MiB; section 7).
- Materialization: the schedule sets `Visit::materialize` where the next visit reads R whole; the hooks must
  flush the BF16-rounded residual (the prompt path keeps the residual in FP32 already; the decode path's `x.x`
  is FP32) and, on the prompt path, round ONCE to the chunk's stored residual where the base path would (qwen
  does "BF16 inside a chunk"; for Glimmer the prompt residual is FP32 per its header, so the hook does not
  narrow). This difference is checked by the 1-pass and 2-pass greedy-identity tests.

Open item for the trainer: confirm the checkpoint's `entry_rank` and `mixer_rank` (proposal: 32 for both; size
below). Entry rank 32: `32·(2·6656 + 6656)·4 B = 2.4 MiB`; four mixers rank 32: `4·32·2·6656·4 B = 6.5 MiB`.

## 5. LoopCD exit

LoopCD-Hidden (from the Looped Qwen3.8-27B retrofit, `looped-glimmer.md` §Design inputs) is a training-free
exit extender: take the hidden state after the last pass and extrapolate along the delta from the previous pass,

```
H_exit = H_T + ω · (H_T − H_{T−1})          (per channel; optional per-stream RMS match to H_T)
```

applied on the final core visit's output before the coda layers consume it — zero extra FLOPs, `ω = 0` is off.

What exists in the shared core today, and the gap:
- The checkpoint schema v3 already carries the fields: `loop_cd_omega`, `loop_cd_rms_match`,
  `loop_cd_rms_mode`, `loop_cd_ref` (`loop_cd_ref` is accepted as `first`/`prev` only because the folds never read
  it; `src/model/loop/checkpoint.cpp:294-330`).
- The reader **refuses** any nonzero guidance: `loop_cd_omega != 0` → "LoopCD guidance (loop_cd_omega != 0) is not
  supported" (`checkpoint.cpp:330`). There is no `loopcd` kernel in `include/basalt/model/loop/kernels.hpp` and
  no `Visit` flag for an exit step.
- Therefore this design **does not implement LoopCD in museglimmer**. It specifies the hook point so the model
  needs no change when the shared core adds it: after the `Visit::final` visit of layer `core_le - 1` on pass
  `T−1`, before the first coda layer. At that point the residual R is `H_T` and M is still `H_{T−1}`: the
  schedule emits `save_mprev` on the penultimate pass's last visit (`i == CL - 1 && p + 1 < passes`,
  `schedule.cpp:96-97`) and keeps M fixed through the final pass.
- Dependency (named blocker, not a workaround): a shared-core task adding the exit kernel + checkpoint acceptance
  of nonzero `loop_cd_omega`. Until then checkpoints carry `loop_cd_omega: 0` and the exit hook is a no-op.
  Validation plan when it lands: greedy identity at ω=0; sweep ω ∈ {0.25, 0.5, 1.0} on the reasoning suite only;
  keep only if it beats the plain exit (per roadmap Phase 5).

## 6. Prefill-once / decode-pass KV handling

Glimmer's only per-visit state is attention KV (dense model, no GDN/QSA recurrence), so the museglimmer hooks map
`Visit` → **state slot** exactly as the shared core expects: each extra visit owns its own cache.

### 6.1 Slot map

- Base slots: `caches_[l]` for layer `l ∈ [0, 52)`, unchanged (`src/models/museglimmer/session.cpp:154-186`).
- Extra slots: for pass `p ∈ [1, T)` and core layer `l ∈ [core_lb, core_le)`,
  `slot = n_layers + (p-1)·CL + (l - core_lb)`, `CL = core_le - core_lb`
  (`visit.pass == 0` → base ordinal; `visit.pass ≥ 1` → the formula; this is the dense analogue of qwen4exp's
  `loop_steps` slot arithmetic in `src/models/qwen4exp/loop/hooks.cpp`).
- Slot geometry is its layer's: a window layer's slot is a ring of `ring_cells = 4128` fp16 cells
  (`layer_kv(N4, window) = F16`), a global layer's slot is a full-context cache of `144 B` NVFP4 cells under
  `--kv nvfp4` (`kernels.hpp:kv_cell_bytes`, `layer_kv`). 16 core layers, T=2 → 68 slots (52 + 16); T=3 → 84.
- `pool_cells` (`model.cpp:56`) gains loop arguments and appends each core slot's K and V cells in slot order
  (ring vector or full vector), and `Session::init` assigns `caches_[slot]` in the same order. Sizing
  (`kv_floor_shape`, `cells_bytes`, `kv_fits_after`, pool growth) is computed from the extended vectors, so the
  pool reserves the extra slots up front and `--kv-pool full` still means one whole conversation per lane.
- The prompt path takes the same slot-indexed `std::vector<SegKv>` (it already receives `caches_[][]`,
  `prompt.hpp:PromptPath::chunk`), so prompt and decode address identical slots.

### 6.2 Prefill-once

The prompt is embedded and read **once**; the extra passes reuse the chunk's rows rather than re-reading tokens:

1. `prefill_chunk` (`session_prompt.cpp`) already splits the prompt into `kChunk = 2048` pieces aligned to the
   canonical grid. For each piece:
   - Pass 0 visits every layer 0..51 as today (`PromptPath::chunk`), writing base slots. On entering `core_lb`,
     the residual rows are saved as **ANCHOR**; after `core_le - 1`, as **M**. Both are FP32 `[rows][6656]`.
   - Passes `p = 1..T-1` run the core visits only, over the same `rows` of the piece: entry at `core_lb`
     (reads ANCHOR, M), mixer before listed layers, LoRA deltas at the 7 targets, attention reading/writing
     **slot p** caches. The pass-p rows at position `q` attend to pass-p keys at positions `≤ q`: earlier
     prompt pieces were already written into pass-p caches by the same loop, and the current piece writes its
     own keys in the pass-p forward. This is a per-row causal loop, identical to running a 1-token decode
     through the pass-p core after prefill.
   - Coda layers 34..51 run once on the final pass's output. The chunk writes no head; `hist_` and the drafter's
     `draft_commit` are unchanged (drafter tap 25 reads the final visit).
2. Prompt-path implementation: `PromptPath::chunk` becomes a runner over a `LoopStep` list (the same
   `loop_steps(g, adapter, 0, n_layers)` schedule as decode) instead of an integer layer loop; the new
   entry/mixer/LoRA calls wrap the existing per-layer body. The prompt products' LoRA application needs the
   FP32 product rows staged (section 3 note).
3. Window rings: `ring_cells = window + kChunk = 4128` holds the window plus a whole chunk, and every visit has
   its own ring, so a pass-p ring never collides with pass-0's cells (this is why per-visit rings are required,
   not optional: pass 1's chunk rows would otherwise overwrite pass 0's keys at the same positions in one shared
   ring).
4. Chunk-width invariance: `loop_kernels` row products are fixed-order per row and independent of launch width
   (`include/basalt/model/loop/kernels.hpp` header), so a prompt read in one call or in pieces gives the same
   bits for the looped layers; the identity test in section 8 checks it greedily.

### 6.3 Decode-pass

- `Session::layers` (`session_forward.cpp`) iterates `loop_steps(g, adapter, l0, l1)` instead of `l = l0..l1-1`.
  `Session::kv_segs` takes the slot index (base layer or extra slot) so each visit's attention reads/writes its
  own cache; `attn_prep`/`attn_decode` are unchanged.
- Every decoded token runs all T passes before the head, so a decode window's rows write one cell per slot per
  position. Speculative windows (`spec 16`, up to `kRows = 16` rows) and batch windows go through the existing
  per-row/per-segment machinery; every batch slot owns its extra states (each `Session` has its own `caches_`).
- CUDA graphs: the capture covers the whole visit sequence; the graph key stays `(tree, head, rows)` because
  the adapter and pass count are immutable for a running engine (same rule as qwen4exp). The head is drawn from
  the final visit's residual.
- Drafter taps (`kTaps` layers 1, 13, 25, 37, 49): take tap 25 on `Visit::final` of layer 25 (end of its last
  pass), taps outside the core once. That is what the looped adapter's DFlash calibration must mirror.
- Save/restore: `save_cells`/`restore_cells` and `kv_back`/`kv_trim` iterate all slots (base + extra); a
  running-state checkpoint (`running_state`) includes the extra window rings (its `kChunk` lag bound is unchanged
  because every slot moves in lockstep by token). `disk_identity_extra` (`session_state.cpp:20`) appends the loop
  identity (adapter content hash + effective pass count, `Config::identity`) so a looped conversation is never
  restored into an unlooped engine or vice versa — implements the roadmap's disk-cache follow-up for
  museglimmer. `Session::info_words` reports pass count and core for operator visibility.
- Unlooped / 1-pass: `Config::on()` is false below 2 passes, `schedule()` returns each layer once, no extra
  slots are allocated, and the code takes the existing branches; the only added work at 1 pass is zero.

### 6.4 Rejected alternative: shared KV across passes

GLM-5.4 lets pass 2 borrow pass 1's sparse cache + window. For Glimmer that would save roughly the extra-slot KV
in section 7 (1.31 GiB at T=2), but it contradicts the shared core's per-visit-state contract (extra visits own
their state; batch slots, snapshots, checkpoints all index by slot) and would mean the looped attention attends
to keys produced by a different pass's projection. With the 5090 budget fitting per-visit state at T=2 and T=3
(section 7), v1 keeps per-visit caches. If a later memory pinch demands it, the borrow mode would be a shared-core
change behind a flag, not a museglimmer hook.

## 7. 5090 memory budget (pack 17.98 GiB, 4 lanes × 262K)

Card: RTX 5090, 32.6 GB reported. Baseline = the live `basalt-muse.service` serving settings
(`wiki/live-capabilities.md`, rows Glimmer/robert2): Amuse-Glummer 30B v1 NVFP4 pack, `spec 16`, `kv nvfp4`,
`vision dynamic`, `max-running 4`, `kv-pool full`, `max-context 262144`, `vram-reserve-mib 3000`; measured at idle
**27.1 GiB used / 5.0 GiB free**, with "weights 16.3 GiB (18.7 GiB process) + 4.6 GiB KV pool".

Per-lane and total KV, from `kernels.hpp:kv_cell_bytes` / `layer_kv` and `ring_cells` (`model.hpp`):

| Item | Formula | Per lane | × 4 lanes |
|---|---|---:|---:|
| Global layers (13), NVFP4 cell 144 B, K+V 288 B/pos | `13 × 288 × 262144` | 936.0 MiB | 3.66 GiB |
| Window rings (39), fp16 512 B/cell, K+V 1024 B/pos × `ring_cells = 4128` | `39 × 1024 × 4128` | 157.2 MiB | 0.61 GiB |
| **Base KV** | | **1093.2 MiB** | **4.27 GiB** |

That matches the measured 4.6 GiB pool once the fixed region (logits rows `16 × 202048 × 4 B = 12.3 MiB`/lane,
drafter rings) and pool granularity are added (≈ 4.5–4.6 GiB), so the model below is anchored to the live number.

Loop additions (core `[18, 34)`, 4 global + 12 window core layers; entry/mixer ranks 32, LoRA rank 16):

| Addition | Per lane | ×4 lanes | T=3 (×4 lanes) |
|---|---:|---:|---:|
| Extra KV, global slots `4 × (T-1) × 288 × 262144` | 288 MiB (T=2) | 1.125 GiB | 2.25 GiB |
| Extra KV, window rings `12 × (T-1) × 1024 × 4128` | 48.4 MiB (T=2) | 0.19 GiB | 0.38 GiB |
| **Extra KV subtotal** | **336 MiB** | **1.31 GiB** | **2.63 GiB** |
| Adapter tables (LoRA 123 MiB + entry 2.4 + 4 mixers 6.5, rank 16/32) | — | 0.13 GiB | 0.13 GiB |
| Prompt loop buffers: ANCHOR 52 MiB + M 52 MiB + loop scratch `ns+na` 104 MiB (+ tmp/part) | shared once | ~0.22 GiB | ~0.22 GiB |
| **Loop total** | | **~1.66 GiB** | **~2.98 GiB** |

Projected totals (4 lanes × 262144, `spec 16`):

| Configuration | Used (idle) | Free | Fits with `vram-reserve-mib 3000`? |
|---|---:|---:|---|
| Baseline (no loop) | 27.1 GiB (measured) | 5.0 GiB | yes (current service) |
| **Loop, core [18,34), T=2** | **~28.8 GiB** | **~3.4 GiB** | **yes** (1.7 GiB of headroom at current reserve) |
| Loop, core [18,34), T=3 | ~30.1 GiB | ~2.5 GiB | only with reserve ≤ 2000, or 3 lanes / 131K |
| Loop, core [14,40) 26 layers, T=2 | ~29.8 GiB | ~2.8 GiB | tight — increase reserve headroom or drop to 3 lanes |
| Loop, core [14,40) 26 layers, T=3 | ~32.1 GiB | ~0.5 GiB | **no** |

Consequences for the roadmap:
- T=2 with the 16-layer core is the only configuration that keeps the full 4 × 262K serving plus the 3000 MiB
  reserve; it is the default for Phase 3/4.
- T=3 is validated first with `--max-running 3` or `--max-context 131072` (core [18,34), T=3 extra KV at
  131K = 385 MiB/lane = 1.50 GiB for 4 lanes — similar to T=2 at 262K), then re-measured on the card at
  4 × 262K with the reserve lowered.
- The prompt loop buffers are one-time allocations in `PromptPath::bytes`; `attach_bytes`/`plan_memory` count
  them so a start that does not fit is refused with numbers, as today.
- Vision (`--vision dynamic`) stays host-staged and borrows the prompt path's buffers during image requests
  (`lend_encoder`); the loop buffers sit inside those bytes, so an image request parks 0.22 GiB more than before
  — no change to the idle budget.
- ComfyUI headroom: baseline leaves 5.0 GiB free and Krea images take ~12 GiB; at T=2 free drops to ~3.4 GiB, so
  ComfyUI image generation beside the looped Glimmer will not fit without stopping the service (same constraint
  as baseline, only tighter). Record this when the looped service is made live.
- If per-visit KV ever needs to be cut, the "borrow" alternative of section 6.4 would recover the 1.31 GiB of
  extra KV at T=2, at the cost of a shared-core change.

## 8. Implementation checklist (order the code lands; each step one commit on `loop/glimmer`)

1. **`loop_model_spec`** — museglimmer `Geometry` → `ModelSpec`: `n_layers=52`, `n_embd=6656`, `hc=1`,
   `min_core_lb=4`, `max_core_le=48`, the 8 targets of §3 (7 required + `self_attn.gate` behind the sweep flag),
   `target_at(layer, t)` true for every core layer, `nonzero_lora`.
2. **Layout** — `loop_extra_*`: extra KV slots per core layer (4 global + 12 window per extra pass);
   `layer_kv`/ring sizes, kv-floor, and `session_bytes` account for them (numbers in §7).
3. **Checkpoint wiring** — `loop_checkpoint_read` via the shared reader; `loop_adapter_upload` arena; folded
   gates from the reader; adapter hash + T into `ModelDesc::state_identity` (and `disk_identity_extra`).
4. **Decode forward** — run the visit list in `Session::layers`/`body`: per-visit KV slot pointers; LoRA delta on
   q/k/v (`x.qg` slices) before `attn_prep`, on `o` rows before `add_norm_pack`; MLP gate/up as two FP32 products
   on `Visit::lora >= 0` visits (fused path bit-identical otherwise), delta, SwiGLU, one bf16 round; `down` rows
   before `ffn_end`; entry/mixer kernels; `save_anchor`/`save_mprev`/`materialize`.
5. **Prompt path** — stage the target projections' FP32 rows on the loop route (the §3 named checkpoint), same
   visit list; prefill-once for pass 0; decode passes read their own slots.
6. **Graphs** — capture-safe loop visits (qwen4exp pattern); eager fallback if not captured.
7. **DFlash taps** — layer 25 tap = final visit (`Visit::final`); taps 1,13,49 outside the core unchanged.
8. **Save/restore** — session save/restore, snapshot carve, conversation store include the extra KV slots.
9. **Flags** — `--loop-adapter` / `--loop-passes` accepted by the museglimmer engine; models without hooks
   refuse; `--loop-passes 1` equals the unlooped path bit for bit.
10. **Tests** — the §9 suite; `ctest -R "loop|dec_commit_parity"` stays green.

## 9. Test plan

- **Host/core (already green):** `loop_schedule_test`, `loop_checkpoint_test` (71 checks), `loop_kernels_parity`,
  `qwen4exp_loop_session_test`, `dec_commit_parity`, `dec_commit_parity_loop` — 6/6 pass 2026-12-23 (ctest, robert2).
- **New museglimmer tests:**
  - `museglimmer_loop_spec_test` — Geometry → ModelSpec: bounds (4..48), 7+1 targets, `target_at`.
  - `museglimmer_loop_slots_test` — extra KV count per lane (T-1)×(4 global ×288 B×262144 + 12 window ×1024 B×4128)
    equals §7 (288 MiB + 48.4 MiB per lane at T=2); session-bytes delta = the same.
  - `museglimmer_loop_parity_test` — T=1 + zero-init adapter → logits hash == unlooped baseline; a synthetic
    adapter delta applied exactly once per target slice against an FP32 reference.
  - **Prompt vs decode agreement** — prefill-once then T passes by decode equals full T-pass recompute via the
    prompt path within rounding.
  - **Save/restore round-trip** with loop state (snapshot carve, conversation store).
- **GPU smoke:** load a zero-init T=2 adapter with the pilot config (4 × 262K, `vram-reserve-mib 3000`, check §7
  numbers against `nvidia-smi`), `basalt-bench --t conv,struct,prose -p 16384` smoke, no OOM.
- **Quality gate (Phase 4):** quality suite v2 against the reference, compared with the baseline rows in
  `looped-glimmer.md` (Amuse-Glummer KLD 0.5161 / top-1 77.90%; stock 0.04925 / 93.09%). Target: beat the tune's
  baseline, approach stock. Report per change; keep only what wins.
