# Basalt status — 2026-12-01

Where things stand after the pivot: **the local GLM fork (`basalt-src`, now archived at
`~/basalt-archive/`) is abandoned; upstream `main`'s `glm5next` is the GLM implementation going
forward.** The old fork's story lives on in `~/basalt-archive/notes/a7-phase2-status.md` and
`savant.md` — kept for the record and for the contribution-assessment notes at the bottom.

## Upstream GLM-5.3-Flash: the facts

- Upstream calls it `src/models/glm5next` (arch id `glm5next`, file architecture `glm5-next`).
  **It is an INDEPENDENT implementation** from the archived fork's `src/models/glm` — neither
  descends from the other.
- **NOT in the v0.6.0 release** (its `src/models/` has no glm5next; the README row is main-only).
  Running GLM needs a main build: 285 commits past v0.6.0 as of today; tip `7758b1ff`.
- Guide: `docs/models/glm-5-3-flash.md`. Pack conversion from Unsloth's GGUFs:
  `python3 tools/convert/convert.py --gguf <GLM-5.3-Flash-UD-...-00001-of-0000N.gguf> --out out.basalt`.
  No published pack. Their quality table (vs BF16 base 3.226): **UD-IQ1_S PPL 6.31, 69.35%
  top-1**; Q4_K_M 2.37, 92.75%; NVFP4 (`nvidia/GLM-5.3-Flash-NVFP4`) 2.41, 91.49%. NVFP4 is
  slightly WORSE than Q4_K_M on quality; its pack is 170 GiB and needs a base pack + the HF
  checkpoint. **UD-IQ1_S is the worst quant of the three but the only one whose sources are on
  this box** — the converted pack is at
  `/home/rich/Basalt-data/models/glm/GLM5.3-Flash-UD-IQ1_S-upstream.basalt` (86.9 GiB, matches
  upstream's documented byte size). Storage decision owed before chasing Q4_K_M/NVFP4.
- Their reference numbers: **RTX 5090 alone at 475 W, conv 16.6 / struct 16.8 / prose 19.0
  tok/s**, and their own analysis: "decode is host-bound on this pack: a token is 57.3 ms of wall
  time, 17.7 ms of it kernels". Two-card peer: +12.5% (5080 + 4070 Ti SUPER), residual named as
  "the per-block handshake … while the pass runs one stream and one block per window".
- Drafting on GLM **does not pay** upstream: `--spec 5` scores below `--spec 0` while the experts
  live in CPU RAM (the next-n row costs more than the token it predicts).
- Bench fixtures live in `data/bench/glm5-next` (looked up by the pack's file architecture).

## Production cutover (2026-12-01, complete and verified)

- **Driver 580.196.07 → 580.196.11** (same 580 LTSB branch; the 590 branch exists — 590.48.01+ —
  held back for now, one variable at a time).
- **Production binary: v0.5.6 → main tip build** (`~/basalt/basalt-main-7758b1ff-linux-x64`,
  packaged with `tools/package_release.py`, models `qwen4exp;qwen35;inkling2;glm5next`).
  Primary motive: main carries `b3c7beb5` "expert tier: one copy per promotion, not one per 1 MB
  piece" — the pinned-memory fix for the chronic GPU-drop pattern (see below). v0.5.6 stays in
  place as rollback: flip the unit's `WorkingDirectory` back and restart.
- **Config fixes main forced** (`~/basalt/basalt_config.json`, schema stays v2):
  `model-cache-mib` moved from `engine` to `server`; every multi-card model needs an explicit
  `"gpu-mode": "peer"`. `inkling2` had to be in `BASALT_MODELS` (production serves an Inkling-2
  model now — three models: qwen3.8-flash-next, qwen3.8-27b, inkling-2-mini).
- Verified: all three models registered, generation works end-to-end, dockers (decider/embedder/
  summariser on GPU 1) healthy. Unit still `disabled` at boot but proved it self-starts... it is
  enabled as of the 07:35 boot (it came up on its own after the hard bounce).
- One benign journal line: `model-cache-mib … this model has no such flag, skipped` — the
  top-level `resident-experts` key likewise; harmless, cleanup optional.

## The chronic GPU-drop diagnosis (GPU 0 falls off the bus)

- Signature: **17–21 days of clean uptime, then a `NV_ERR_GPU_IN_FULLCHIP_RESET` assertion storm**
  (`vaspace_api.c`, `_deviceTeardown`), ~200 fault signatures per boot, then GPU 0 is gone until a
  hard bounce. Boots Oct 23 / Nov 13 / Nov 30 / Dec 1 — each preceded by the storm.
- Uptime-correlated, not load-correlated → leak-class. **Prime suspect: the tier's pinned-memory
  duplication (production pinned ~44 GiB and re-homes experts continuously; fixed on main only).**
  Secondary: PCIe link instability — GPU 0 (`01:00.0`) trains **x8 of x16** on the Gen4 CPU slot
  (GPU 1 is deliberately x1, GPU 2 x4); the Blackwell fullchip-reset guide names ASPM/Gen5-style
  link drops and BIOS fixes as the class.
- Applied today: driver .11 + the main-build tier fix. **Stability clock starts now.**
- Available next: BIOS 2.A53 (2025-09-10) → **7E57v2A74 (2026-11-23, downloaded from MSI, on
  standby — not flashed)**; `pcie_aspm=off` and Gen4 forcing per the Blackwell guide if storms
  recur; `nvidia-bug-report.sh` + Xid capture on any recurrence.
- Board: MSI B840 GAMING PLUS WIFI (MS-7E57), BIOS AMI 2.A53. CPU: Ryzen 7 7700 (8C/16T, AVX-512).

## Bench result: upstream GLM on this box (2026-12-01)

UD-IQ1_S pack, `--gpu 0,2 --gpu-mode peer` (GLM caps at main + 1 peer — 3 cards refused), clean
box, production paused. Peer took 54 experts/layer; 170 in RAM, 64 on file; main card 0 homes +
26 copies.

| test | THIS BOX (2×5060 Ti) | upstream 5090 table | abandoned fork (same box) |
| --- | ---: | ---: | ---: |
| pp16384 | **28** | 23–25 | 6 |
| conv | **14.3** | 16.6 | 2.3 |
| struct | **18.6** | 16.8 | 2.4 |
| prose | **15.0** | 19.0 | 2.7 |

Prefill **beats the 5090 table**; decode lands at 79–111% of it — on tiered packs the CPU pool
dominates, and the box's Ryzen 7 7700 carries it further than expected. The fork's abandonment is
validated at 5.6–7.8×. Drafting stays off (upstream: it does not pay on tiered packs). GLM is
production-viable here today.

## Decision (2026-12-01, post-bench): GLM deferred

The bench was reconnaissance — "how far they'd got": **very far** (14–19 tok/s decode, prefill
beating their own 5090 table, on this box). Production config stays as-is (qwen ×2 + inkling);
Basalt swaps models on request, so GLM is a config edit away when wanted. Rich watches upstream;
revisit if glm5next moves (perf PRs, quality fixes) or the quant/storage decision changes
(Q4_K_M/NVFP4).

## Caveling-2-Mini drop-in (2026-12-02): pack built, validated

`caveman-so/caveling-2-mini` (HF) is a surgical fine-tune of Inkling-2-Mini: only the 168 BF16
attention projection tensors changed; experts, router, vision encoder, DSpark drafter are
byte-identical to base. Apache-2.0. The point is **effort-controlled reasoning**: 0.0–0.99 via
the chat template — xhigh keeps 100.5% of base accuracy with 43% fewer reasoning tokens (~1.7×
faster finished answers); low is faster still but gives up competition math (AIME −15). Vision
99.3% retention.

- Checkpoint: `~/Basalt-data/checkpoints/caveling-2-mini` (19 GB, HF).
- Pack: `/home/rich/Basalt-data/models/Caveling-2-Mini-NVFP4-MX8.basalt` (18.26 GiB) — built with
  the same `convert.py --checkpoint` route as the production Inkling pack; same arch (`inkling2`),
  same NVFP4/MX8 expert scheme, vision + drafter carried.
- Validated on GPU 1 alone (32768 ctx, images on): loads 17 GiB (10.4 card + 6.6 RAM), generates
  correctly — 17×23 → reasons, answers **391**; measured 22.1 tok/s decode, ~20 tok/s prefill on
  the tier-pooled single card.
- Inkling2 needs more card memory than the dockers leave on GPU 1: at 262144 ctx the spill plan
  refused 6.4 GiB short, at 8192 ctx 1.4 GiB short — validation ran with the containers stopped.
  **A production swap keeps the current GPUs 0,2 placement and its 262144 ctx.**
- Swap = one config model entry (path swap; keep the `inkling-2-mini` alias for a true drop-in or
  name it `caveling-2-mini`). The reasoning-effort knob rides the pack's chat template.

## Caveling vs Inkling A/B, round 3 (2026-12-02): mechanically graded

Same four-requirement prompt (keyset cursor paging, rowversion 409, diff-based line update,
per-requirement notes), max thinking, isolated dirs (the earlier rounds contaminated each other —
both sessions shared cwd `/home/rich`, and Inkling's "hallucinated ok from Rich" was its own
tool-echo misattributed as a user turn). Both models ALSO ignored the "no survey/no build" rule
(Inkling built a full project + WebFetched MS docs) — the round-3 run gave each a named output
dir instead.

Graded by building both projects with the box's .NET 9 SDK and running a 13-check behavioral
battery over SQLite (identical seed data incl. PlacedAt ties, cursor walk, diff update, garbage
cursor, foreign line id, delete):

| check | Caveling (`~/caveman`) | Inkling (`order-slice`) |
| --- | --- | --- |
| builds as delivered | ❌ 1-line fix (missing using) | ❌ 1-line fix (illegal private at namespace scope) |
| keyset walk: ties, cursor, no dupes/gaps, garbage→400 | ✅ 13/13 | ✅ after a documented provider-compat patch (its `Sum(decimal)` doesn't translate on SQLite; fine on SQL Server) |
| R2 rowversion → 409 | ⚠️ plumbing only — `IsRowVersion` + catch exist but the DTOs carry no token, so the catch can't fire | ⚠️ identical gap |
| R3 diff-based line update | ✅ **all three buckets correct; new lines survive** | ❌ **new (id-less) lines silently dropped** — the delete-sweep runs after the add loop and removes anything not in the payload's id set; deterministic, reproduced on reseed |
| foreign line id → 400 | ✅ | ✅ |

**Verdict: Caveling wins the decisive requirement.** Its diff update preserves data; Inkling's
loses it silently (a real data-loss bug on a PUT endpoint, 11/13 vs 13/13). Both share the R2
client-token gap and both needed a one-line build fix. Round-1/2's efficiency gap held too:
Caveling 886 reasoning chars vs Inkling 5,668 on the same prompt, 43% fewer output tokens, and
measurably higher draft acceptance (71.6% vs 60.0%) on identical engine/drafter.

## 4-way A/B, round 3 (2026-12-02): flash-next + 27B added

Same prompt, max thinking, output to per-model dirs. **Qwen flash-next** (`~/next`) wrote the most
sophisticated slice of the four: EF10/net10 target, ETag/If-Match concurrency (token deliberately
outside the DTO, traveling as HTTP ETag — including on the 409 body), shadow-property rowversion,
split-query-style page aggregates, per-requirement validation. Grading required the most mechanical
patching (5 documented: TFM net10→net8 for the local SDK, EF10→8 + Sqlite provider, EnsureCreated,
null-tolerant ETagEncode for SQLite's non-generated rowversion, a case-mismatch at one call site)
— after which **17/18 battery checks passed**, including a real concurrency cycle: stale If-Match →
409 + current state + fresh ETag → retry succeeds. (The one skip: happy-path If-Match matching is
untestable on SQLite — the provider cannot generate rowversion, NULL never equals a client token;
on SQL Server it works as written. The genuine-stale case was verified before the bypass.)

**Qwen 27B**: first load failed — peer mode needs 27.0 GiB on the main card (14.5 free beside the
resident flash-next tier). `gpu-mode: split` (the engine's own hint) loads it in 11.5 s. Lesson:
main's mandatory `gpu-mode` is per-model and peer is wrong for the dense-ish 27B.

The round-3 scoreboard so far: Caveling 13/13 (lean, correct), flash-next 17/18 with the strongest
R2 design (needs SDK/patching to verify locally), Inkling 11/13 with a real diff-update data-loss
bug. The 27B's battery is pending its rerun.

**Qwen 27B** (`~/27b`): net8/EF8, the only one with a real client token channel (RowVersion in the
upsert DTO + rowVersion query param on DELETE, consumed as a filtered re-SELECT that
distinguishes 404-deleted from 409-changed with the current state) and a DELETE that takes a
token. Grading needed two REAL bug fixes + the provider patches: (1) its `ApplyLineDiff` removed
lines from `order.Lines` while enumerating it — InvalidOperationException, 500 on every diff PUT
(the classic mutation-during-enumeration crash); (2) its connection-string config shipped a
SQL Server placeholder SQLite cannot parse; plus `IsRowVersion` → `IsConcurrencyToken` for
SQLite (store cannot generate the token). After fixes: **17/18 battery** — the one fail is the
stale-token rotation that SQLite cannot express (token never rotates, so sequential lost-update
protection cannot engage; on SQL Server it works as designed).

## Round-3 scoreboard (behavioral battery, SQLite harness)

| model | battery | build as delivered | R3 diff update | R2 concurrency design |
| --- | --- | --- | --- | --- |
| Caveling (26B IFT) | **13/13** | 1-line fix | ✅ correct, data-preserving | body-less: no client channel |
| Inkling 2 Mini | 11/13 | 1-line fix | ❌ **new lines silently dropped (data loss)** | no client channel |
| Qwen flash-next | **17/18** | 5 mechanical patches (net10/EF10 target) | ✅ correct | **ETag/If-Match — the strongest** (verified stale→409+fresh ETag) |
| Qwen 27B | **17/18** | 2 real bug fixes + provider patches | ✅ correct after enumeration fix | **full client token channel** (404-vs-409 discrimination) |

Readings: the two Qwens wrote the most production-shaped code (token channels, conflict bodies,
validation, 404-vs-409 discrimination) and needed the most build help; Caveling wrote the least
and the cleanest; Inkling's thoroughness keeps tripping into data-loss bugs. On raw decode all
four sit in the same engine band (~100–125 tok/s tiered, drafting on).

## Final lineup decision (2026-12-02): 27B dropped

The Simpson's round decided it: **no logic edge** (4/4 tie with caveling and flash-next on the
reasoning probe), slowest of the four (53–67 tok/s split-mode, 39% draft acceptance on final
answers, minutes-long turns), 59,406 output tokens on a prompt caveling answered in ~4,200, and
its generated code needed 2 real bug fixes. Deep reasoning escalates to the frontier tier instead
— that's what frontier models are for. **Production lineup: qwen3.8-flash-next (fast/rough) +
caveling-2-mini (deeper, code/correctness).** 27B removed from `basalt_config.json` (was
`gpu-mode: split`) and disabled in Atamaia; pack and config recipe retained on disk for a
reversible re-add. Inkling likewise removed/disabled earlier the same day.

**The meta-lesson, Rich's framing: GIGO.** The round-3 scores tracked prompt quality as much as
model quality — the same battery that caught Inkling's data-loss bug and flash-next's Q4 misread
also rewarded caveling's precision. Model choice matters less than a specification with verified
ground truth, mechanical grading, and traps that punish pattern-matching. Less is sometimes more.

## v0.6.1 released (2026-12-01) — checked here (2026-12-02)

**GLM-5.3-Flash is an official model in v0.6.1** (`glm5next` in the tag, `-DBASALT_MODELS=glm5next`) — 0.6.0 lacked it, which was half the reason we skipped that release. The other half is fixed too: the 0.6.0-era small-card memory regression (one-slot runs charged the 64-slot batch scratch + flat 128 MiB VMM margin) is fixed — scratch follows the run, margin is 2%-capped, and refusals name the largest fitting context. Also in: Inkling-class decode +13.1%, `--kv nvfp4` for inkling2, KDA state rollback for GLM drafting (the rewind-class bug our fork's D-list carried), sleep/wake endpoints, raw `/v1/completions`, ~30 hardening PRs. No config migrations — config stays v2.

**Smoke-tested here (v0.6.1 build, GPU 1, dockers paused):** the upstream-format GLM pack (86.9 GiB UD-IQ1_S, converted Dec 1) loads and generates correctly — coherent, accurate Simpson's explanation, 232 tokens. Speed caveat: with 78 GiB of experts and only ~55 GiB free RAM, most experts sit on the SSD tier → ~1.6 tok/s single-card SSD mode; the 2-card production pattern (main + peer + RAM tier) ran 101–115 tok/s in the bench. Known issues upstream declares: GLM is "a first pass", `--spec` not yet token-exact, no published pack (convert from Unsloth GGUFs — our converted pack works).

**Slots for a caveling server (2× RTX 5060 Ti 16GB, 32 GB RAM):** caveling is fully expert-resident in VRAM (~8 GiB/card + ~0.9 GiB RAM, measured) — the 32 GB RAM barely matters; the constraint is the shared KV pool (~11.5 GiB after weights, spare, prompt path, scratch, VMM margin). KV per position: 32 KiB fp16 / 18 int8 / 16 fp8 / **10 nvfp4**; the 40 sliding-window rings are a flat 84.5 MiB that never grows. Slots: **~5 at 128k ctx (int8/fp8), ~9 on nvfp4; ~2 at 262k ctx (int8/fp8), ~4 nvfp4.** Raw decode ~100+ tok/s single-slot fully resident (Inkling measured 132.7 on ai-02).

## Work queue

1. **Bench upstream GLM-5.3-Flash on this box** (pack ready; `basalt-bench --model
   …-upstream.basalt -t conv,struct,prose -p 16384 --gpu 0,1,2`). Needs production + dockers
   paused (~40 min: the pack's RAM tier needs the room production pins). Compare against the
   fork's abandoned numbers (2.3–2.7 tok/s peer era), Maya's, and upstream's 5090 table.
2. **Assess contributing the archived fork's work upstream** — the transferable pieces, mapped
   against what upstream itself names as its residual (the per-block handshake, one-stream/
   one-block-per-window): the A7 device-resident chain design, warp-per-row launch shapes, the
   parity-test discipline (oracle-backed per-kernel gates), the tier/OOM pricing lessons, the
   Q8_0-on-card weight pattern. Upstream merges AI-authored work (Codebuff co-authored commits).
3. Stability watch on the new production (storm recurrence = hardware/driver branch → bug report
   + the BIOS/ASPM mitigations).
4. GLM quality decision: if IQ1_S proves the concept, decide storage for Q4_K_M/NVFP4 packs.
5. GLM in production: add to `basalt_config.json` once benched — mind the RAM budget (GLM's tier
   wants ~44 GiB pinned; it cannot co-reside with Qwen's tier — swap or idle-sleep strategy).

## Ops quick reference

- Production: `basalt-ai-02.service` (systemd, disabled-at-boot but enabled as of Dec 1), binary
  `~/basalt/basalt-main-7758b1ff-linux-x64/bin/basalt` (v0.5.6 dir = rollback), config
  `~/basalt/basalt_config.json` (v2), key in `~/basalt/basalt.env`, :8000 OpenAI+Anthropic.
- GPU 1 dockers: `docker compose -f ~/docker-compose.yml up -d` (decider :8003, embedder :8004,
  summariser :8005).
- Upstream worktree: `~/basalt-upstream` (origin `github.com/jesdga95/basalt`, main `7758b1ff`).
  Build: `-DBASALT_MODELS=…` REQUIRED; executables land in `<root>/bin/`; CUDA 13.1 nvcc
  (`/usr/local/cuda-13.1/bin/nvcc`) for sm_120.
- GLM tests need a real-tokenizer pack; the tiny dev pack (`tools/convert/glm5next_tiny_pack.py`)
  has a stub tokenizer (engine loads it, `--eos-ids 0` needed, serve API refuses it — use the
  bench or a session test).
- Footguns: `pkill -f` patterns match your own task's cmdline; foreground `sleep` is blocked in
  the agent harness; the API key is visible in the serve process cmdline (`ps`-readable locally).

## Dec 5, 2026 — Qwen4-35B-A3B day (build → pack → eval → peer)

**Build**: main tip ecbc548c built (`qwen4exp,inkling2,glm5next`), smoke-tested, NOT deployed —
production still on 7758b1ff (Nov 30, 779 commits behind; tip fixes #1333 prompt-split KV,
#501 draft-window handoffs — swap pending Rich's call).
**Pack**: RadixArk NVFP4 self-converted + DFlash 2 folded → Qwen4-35B-A3B.basalt (43 GiB, 18
sections). GLM packs + source GGUFs deleted (263 GiB freed); glm5next stays compiled.
**Quality (solo GPU 1, kv int8, DFlash 2, seed 7)**: simpsons 100@high / 100@medium / 97@low /
~94@none (tokens 24,956 / 22,537 / 14,348 / 4,652). Beats flash-next's 85 at EVERY effort incl.
thinking off. Q4 trap clean at every level. logic-probe: 4/4@high, 3/4@low+none (P4 breaks
first — exact documented first-pass errors). Effort-curve + grading-semantics gotchas written
into ~/eval/*.md. EF battery pending (needs zcode-per-model session).
**Bench (basalt-bench, conv/struct/prose, -r 2, seed 7)**: sustained-150W + full RAM tier =
57 conv / 215 struct / 70 prose. First attempt (45/135/58) was RAM-starved (production held the
page-locked tiers → 4,512 experts on SSD) — rerun inside the downtime window. Published
5060 Ti conv/prose (124/130) not reproduced in either power config (struct EXCEEDS at 215-217);
their config provenance unclear. Open question, not chased.
**Power finding**: all 3 cards enforced at 150W = the card MINIMUM (default 180W). Deliberate —
Rich's heat mitigation. 180 vs 150 A/B: **zero decode difference** (decode never draws near the
cap). Cap is free; do not "fix". Power limits do not persist across reboots (no persistence
configured) — they return to boot config (150W) silently; fine.
**Peer experiment (the "not measured" row, now measured)**: solo GPU 1 vs peer 0,2, spec=0,
greedy, 6-prompt identity suite. Peer is **semantically clean** — every answer correct on both
paths ([5,4,3], B, 59.0 across all runs). But **bitwise parity does not hold — because solo
itself is not run-to-run deterministic**: same server, same prompt, same seed, greedy, back-to-back
calls diverge in tokens (phrasing drift, near-tie cascades), at kv int8 AND kv fp16, spec 0.
Doc's "greedy output is bitwise the same" claim fails at the kA3b shape on sm_120 (580.196.11).
Severity low (no semantic failures anywhere), but fixed-seed reproducibility is broken at this
shape → upstream issue candidate with clean repro (build ecbc548c4b; repro = 3× identical greedy
calls, diff tokens). Presumably per-shape kernels (atomics/split-K) — flash-next's shape passed
GREEDY IDENTICAL per PR 1203's bench.
**Window closed**: production back (port 8000, flash-next loading, peer pair), docker trio back,
GPU 1 at 150W, test servers killed. qwen4-35b-a3b pack + ~/Basalt-data/models/qwen4-35b-src/
(44G) retained on disk.
**Lineup question (open, for Rich)**: 35B beats flash-next on every quality measure tested at
solo-1-card; sustained decode 57 conv / 215 struct / 70 prose at 150W. Next step if wanted:
swap-pool trial in production config (peer, MTP drafter), EF battery via zcode session.

**Dec 5, 11:30 — TIP DEPLOYED + 35B ON THE ROSTER.** WorkingDirectory now
basalt-main-ecbc548c-linux-x64 (tip build, KV-pool slots rework); config adds qwen4-35b-a3b
(gpu 0,2 peer, kv int8, vision dynamic, ctx 262k). First swap-in 27.6s, answered via API.
Rollback = repoint WorkingDirectory to basalt-main-7758b1ff-linux-x64 AND remove the 35B config
entry (old binary can't read the kA3b pack) + daemon-reload + restart. Note: satellite loads
empty (cuda2=0.0) at rest for ALL models incl. flash-next — standing adaptive-placement
behavior, not a 35B regression. Rich drives the roster trial from the UI.

**Dec 5, later — DECISION: leave the 35B peer path as-is.** Rich's read (agreed): the model is
48h old; per-shape kernels mean per-shape maturity. Signals that the kA3b shape has matured in a
future release: (1) support-table peer row flips from "not measured" to numbers, (2) commits
extending #1293 beyond one card, (3) the "device-planned MoE tail is off" warning stops firing
in peer, (4) greedy-identity passes at this shape. Until then: roster trial proceeds as-is
(warning is cosmetic, semantically clean), upstream issue drafts (nondeterminism + peer-tail
gap) stay parked in this doc — filing them is still the one lever that accelerates those cycles,
whenever Rich wants.

## Dec 5, 16:20–16:32 — GPU 0 fullchip incident (forensically confirmed)

**Signature** (verbatim, journal): `NVRM: GPU lost from the bus [NV_ERR_GPU_IS_LOST]` +
`Failed GPU reg read : 0xffffffff` — card vanished from PCIe mid-serving, ~222k NVRM events
in 70s (interrupt storm), then `nvidia-modeset: ERROR: GPU:0: Error while waiting for GPU
progress` every 5s and `CUDA sees 0 of the N GPUs`. Rich hard-bounced (TOTAL power off) twice:
boot -1 re-wedged identically 8.3 min after cold boot; bounce #2 → current boot clean.

**Key facts**: day 4.3 of new stack (driver .11 + tier-pin fix) — stack did NOT prevent it.
**ENGINE-INDEPENDENT**: same drops happened under llama.cpp pre-basalt — the 150W cap was the
old mitigation (heat/power hypothesis), reduces frequency, does not fix. Total power off did
not prevent re-wedge → fresh trigger under serving load, not retained state. Suspects in
order: card power delivery/VRM, connectors/slot contact, PSU rail sag, BIOS PCIe/power mgmt.

**Maintenance plan (Rich, one window)**: reseat GPU 0 + inspect/check both PCIe power
connectors → cold boot → flash BIOS 7E57v2A74 (downloaded, MSI 2026-11-23) → verify.
**If it re-wedges after maintenance**: swap GPU 0/GPU 2 cards (isolate card vs slot), then
PSU, then binary A/B (rollback to 7758b1ff documented above) as last lever.
**Hygiene applied**: lightdm disabled (headless box; xrdp 3389 + SSH unaffected — verified);
amdgpu iGPU reset loop was CHRONIC (229 resets across the 4-day boot, unrelated to storm).
Watch: current boot uptime clock = the stability watch metric now. First new-stack fullchip
with journal forensics; signature is instant-comparable next time.
