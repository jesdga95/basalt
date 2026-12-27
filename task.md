# HY4.1 NVFP4 SM120 optimization task

## Objective
Measurably improve Hy4.1 NVFP4 inference on the single RTX PRO 6000 at 450 W. Keep C1 first, C12 throughput second, correctness and stability mandatory.

## Local-first operating rules
1. Use the local HY4.1 Flash VM endpoint (`http://192.168.0.123:8080/v1`) as the primary coding/review model before cloud/OpenCode models.
2. Use code-local tools, source, tests and existing model behavior; avoid external API cost unless local HY4.1 cannot answer a concrete implementation step.
3. Keep `request_v1.md` unchanged; re-read after compaction/restart/major implementation change.
4. Keep `optimization_progress.md` measured and concise; no report-only optimization work.
5. One hypothesis/change at a time. Build, correctness test, short benchmark, ABBA if promising, then keep/revert.
6. Preserve unrelated work; power stays 450 W; no PCIe-first work without evidence.
7. Remote durability: commit after every verified implementation/document step and push same day.

## Current phase
- Step 1: trace NVFP4 replay and host/device synchronization.
- Blockers: no Nsight Systems/Compute installed; build/source instrumentation is primary fallback.

## Task queue
- [x] Persist `request_v1.md` and `optimization_progress.md`.
- [x] Push dedicated branch `p16/opt-hy41-nvfp4-sm120`.
- [x] Trace `layer_replayed` and `moe_rows` source path.
- [ ] Quantify host work and graph/launch boundaries in one-layer decode.
- [ ] Rank dominant costs from trace/profile.
- [ ] Profile active NVFP4 grouped GEMM kernels with available metrics.
- [ ] Implement highest-value low-risk optimization.
- [ ] Correctness + C1/C4/C8/C12 ABBA benchmark.
- [ ] Use HY4.1 local model for code review of each patch; record model response and human-verified tests.
- [ ] Investigate FlashInfer only after Basalt kernel bottleneck is ranked.

## Evidence locations
- Native baseline: `/var/lib/basalt/bench-20261227/native.json` in guest.
- BetterBench: `/srv/llm-cache/hy41-betterbench/20261227-p16-vfio-c1c12*` on HP.
- Profiling: `profile/` inside this repo.

## TASK-QUESTION

Use this section for questions handed to browser/review agents. Keep each item evidence-linked and remove it only after recording the answer in `optimization_progress.md`.

- `TASK-QUESTION-001` — Is upstream issue `#4966` materially applicable to the active NVFP4/MXFP4 grouped resident path, rather than only STQ v8? Evidence needed: exact patch concept, target functions (`layer_replayed`, `moe_rows`, `ensure_dev_moe` equivalents), and a low-risk experiment. Source files: `src/models/hy4flash/session_moe.cpp`, `session_moe_prompt.cpp`. Browser/reviewer should compare the issue and current upstream source, not generic descriptions.
- `TASK-QUESTION-002` — Is there an installable Nsight Systems/Compute package matching this CUDA 13.5 toolkit and CachyOS/Ubuntu 26.04 guest without changing runtime/driver? Return exact package name, version, checksums/source, and whether `nv-nsight-sys` can profile the local service without root.
- `TASK-QUESTION-003` — Does FlashInfer `#6504` support the exact active NVFP4 grouped dimensions/layout and SM120 `compute_120a`/`compute_120f`; which candidate has no slow fallback on RTX PRO 6000? Do not recommend integration without a kernel-level C1/C4 parity benchmark.

Current blocker for browser research: none. Implementation/profiling continues independently.
