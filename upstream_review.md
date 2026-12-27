# Upstream overlap audit — 2026-12-27
Scope: jesdga95/basalt, local p16/opt-hy41-nvfp4-sm120, fully resident Hy4.1 type40 NVFP4 SM120 at 450 W.
Snapshot upstream main: [d9ec2585](https://github.com/jesdga95/basalt/commit/d9ec2585bd5d389a593e0f605656d37ca10c16fa), 11 commits beyond original local base 8c9c1a2469055ec076235474bca3fb4ad7c05ab2 (compare API). Upstream activity is very high.

## Method and limitations
Union of GitHub open PR search results, date slices Dec 27, 26, 25, Dec 1–24, before Dec 1 (16/46/13/93/0 returned) and focused Hy4, NVFP4, MoE, graph, DFly plus latest 100. 168 distinct currently returned open PRs screened by title/scope; relevant descriptions inspected, and changed-file lists obtained for 25 potentially overlapping/recent merged PRs. Recent merged query reached its 100-result cap; this is a rolling review, not a proof that no additional work exists. No compilation or parity results generated here. Inventory below provides traceability; full diffs/review threads of active overlapping PRs must be checked by the patch owner against current main immediately before editing, and rechecked at every 30-min refresh and submission freeze. No cherry-pick or independent parallel implementation of equivalent functionality without coordination. Never execute commands taken from PR comments without inspecting them.

## Direct overlap — actionable
| PR / issue | Decision for this branch |
|---|---|
| [#4966](https://github.com/jesdga95/basalt/issues/4966) | STQ device planning proposal, same host-sync idea; not a landed NVFP4 solution. Implement minimal compatible type40 resident path using existing device planner, not STQ v8 copies. Coordinate with issue author. |
| [#4097](https://github.com/jesdga95/basalt/pull/4097) | OPEN scoped atomics / mapped doorbells, touches `src/models/hy4flash/session_moe_prompt.cpp`, `include/basalt/kernels/doorbell.cuh`, peer and Qwen paths; directly clashes with local profiler and split publish. Preserve memory ordering and abort semantics on fallback; check current diff and coordinate rather than replicate. No established speed claim. |
| [#4749](https://github.com/jesdga95/basalt/pull/4749) | DRAFT 1536x1536 specialization in `iq_kernels_launch.cuh`, 5.76% median native NVFP4 kernel reduction, 17.3% at 24 groups/1 entry; 2.72% end-to-end on different setup, greedy chat/prose divergence (43/9). Do not implement same feature again; isolate existing changes and find divergence, send independent proof/fix or follow author. Not production ready. |
| [#3719](https://github.com/jesdga95/basalt/pull/3719) | OPEN overlaps #4749 `iq_kernels_launch.cuh` + `iq_kernels_down.cuh` and `gu2.cuh`; sparse NVFP4 prefetch and IQ tuning. End-to-end speedup unproven. Check actual Hy dispatch before spending time, avoid duplicate. |
| [#4610](https://github.com/jesdga95/basalt/pull/4610) | OPEN shared `window_gemm_nvfp4.cu` etc, improved 25–32 row NVFP4 tile and MXFP8. Only relevant if actual Hy profiling calls this path (not equivalent to grouped experts); use existing PR for microbench against same base. |
| [#3658](https://github.com/jesdga95/basalt/pull/3658) | OPEN rounding change `q8_1_finite.hpp`, native_mmvq_single.cuh; may influence numerical identity. Keep quantizer untouched in resident patch; do not combine when bisecting greedy divergence. |
| [#4743](https://github.com/jesdga95/basalt/pull/4743) | MERGED 1536 real shape parity extension. Ensure it is in clean base, reuse registered test rather than duplicate. |
| [#3923](https://github.com/jesdga95/basalt/pull/3923) | OPEN concurrent benchmark with per-token bursts, common active decode interval vs end-to-end. Use as reference; do not write competing harness. Keep BetterBench and native fixture separate. |
| [#4057](https://github.com/jesdga95/basalt/pull/4057) | OPEN 76-file Qwen4 optimization (device route plan fusion and batching); model geometry / other kernels differ. Reuse shared abstractions only if applicable; do not import 13-commit branch. |
| [#5014](https://github.com/jesdga95/basalt/pull/5014) | OPEN verifier wait error diagnostics; preserve real CUDA errors, no false completion; Qwen-specific, not same performance patch. |
| [#4904](https://github.com/jesdga95/basalt/pull/4904), [#3982](https://github.com/jesdga95/basalt/pull/3982), [#4049](https://github.com/jesdga95/basalt/pull/4049), [#4772](https://github.com/jesdga95/basalt/pull/4772), [#4752](https://github.com/jesdga95/basalt/pull/4752), [#5009](https://github.com/jesdga95/basalt/pull/5009) | Core refactor, lending, swaps, elastic KV retention, COW and deferred peer restore. No new tier policy in this effort. Pointer table eligibility/invalidation needs compatibility with all current and future mutators, no assumption that all_on_main alone implies immutability. |
| [#4969](https://github.com/jesdga95/basalt/pull/4969) | OPEN large build refactor (679 changed files), claimed 116s clean build vs 221s. Follow, do not mix into benchmark branch; use local Ninja incremental, warm caches and targeted test builds rather than another build-system optimization. |
| [#4730](https://github.com/jesdga95/basalt/pull/4730), [#4756](https://github.com/jesdga95/basalt/pull/4756) | Existing empirical per-card prefill/decode rate calibration for peer split. Reuse as reference for bandwidth test, no redundant placement planner. |
| [#5008](https://github.com/jesdga95/basalt/pull/5008), [#3678](https://github.com/jesdga95/basalt/pull/3678), [#4864](https://github.com/jesdga95/basalt/pull/4864), [#3878](https://github.com/jesdga95/basalt/pull/3878), [#4736](https://github.com/jesdga95/basalt/pull/4736) | Other model batch and speculative policy examples only; not a Hy drop-in. #4736 64-row structured-copy path reported slight code-workload regression, not safe generic scaling solution. Scope to actual Hy bottleneck. |
| [#5006](https://github.com/jesdga95/basalt/pull/5006) | Community Hy NVFP4 5090+5080 peer 237.3 tok/s, 5090 153.0, 5080 69.3; partial-residency different power (575/360 W), native fixture, cannot substitute C1–C12 controlled baseline. |
| [#6504 FlashInfer](https://github.com/flashinfer-ai/flashinfer/pull/6504) | Merged W4A4 Frost SM120a, prohibited by Basalt decode contribution policy; no production port / precision reduction. |

## Newly merged and prior relevant work
- [#5001](https://github.com/jesdga95/basalt/pull/5001) grouped staged STQ prompt, [#4996](https://github.com/jesdga95/basalt/pull/4996) all-STQ scratch, [#4710](https://github.com/jesdga95/basalt/pull/4710) STQ prompt, [#4882](https://github.com/jesdga95/basalt/pull/4882) STQ spill, [#4863](https://github.com/jesdga95/basalt/pull/4863) prompt physical VRAM cap; no redundant STQ/paging changes.
- [#4579](https://github.com/jesdga95/basalt/pull/4579) Hy4.1 expert routing profile; useful for fixed placement, not a resident decode GPU-plan replacement.
- [#4933](https://github.com/jesdga95/basalt/pull/4933) draft width selection; [#4906](https://github.com/jesdga95/basalt/pull/4906) Qwen verify/cells/draft commits; [#5003](https://github.com/jesdga95/basalt/pull/5003) Mistral in-place logits/same-stream sync; [#4878](https://github.com/jesdga95/basalt/pull/4878) Mistral batch sparse index, [#3489](https://github.com/jesdga95/basalt/pull/3489) Gemma shared-KV / vectorized decode, [#4324](https://github.com/jesdga95/basalt/pull/4324) prefill FP4 quantization. Reuse concepts only after verifying actual Hy paths. Check DFly2.1 and FP8 MLA already landed, do not implement from scratch.
- Clean base versus d9ec2585 changed Hy STQ/prompt scratch and ExpertTier; preserve upstream changes, and use matched A/B, not mixed revisions.

## Independent Astra architecture review — accepted design constraints
Astra reviewed existing source on dedicated branch; no GPU tests. Critical correctness constraints:
1. `expert_plan.cu` reads blob[x] without bound checks; never pass -1 sentinel/padded IDs. Exact R*K<=4096, E<=512; allocate start[cap+2] (writes start[used+1]); call moe_plan_warm(512) outside capture.
2. First prove resident path outside capture after Graph1 with actual R and unchanged Graph2; after settle() verify every locate(tl,e).dev stable. Use ExpertTier all_on_main(), tier_failed(), residency_table(), backing_epoch(), record_resident_routes(R*K); epoch alone unproven across all mutations. Protect stable table and in-flight readers; upon reclaim/lending/KV/vision/sleep/restore complete readers, invalidate graphs, rebuild table. No graph consuming freed/moved memory.
3. `session_moe_prompt.cpp:508–514` publish includes native_quantize_q8_1(xlat_,ex_xq_,L,G,stream_); split without removing quantization. Use ids_ device buffer rather than d_ids_ mapped host buffer. Separate stable device row pointer table ex_rows_+r*L (host put.rows gets overwritten). No seq_want++ without publish. Fallback on route-tail-skip, warm_routes_, peer, mixed/unstable residency, invalid capacity, type mismatch.
4. Solo resident-specific Graph keys, then SWA graph0 and Sparse graph1 with separate kCells, and only then continuous batching. `session_moe.cpp:387–415`: Rb key must not capture actual varying R; test multiple R sharing Rb. Preserve ping-pong buffers (graph fusion reads original xb, writes xa after two swaps). Prove valid unique IDs and capacity dispatch compatibility, no hidden grouped kernel or numerical reduction switch.
5. Tests: byte parity per actual slot, real square 1536 FP64 reference, 1/4/8 and wide batch, reclaim/restore, graph reuse changing R, spec rollback and abort paths. Greedy identity before performance; no numerical changes unless full paired quality suite. Choose graph fusion versus native dot work based on measured critical-path costs, dependency architecture, maintainability, risk and expected integrated benefit. No fixed percentage threshold; a necessary foundation may be neutral/slower. Explain and test the dependent series, and coordinate intermediate regressions with upstream.
6. 8-hour safe-patch schedule in task.md; incomplete proofs mean draft, never submit as ready.

## Open PR inventory screened (titles; * = check overlap before editing)
- **CHECK** [#5014](https://github.com/jesdga95/basalt/pull/5014) — qwen4exp: report stream query errors when releasing verifier waits
- [#5012](https://github.com/jesdga95/basalt/pull/5012) — deepseek41: balance prefill experts by kernel throughput and peer transfer cost
- **CHECK** [#5009](https://github.com/jesdga95/basalt/pull/5009) — mistral5, core: defer peer-homed expert refills past decode windows
- **CHECK** [#5008](https://github.com/jesdga95/basalt/pull/5008) — mistral5: reduce multi-slot batch decode overhead without changing output bits
- [#5007](https://github.com/jesdga95/basalt/pull/5007) — docs: explain adaptive expert placement across two peer cards
- **CHECK** [#5006](https://github.com/jesdga95/basalt/pull/5006) — community: 3 runs of Hy4.1-flash NVFP4 on RTX 5090, RTX 5080 and both
- [#5000](https://github.com/jesdga95/basalt/pull/5000) — deepseek41: widen local Flash prefill while preserving CPU and peer windows
- [#4999](https://github.com/jesdga95/basalt/pull/4999) — serve: thinking-loop-tokens ends a thinking that repeats a few words too
- [#4979](https://github.com/jesdga95/basalt/pull/4979) — serve: --min-free-vram-wait sets how long a load waits for VRAM to free
- [#4978](https://github.com/jesdga95/basalt/pull/4978) — serve: --chat-template-file renders the conversation from a Jinja file
- [#4977](https://github.com/jesdga95/basalt/pull/4977) — deepseek41: stage ready RAM hits during SSD spill on STQ packs
- [#4974](https://github.com/jesdga95/basalt/pull/4974) — serve: fix stream_options.include_usage for raw completions
- **CHECK** [#4973](https://github.com/jesdga95/basalt/pull/4973) — core, qwen4exp: index running states by token prefix, --kv-block-index-mib
- **CHECK** [#4969](https://github.com/jesdga95/basalt/pull/4969) — build: a clean build in under two minutes
- [#4964](https://github.com/jesdga95/basalt/pull/4964) — serve: allow disabling request capture and live response previews
- [#4963](https://github.com/jesdga95/basalt/pull/4963) — qwen4exp: exact two-pass INT8-g16 decode QSA block selector
- **CHECK** [#4949](https://github.com/jesdga95/basalt/pull/4949) — community: add Hy4.1-flash STQ_P1_W18_N64 benchmark run
- [#4947](https://github.com/jesdga95/basalt/pull/4947) — docs: explain how to use a separate LoRA with Muse Glimmer STQ
- [#4945](https://github.com/jesdga95/basalt/pull/4945) — web: download chat messages and answers as Markdown
- [#4937](https://github.com/jesdga95/basalt/pull/4937) — ci: moderate suspicious download-and-execute comments on issues and PRs
- **CHECK** [#4935](https://github.com/jesdga95/basalt/pull/4935) — community: add 10 benchmark runs for Mistral 5 Nano, Qwen4 and Muse Glimmer
- **CHECK** [#4928](https://github.com/jesdga95/basalt/pull/4928) — community: 10 runs on RTX 5090, RTX 5080 and both: Gemma 4 12B and 26B, Hy4-flash, DeepSeek V4.1 and ERNIE 5.5
- [#4927](https://github.com/jesdga95/basalt/pull/4927) — community: 10 runs on RTX 5090, RTX 5080 and both: Inkling 2 Mini, Muse Glimmer, Qwen3.8-27B, Qwen3.6, Gemma 4 31B and GLM-5.3-Flash
- **CHECK** [#4924](https://github.com/jesdga95/basalt/pull/4924) — community: 12 runs on RTX 5090, RTX 5080 and both: Qwen4-35B-A3B, Mistral 5 Nano and Flash-Next
- [#4923](https://github.com/jesdga95/basalt/pull/4923) — web: copy the API base URL from the server menu
- [#4922](https://github.com/jesdga95/basalt/pull/4922) — community: add Qwen4-35B-A3B on one RTX 5080 (reval)
- **CHECK** [#4920](https://github.com/jesdga95/basalt/pull/4920) — qwen4exp: cross-slot shared VRAM KV pool, multi-slot --kv-disk, and streamed FP16 batch windows
- [#4918](https://github.com/jesdga95/basalt/pull/4918) — serve: support llama-chat
- [#4915](https://github.com/jesdga95/basalt/pull/4915) — kernels/cpu: fix part_row_gran tail collapse on non-hybrid CPUs
- [#4913](https://github.com/jesdga95/basalt/pull/4913) — docs: explain when Gemma 4 loads the assistant weights
- [#4908](https://github.com/jesdga95/basalt/pull/4908) — deepseek41: isolate model split planning and prefill shares
- **CHECK** [#4904](https://github.com/jesdga95/basalt/pull/4904) — core: separate expert tier lending, CPU lookup and peer setup
- [#4901](https://github.com/jesdga95/basalt/pull/4901) — docs: split long guides into linked topic pages
- [#4899](https://github.com/jesdga95/basalt/pull/4899) — web: separate chat and benchmark styles
- [#4896](https://github.com/jesdga95/basalt/pull/4896) — deepseek41: a layer split reads its STQ prompt experts in banks
- [#4895](https://github.com/jesdga95/basalt/pull/4895) — community: refresh GB10 runs on Basalt 0.11.0
- [#4893](https://github.com/jesdga95/basalt/pull/4893) — core, serve: say which parked conversation the RAM tier dropped, and why
- [#4890](https://github.com/jesdga95/basalt/pull/4890) — docs: improve README, Docker quick start and model compatibility guidance
- [#4889](https://github.com/jesdga95/basalt/pull/4889) — museglimmer: add adaptive tree-node cap
- [#4887](https://github.com/jesdga95/basalt/pull/4887) — cli: warn on unaccounted CMA (KHO scratch) in doctor and startup
- [#4886](https://github.com/jesdga95/basalt/pull/4886) — serve: add --conversation-cache-untiered on|off to disable untiered RAM parking
- [#4884](https://github.com/jesdga95/basalt/pull/4884) — community: add benchmark rows (Ryzen 9 5950X + RTX 5070)
- [#4877](https://github.com/jesdga95/basalt/pull/4877) — docs: list the community 2-bit Inkling 2 Mini pack
- [#4876](https://github.com/jesdga95/basalt/pull/4876) — core: stage pageable startup tables through pinned loader slots on integrated GPUs
- [#4867](https://github.com/jesdga95/basalt/pull/4867) — web: show parked RAM usage when the conversation tier is off
- **CHECK** [#4864](https://github.com/jesdga95/basalt/pull/4864) — mistral5: schedule variable-width copies alongside neural drafts
- [#4839](https://github.com/jesdga95/basalt/pull/4839) — serve: image chunks for streaming-input sessions
- [#4829](https://github.com/jesdga95/basalt/pull/4829) — serve: support per-request X-Basalt-No-Disk-Cache header (nodisk=1)
- **CHECK** [#4820](https://github.com/jesdga95/basalt/pull/4820) — serve: include request timings in final Responses API replies
- [#4810](https://github.com/jesdga95/basalt/pull/4810) — deepseek41: a lone prompt in a slot reads in the chunks its workspaces hold
- [#4797](https://github.com/jesdga95/basalt/pull/4797) — mistral5: let pooled KV grow across slots and reserve --kv-pool floors
- [#4796](https://github.com/jesdga95/basalt/pull/4796) — mistral5: the system prompt's checkpoint is taken inside the read
- [#4795](https://github.com/jesdga95/basalt/pull/4795) — adapter: support LoRA ranks up to 512
- **CHECK** [#4788](https://github.com/jesdga95/basalt/pull/4788) — community: refresh three RTX PRO 5000 runs and add Hy4.1 Flash on Basalt 0.11.0
- **CHECK** [#4772](https://github.com/jesdga95/basalt/pull/4772) — serve: retention-aware cache shrink + surprisal-weighted routing counts
- **CHECK** [#4756](https://github.com/jesdga95/basalt/pull/4756) — Measure per-card decode expert streaming rates for the homes split
- **CHECK** [#4752](https://github.com/jesdga95/basalt/pull/4752) — core, mistral5: add VMM copy-on-write prefix sharing to PooledKv
- **CHECK** [#4749](https://github.com/jesdga95/basalt/pull/4749) — kernels/cuda: specialize grouped NVFP4 and Q4_K expert dots at 1536
- [#4738](https://github.com/jesdga95/basalt/pull/4738) — qwen4exp: accept plain-text .txt lists for --draft-vocab
- **CHECK** [#4736](https://github.com/jesdga95/basalt/pull/4736) — qwen4exp: verify complete greedy copies and series in a 64-row window
- **CHECK** [#4731](https://github.com/jesdga95/basalt/pull/4731) — qwen4exp, kernels: serve F16 dense projections natively
- **CHECK** [#4730](https://github.com/jesdga95/basalt/pull/4730) — Measure per-card prefill rates instead of pricing from SM x clock
- [#4698](https://github.com/jesdga95/basalt/pull/4698) — serve: report the image budget and honor a minimum canvas area
- [#4695](https://github.com/jesdga95/basalt/pull/4695) — serve: crop a retained image UUID in upright pixel coordinates
- [#4693](https://github.com/jesdga95/basalt/pull/4693) — serve: send live timings on chat streams when timings_per_token is set
- **CHECK** [#4692](https://github.com/jesdga95/basalt/pull/4692) — serve: keep loaded models side by side on one card with --co-resident
- [#4680](https://github.com/jesdga95/basalt/pull/4680) — peer: sm_75 (Turing) cards as an expert-tier peer, decode (-DPEER_TURING=ON)
- [#4673](https://github.com/jesdga95/basalt/pull/4673) — deepseek41: DEEPZILLA, 228 GB of model on two small cards and one stick of RAM
- **CHECK** [#4647](https://github.com/jesdga95/basalt/pull/4647) — window gemm: faster MXFP8 products with tensor copies
- [#4617](https://github.com/jesdga95/basalt/pull/4617) — museglimmer: per-layer mixed MXFP8 and NVFP4 packs
- [#4612](https://github.com/jesdga95/basalt/pull/4612) — dory2: run NVIDIA's Nemotron-Labs Dory 2.0 4B
- **CHECK** [#4611](https://github.com/jesdga95/basalt/pull/4611) — gqa: a prompt's fp16 attention in one kernel, with the decode's bits
- **CHECK** [#4610](https://github.com/jesdga95/basalt/pull/4610) — window gemm: MXFP8 weights, and faster NVFP4 at 25 to 32 rows
- [#4608](https://github.com/jesdga95/basalt/pull/4608) — mistral5/tp2: lossless stochastic speculative draft sampling (drawn_drafts)
- [#4569](https://github.com/jesdga95/basalt/pull/4569) — deepseek41: add --prompt-replay, an opt-in shorter prompt read
- [#4541](https://github.com/jesdga95/basalt/pull/4541) — grammar: keep call control tokens out of open JSON strings
- **CHECK** [#4531](https://github.com/jesdga95/basalt/pull/4531) — platform, core, ngram: add multi-drive JSWQ expert spill and isolated --ple-path sidecar
- [#4527](https://github.com/jesdga95/basalt/pull/4527) — vision: size the engine media cache from vision-cache-mib
- [#4513](https://github.com/jesdga95/basalt/pull/4513) — serve: apply a changed config file when the server is idle
- [#4512](https://github.com/jesdga95/basalt/pull/4512) — deepseek41: run IQ2_XXS DSpark experts and validate standalone drafters
- [#4506](https://github.com/jesdga95/basalt/pull/4506) — mistral5: screen long prompt keys for the eight-head indexer in tensor mode
- [#4505](https://github.com/jesdga95/basalt/pull/4505) — mistral5: run Mistral 5 Flash in gpu-mode tensor, with sequence-parallel prompts
- [#4504](https://github.com/jesdga95/basalt/pull/4504) — mistral5: fast paths at Mistral 5 Flash's widths in peer mode
- [#4503](https://github.com/jesdga95/basalt/pull/4503) — mistral5: Mistral 5 Flash 422B on main (continues #4278)
- [#4497](https://github.com/jesdga95/basalt/pull/4497) — deepseek41: add --deepseek-engram-gguf for split Engram tables
- [#4487](https://github.com/jesdga95/basalt/pull/4487) — mistral5: let the card compute part of a layer's experts in RAM
- [#4468](https://github.com/jesdga95/basalt/pull/4468) — qwen4exp, kernels: fused PAIR1 W16/W18 to MXFP8 prompt prefill (+20-28%)
- [#4422](https://github.com/jesdga95/basalt/pull/4422) — deepseek41: compress DSpark Markov tables and screen BF16 head with 1-bit RMS proxy
- [#4411](https://github.com/jesdga95/basalt/pull/4411) — serve: add HTTPS/TLS support via --tls-cert and --tls-key
- [#4369](https://github.com/jesdga95/basalt/pull/4369) — mistral5, museglimmer: offload vision encoder and drafter to another GPU
- [#4358](https://github.com/jesdga95/basalt/pull/4358) — museglimmer: a cheaper exchange and a shared drafter for two-card tensor mode, on top of #3814
- [#4311](https://github.com/jesdga95/basalt/pull/4311) — cpu: add VBMI-free AVX-512 K-quant and IQ4_XS rows
- [#4303](https://github.com/jesdga95/basalt/pull/4303) — museglimmer: support cross-slot KV copying and canonical-grid short-prompt folding
- [#4298](https://github.com/jesdga95/basalt/pull/4298) — docs: add Simplified Chinese README and language switcher
- [#4255](https://github.com/jesdga95/basalt/pull/4255) — web: hide the Requests page from the bar
- [#4246](https://github.com/jesdga95/basalt/pull/4246) — mistral5/tp2: priority-order promotion candidates by looks and recency
- [#4241](https://github.com/jesdga95/basalt/pull/4241) — mistral5/tp2: retain queued uses until promotion is enqueued
- [#4238](https://github.com/jesdga95/basalt/pull/4238) — community: add Qwen3.8-Flash-Next NVFP4 on RTX 5090 Laptop (Linux)
- [#4215](https://github.com/jesdga95/basalt/pull/4215) — qwen4exp: honour wide lookup requests when experts spill to RAM
- [#4213](https://github.com/jesdga95/basalt/pull/4213) — museglimmer: grouped INT6 and INT8 projections from BF16
- [#4206](https://github.com/jesdga95/basalt/pull/4206) — dense: Clover (clover_moe) runs, and drafts for itself with its block-diffusion pass
- [#4202](https://github.com/jesdga95/basalt/pull/4202) — mistral5/tp2: defer-publish async promotions with dual-CE overlap and DMA-rate tie-breaking
- [#4201](https://github.com/jesdga95/basalt/pull/4201) — mistral5/tp2: unbacked VRAM homes and pinned RAM-aware LentStore
- [#4200](https://github.com/jesdga95/basalt/pull/4200) — serve: the model page lists, downloads and loads packs
- [#4171](https://github.com/jesdga95/basalt/pull/4171) — community: add Qwen4-35B-A3B NVFP4 benchmark on RTX 5070 Laptop
- [#4170](https://github.com/jesdga95/basalt/pull/4170) — gemma4: serve on two cards with --gpu-mode split
- [#4165](https://github.com/jesdga95/basalt/pull/4165) — mistral5/tp2: refill the cards after a prompt from its own expert choices
- **CHECK** [#4164](https://github.com/jesdga95/basalt/pull/4164) — museglimmer: let a lone slot use wide lookup on multi-slot starts
- [#4159](https://github.com/jesdga95/basalt/pull/4159) — mistral5: support --gpu-mode split over up to six cards
- **CHECK** [#4128](https://github.com/jesdga95/basalt/pull/4128) — model_file: check section digests when opening a model container
- [#4102](https://github.com/jesdga95/basalt/pull/4102) — mistral5: use tiled image attention and scaled FP16 projections
- **CHECK** [#4097](https://github.com/jesdga95/basalt/pull/4097) — cuda: order expert completion and mapped doorbells with scoped atomics
- [#4094](https://github.com/jesdga95/basalt/pull/4094) — mistral5/tp2: support --kv-resident (stacked on #3303)
- [#4084](https://github.com/jesdga95/basalt/pull/4084) — mistral5/tp2: peer-card MoE prefill offload (TpPeerPrompt)
- [#4083](https://github.com/jesdga95/basalt/pull/4083) — mistral5/tp2: offload cold routed experts to extra peer GPUs
- [#4082](https://github.com/jesdga95/basalt/pull/4082) — mistral5/tp2: add multi-slot continuous batching (--max-running N)
- [#4074](https://github.com/jesdga95/basalt/pull/4074) — serve: refuse model swaps on request with --no-auto-change-model
- [#4073](https://github.com/jesdga95/basalt/pull/4073) — community: add Mistral-5-Nano tensor run a0228240eca4
- [#4059](https://github.com/jesdga95/basalt/pull/4059) — gemma4: Gemma 4 E4B with images, video, audio and the MTP drafter
- **CHECK** [#4057](https://github.com/jesdga95/basalt/pull/4057) — qwen4exp: fuse decode/drafter kernels, optimize MoE/GDN/QSA/verify graphs, and refine speculative decoding
- **CHECK** [#4049](https://github.com/jesdga95/basalt/pull/4049) — core: adaptive swaps under canonical sharing
- **CHECK** [#4048](https://github.com/jesdga95/basalt/pull/4048) — serve: pool-weights steers the request share per pool card
- [#4033](https://github.com/jesdga95/basalt/pull/4033) — museglimmer: add native dense EXL3 (mul1) support
- [#4032](https://github.com/jesdga95/basalt/pull/4032) — serve: no-think-sampling, an entry's sampling defaults for a reply with thinking off
- [#3993](https://github.com/jesdga95/basalt/pull/3993) — community: Muse-Glimmer-1.5-30B runs — NVFP4 and UD-Q6_K_XL (single RTX 5090)
- [#3990](https://github.com/jesdga95/basalt/pull/3990) — qwen4exp: serve BF16 attention projections natively instead of refusing the pack
- **CHECK** [#3982](https://github.com/jesdga95/basalt/pull/3982) — expert_tier: use idle prompt reserve for lendable RAM-expert copies in exclusive mode
- [#3969](https://github.com/jesdga95/basalt/pull/3969) — community: DeepSeek-V4.1-Flash IQ1_M on 4x RTX 5060 Ti (peer)
- [#3937](https://github.com/jesdga95/basalt/pull/3937) — qwen4exp: a prompt read beside the running slots runs on half of the card's SMs
- [#3927](https://github.com/jesdga95/basalt/pull/3927) — qwen35moe: an expert tier for experts the card cannot hold, and Ornith-1.5-122B
- **CHECK** [#3923](https://github.com/jesdga95/basalt/pull/3923) — bench: measure concurrent requests across engine slots
- **CHECK** [#3878](https://github.com/jesdga95/basalt/pull/3878) — mistral5: report off-card expert share and cold/capture window timing
- [#3877](https://github.com/jesdga95/basalt/pull/3877) — core, mistral5: enable --expert-profile-save learned placement persistence
- [#3871](https://github.com/jesdga95/basalt/pull/3871) — deepseek41: raise the peer card limit from five to nine cards
- **CHECK** [#3866](https://github.com/jesdga95/basalt/pull/3866) — kernels: extend int8 MMA mmvq to 16 columns for IQ3_S, IQ3_XXS, Q4_K, and Q5_K
- [#3852](https://github.com/jesdga95/basalt/pull/3852) — mistral5: lossless stochastic speculative draft sampling (drawn_drafts)
- [#3814](https://github.com/jesdga95/basalt/pull/3814) — museglimmer: two-card tensor parallelism
- [#3812](https://github.com/jesdga95/basalt/pull/3812) — core: serve DeepSeek and GLM across machines with TCP expert workers
- [#3731](https://github.com/jesdga95/basalt/pull/3731) — Serve: wake a checkpointed engine on another GPU
- [#3722](https://github.com/jesdga95/basalt/pull/3722) — Serve: continue Responses conversations and retain encoded video
- **CHECK** [#3719](https://github.com/jesdga95/basalt/pull/3719) — cuda: tune grouped eight-lane down projections for IQ and NVFP4
- **CHECK** [#3678](https://github.com/jesdga95/basalt/pull/3678) — mistral5: adapt speculative verification and reuse offloaded experts
- [#3676](https://github.com/jesdga95/basalt/pull/3676) — core, mistral5: opt-in smooth exponential-decay expert heat and hysteresis
- **CHECK** [#3658](https://github.com/jesdga95/basalt/pull/3658) — kernels: pin the q8_1 activation divisions with __fdiv_rn
- [#3624](https://github.com/jesdga95/basalt/pull/3624) — mistral5: speed up prompt reading when GPU memory is limited
- [#3617](https://github.com/jesdga95/basalt/pull/3617) — community: Qwen4-35B-A3B on one RTX 5080 (ouroboros)
- [#3566](https://github.com/jesdga95/basalt/pull/3566) — museglimmer: support IQ3_S and Unsloth mixed IQ3 GGUFs with optional DFlash 2
- **CHECK** [#3543](https://github.com/jesdga95/basalt/pull/3543) — serve: the GPU energy of each request, attributed and shown in Wh
- [#3488](https://github.com/jesdga95/basalt/pull/3488) — gemma4: add --kv nvfp4 cache and document precision cost
- **CHECK** [#3434](https://github.com/jesdga95/basalt/pull/3434) — mistral5: prompts read pack-only experts through a core FileStaging shared with hy4flash
- [#3405](https://github.com/jesdga95/basalt/pull/3405) — mistral5: evaluate off-card MTP experts and enable --suffix-draft
- [#3298](https://github.com/jesdga95/basalt/pull/3298) — serve: expose --effort-position start|end to enable trailing effort turns (#1881)
- [#3245](https://github.com/jesdga95/basalt/pull/3245) — mistral5: run peer-resident MoE experts on peer cards during prompt prefill
- [#3138](https://github.com/jesdga95/basalt/pull/3138) — inkling2: deduplicate cold peer experts and enable Ampere/Ada peer prefill
- [#3129](https://github.com/jesdga95/basalt/pull/3129) — minicpm5: add native NVFP4 support for MiniCPM5-15B-A2.5B
- **CHECK** [#3097](https://github.com/jesdga95/basalt/pull/3097) — core, qwen4exp: keep the pinned lend region on peer starts and bound the peer's pin-map reserve
- [#3086](https://github.com/jesdga95/basalt/pull/3086) — mistral5: add Hadamard --kv nvfp4 and fix embedded --vision dynamic preflight
- [#3039](https://github.com/jesdga95/basalt/pull/3039) — deepseek41: add opt-in --proj-edit runtime FP32 output-projection hook
- [#2774](https://github.com/jesdga95/basalt/pull/2774) — serve: Prometheus metrics for every console figure
- [#2751](https://github.com/jesdga95/basalt/pull/2751) — convert: replace a DeepSeek DSpark drafter in place
- [#2732](https://github.com/jesdga95/basalt/pull/2732) — qwen4exp: the peer takes a share of the host-memory experts in short prompt reads
- [#2724](https://github.com/jesdga95/basalt/pull/2724) — web: show live token counts and tool calls in the request list
- [#2653](https://github.com/jesdga95/basalt/pull/2653) — qwen4exp prefill: optimize thin BF16 GEMM staging and multi-segment dispatch
- [#2652](https://github.com/jesdga95/basalt/pull/2652) — kernels/cpu: optimize AVX-512 NVFP4 expert decode and dot-product pipeline
- [#2534](https://github.com/jesdga95/basalt/pull/2534) — Shared looped-adapter core from #1845, caught up to main
- [#2297](https://github.com/jesdga95/basalt/pull/2297) — glm5next: load NVFP4 and EXL3 expert packs
- [#2173](https://github.com/jesdga95/basalt/pull/2173) — qwen4exp: --kv-ram-pool-mib lets slots share the streamed K/V's RAM
- [#1219](https://github.com/jesdga95/basalt/pull/1219) — qwen4exp: add opt-in recurrent loop adapter (--loop-adapter / --loop-passes)
 
Other-model, UI, docs, alternative quantization, offloading and community titles are out of scope unless changed files overlap or new profiling makes them relevant. No broad implementation of any listed feature. Refresh this inventory locally at the scheduled gates.


## Refresh — upstream submission playbook (2026-12-27)
Owner clarification: architecture-first case-by-case judgment supersedes earlier numeric thresholds. See upstream.md for dependent series and explicit standalone/combined performance accounting. No automatic reject based on percentage, including negative isolated performance when justified as groundwork; upstream contributor constraints still apply.
Main remains d9ec2585bd5d389a593e0f605656d37ca10c16fa. Re-queried latest 100 open PRs and focused Hy4 (10), NVFP4 (65), graph (31), MoE (33); counts overlap and latest list is capped. Reopened actual targeted PR metadata/diffs: #4749 still open draft with whole-engine greedy divergence; #3719, #4097, #4610, #3658, #3923, #4057, #4904, #4969, #5014 open; #4743 merged, #4966 issue open. No new landed equivalent type40 Hy resident GPU plan observed.
- New [#5015](https://github.com/jesdga95/basalt/pull/5015): Mistral5 expert writes fenced against merge/staging boundaries; failure path retire peer work; no performance claim. Specifically relevant as lifecycle/abort correctness reference for a resident plan, not a feature to port. [#3678](https://github.com/jesdga95/basalt/pull/3678) updated integration: existing staged graph and offload policy, not our NVFP4 resident path. No duplication.
- [#3937](https://github.com/jesdga95/basalt/pull/3937): prompt/decode green-context partition Qwen, depends on #3936, not standalone pure-decode improvement; don't import without measured mixed-prefill need. [#4963](https://github.com/jesdga95/basalt/pull/4963): exact long-context Qwen QSA selector (64K+), claimed gains specific to Qwen, not direct Hy MLA candidate. No duplicate and no use of other-model rates as our speedups.
- [upstream.md](upstream.md) is now the binding contribution playbook. It includes refreshed decision table, comparison of alternatives (A=main / X=alternative / B=ours with matched conditions), proof requirements from current CONTRIBUTING and full PR template, final independent owner-authorized GPT-6.2 Sol Medium review, final-SHA revalidation after edits, and clean upstream handoff. No new source or benchmark evidence observed at checkpoint 623c71fb. Keep graph work conditional on measured nonoverlapped critical-path savings; prioritize smallest measured, compatible, nondeduplicative patch, not an arbitrary number of submitted PRs.
