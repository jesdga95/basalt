# Jetson AGX Thor (sm_110)

Thor's integrated Blackwell GPU is compute capability 11.0, `sm_110` / `sm_110a`. It builds with one flag:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=110 -DBASALT_MODELS=all -DBUILD_TESTING=ON
```

CUDA 13 and the Arm64 toolchain of [arm64](arm64.md); CUDA 13.0 or newer is what the block-scaled FP8 kernels need.
The board is a system-on-chip with one memory pool shared by the CPU and the GPU, which changes where the experts live
([below](#one-memory-pool)) but not how the engine is run.

## The rule that decides everything

Thor has no warp-level block-scaled MMA at all. `ptxas` refuses `mma...block_scale` on `sm_110a` for both families
this tree issues: the FP8 form (`kind::mxf8f6f4 ... e4m3.e4m3 ... ue8m0`) and the FP4 form (`kind::mxf4nvf4` with
`scale_vec::2X` / `4X`). A kernel that issues either one does not compile, and a card cannot be talked into running
it. What separates the sites is the operand, not the family: where the block-scaled operands are E4M3, the plain
`m16n8k32` e4m3 MMA with the same UE8M0 scales applied in FP32 is the same dot product; where they are E2M1 codes,
nothing on this card stands in for them. Every affected site therefore needs either a product that is the same number
on an instruction the card has, or a refusal:

| The product | On capability 12 | On capability 11 | Why |
| --- | --- | --- | --- |
| Dense NVFP4 (prompt) | the block-scaled MMA | cuBLASLt | cuBLASLt dispatches native block-scaled NVFP4 here, and the weight planes already use its `VEC16_UE4M3` scale swizzle |
| MoE prompt experts, NVFP4 weights | the block-scaled MMA | MMQ, the hardware INT8 form | measured below; MMQ reads the same planes an order of magnitude faster than the substitution |
| MXFP8 (e4m3) weights | the block-scaled MMA | the plain `m16n8k32` e4m3 MMA, scales applied in FP32 | the scales at these sites are the unit `2^0`, so the dot product is identical |
| MXFP4 (e2m1) weights | the block-scaled MMA | refused | an E2M1 code has no equivalent here; substituting a wider format would change the model's numbers silently |
| The DeepSeek 4.1 indexer scores | the block-scaled MMA | refused at the launcher | there is no non-tensor-core sibling; the launcher refuses so the scores are never read as zero |

The capability is named once, `basalt::prefill::fp4::kBlockScaledPromptProducts`, and the model families ask it, so a
route cannot be chosen per file by accident.

Choosing MMQ for NVFP4 experts is a routing choice, not a bit-identical one: the repo's own bench reports
`rel rms fp4 vs mmq: gate/up 9.5e-02, down 1.1e-01` between the two forms of the same layer. MMQ on NVFP4 planes is a
path the engine already has and tests (`prefill_mmq_nvfp4_test`); on this card it is also the only one that is fast.

## One memory pool

On a board whose GPU and CPU share one pool, "VRAM" is not a fixed budget, so the engine plans the expert tiers from
what is actually free and says what it decided at load:

```text
engine: warning: 14883 experts on SSD (55.2 GiB) · free 55.2 GiB RAM, or --gpu 0,1 --gpu-mode peer
loading 30.2 GiB
```

A large model therefore runs with its experts on file and streamed in, and the tier chosen at start depends on the
memory free at that moment: the same pack and the same flags loaded 85 GiB on card with 118 GiB free and 30 GiB on
card with 28 GiB free. Report the free memory with any number measured here, because it is part of the number.

## Measured on a real board

Numbers below are from a Jetson AGX Thor dev kit (122.8 GiB one pool, `nvpmodel` MAXN, CUDA 13.0, L4T R38) running the
`Hy4-flash-NVFP4` pack, `sha256 f719c779ed92235e74c40cbb5b1555d6007cf51c073d43ca8ff4eb7e9b340178`, with `--kv fp8` and
`--spec 12` at `--max-context 262144`, `basalt-bench build 83316b779e`, 26-28 GiB available:

| | rate |
| --- | --- |
| prompt 16384 tokens | 571 t/s engine (566 t/s wall) |
| decode, conversation fixture | 13-15 t/s, draft accept 76-77% |

and from `basalt-bench`'s and the tests' own microbenches on the same card, which is where the routing decision above
is decided because no expert tier is involved:

| product, 16384 tokens x top 10 over 512 experts | time | rate |
| --- | --- | --- |
| FP4 prompt product (the substituted form) | 1392168.7 us | 1.2 TFLOP/s |
| the same layer on MMQ | 134615.3 us | 12.0 TFLOP/s |
| `moe_fp4` grouped batch, 16739 tokens x top 8 over 256 experts | 1069421.0 us a layer | — |

The FP4 route is 0.10x the MMQ route here, which is the whole reason it is not taken.

The same support run further out, on this board with an earlier revision of these changes: 421 / 466 / 473 / 471 /
473 t/s at 16K / 64K / 128K / 256K / 512K prompt on the official pack at `--max-context 524288`, and a needle returned
at 623,529 tokens of context under the 1M plan. Treat those as a capability statement (the board reaches and reads
that much context) rather than as a benchmark row, and see [community](community.md) for how a row is contributed.

## Test status on this board

`ctest -j 6` over the 597 tests an 8-model build (`qwen4exp qwen35 qwen35moe hy4flash inkling2 gemma4 deepseek41
mistral5`) offers: **572 pass, 8 skipped, 17 failed**. That run is the tree before the review fixes; the fixes moved
code between files, and were checked by re-running what they touch (`qwen4_mx8_prefill_parity` unchanged against
double, `moe_mxfp8_test` still skipping, the `fp4`/`dense`/`mx8`/`mmq` set passing) rather than by a second full pass,
which the board could not have supported: retained memory had fallen to 6 GiB by then, and the GPU suite needs the
pool a reboot gives back. What the failures are, in the kinds they fall into:

| kind | tests | what it is |
| --- | --- | --- |
| capability, skipped rather than failed | `moe_mxfp8_test`, the FP8 sections of `ds41_attn_index_parity`, `ds41_prefill_index_parity` | E2M1 products and the indexer's tensor-core scores: this card cannot form them, the library refuses, and the suite says so and moves on instead of dumping core |
| capability, failed | `mistral5_sdsa_parity` (3 of its cases), `mistral5_prefill_tp2_ops_test` | the Mistral 5 `sdsa_attend_rows` stress cases at `fmt=0` report `max_abs 1.36e-01` / `4.33e-01`; `fmt=1` and the score kernels pass. Not attributed to the substitution in `sdsa_scores.cuh`: the capability-12 instruction that site replaces is issued with the unit scale (`0x7F`) on both operands, so the plain e4m3 MMA is the same product, and the same instruction reaches `rel 1.140e-07` against double in `qwen4_mx8_prefill_parity`. The attend step's `fmt=0` path is unresolved on this card |
| one GPU | `gpu_select_test`, `expert_tier_grow_test`, `expert_tier_uma_test`, `peer_adapters_test` | want a second card, or a discrete one |
| board shape | `video_test`, `convert_tests`, `pdl_order`, `cuda_device_selftest` | the video path, the conversion tooling, programmatic dependent launch ordering; `cuda_device_selftest` fails here and its binary is not produced by this configuration, so it could not be run on its own |
| not reproduced alone | `i8_gemm_epilogue_test`, `ds41_router_parity`, `ds41_prefill_ffn_parity`, `ds41_vision_reserve_test`, `batch_graph_memory_test` | the first ends with `0 differ` against the CPU reference in every case and fails on *which route* the L2-aware chooser picked (`CUDA0 (L2 32 MB) raster auto (L2-aware per-shape)`); the rest ended "Subprocess killed" or timed out at `-j 6` with 25 GiB available, and were not re-run one at a time |

None of these is on the path the Hy4-flash and Qwen 4 Exp measurements in this page rest on.

## Not supported here

- Multi-GPU tiers. `split` and `tensor` need every card sm_120, and `peer` takes an Ada or Ampere card as a second GPU
  ([multi-GPU](architecture/multi-gpu.md)); one Thor is one GPU.
- Packs whose experts are MXFP4 (e2m1). They are refused, as above, rather than run on a wider substitute.
- The Trellis/STQ prompt product: it builds and matches the CPU reference, but its chunk-split bitwise invariance does
  not hold on this capability, so do not choose it.
