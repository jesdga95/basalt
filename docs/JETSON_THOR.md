# NVIDIA Jetson AGX Thor (`sm_110`) — support, build, and what it measures

This fork carries Jetson AGX Thor support. Upstream targets compute capability 12.0 (discrete Blackwell) and
12.1 (DGX Spark / GB10); Thor is **11.0** (`sm_110`), runs CUDA 13.0 on Linux aarch64 (L4T R38, driver `580.00`),
and puts its 122.8 GiB of memory in **one pool shared by the CPU and the GPU**.

Everything on this page was measured on one Thor: 20 SMs, 14 Arm cores (`0x41:0xd83`), NVMe WD PC SN5000S,
power mode `MAXN` (130 W), engine built here at `thor/sm110`, one model at a time, machine otherwise idle.

## What is needed to build it

```sh
cmake -S . -B build-thor -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=110 \
      -DBASALT_MODELS="qwen4exp;qwen35;qwen35moe;hy4flash;inkling2;gemma4"
cmake --build build-thor            # bin/basalt, bin/basalt-bench, bin/basalt-probe
```

The machine code the binary really carries, checked rather than trusted:

```sh
cuobjdump --list-elf bin/basalt | grep -oE 'sm_[0-9]+a?' | sort | uniq -c
#     126 sm_110
#      16 sm_110a     (the FP4 / FP8 conversion and block-scaled kernels)
```

`cmake/arm64.cmake` already swaps the x86 CPU kernels for the NEON ones, and `include/basalt/platform/memory.hpp`
already sizes an integrated GPU from `MemAvailable` and the cgroup ceiling — both work unchanged on Thor, which is
why the port is small.

## The code that had to change (3 commits, +159/−6 lines of code)

1. **`cmake/target_arch.cmake`** — accept `110` next to `120`/`121`. With that alone 454 of 460 targets compile.
2. **The block-scaled warp MMAs get an `sm_110` path** (`include/basalt/kernels/fp8_tma/common.cuh`,
   `src/prefill/fp8_gemm.cu`, `src/prefill/moe_mxfp8.cu`, `src/prefill/fp4_dense.cu`, `src/prefill/moe_fp4.cu`).
   `ptxas` for `.target sm_110a` rejects `mma.sync.aligned.kind::mxf8f6f4.block_scale...` and
   `...mxf4nvf4.block_scale...` — those are SM120/SM121 instructions. The added path keeps the same math with what
   `sm_110a` does have: `mma.sync...m16n8k32...e4m3` for FP8 (the FP8 sites here all use unit `ue8m0` scale, so it is
   the identical dot product), and `cvt.rn.f16x2.e2m1x2` + `mma.sync...m16n8k16...f16` per K=16 slice for NVFP4,
   with the `ue8m0`/`ue4m3` scales applied in FP32. Parity is checked, not assumed (see the tests below).
   Nothing under `__CUDA_ARCH__ >= 1200` changed.
3. **`src/platform/cpu.cpp`** — a physical core is taken from `topology/thread_siblings_list` when it can be read.
   Tegra numbers `core_id` per cluster, so all 14 cores report `core_id=0` and the pool was built as "1 core".

## Does it produce the right numbers?

`ctest` on this Thor, `cmake -DBUILD_TESTING=ON` with the arch above: **13 run, 13 passed, 0 failed**.

| Test | Result | What it pins down |
| --- | --- | --- |
| `fp8_a8_gemm_test`, `fp8_gemm_test` | Passed | the FP8 block-scale substitution |
| `moe_mxfp8_test` | Passed | the `ue8m0` scale application in the MoE MXFP8 path |
| `fp4_dense_tma_test`, `moe_fp4_tma_test`, `prefill_fp4_test` | Passed | the NVFP4 emulation, dense and MoE, incl. TMA |
| `hy4flash_kernels_parity`, `gemma4_kernels_parity` | Passed | two model families' CUDA kernels |
| `inkling2_kv_nvfp4_parity`, `inkling2_dflash2_parity`, `inkling2_prompt_parity` | Passed | Inkling KV, its DSpark drafter, its prompt path |
| `platform_memory_test`, `platform_cpu_test` | Passed | unified-memory sizing; the Arm core count |

`hc_fp8_mix_ref_parity` exits 77 (skipped: it asks for a fixture this tree does not carry here). The full suite
beyond those 13 was not run on this branch.

## Measured speed — the same protocol upstream publishes (`community-1`)

`basalt-bench --community`: three decode fixtures, a 16,384-token prefill and a 65,536-token prefill, each phase in
its **own cold engine process**, `--kv int8`, one slot. Engine `0.7.1` at build `4e981b9aaf`, `--power-label 130W`.

| Model | Quant | prefill 16K | prefill 64K | decode (mix) | `conv` | `struct` | `prose` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next | IQ1_S | 1,466.4 | 1,563.2 | 59.7 | 43.5 | 69.6 | 39.5 |
| Qwen3.8-Flash-Next | IQ3_XXS | 1,577.5 | 1,657.2 | 54.5 | 40.7 | 62.6 | 36.6 |
| Qwen4-35B-A3B | NVFP4 | 643.9 | 695.5 | **165.4** | 101.7 | 219.4 | 87.9 |
| Qwen3.6-35B-A3B | NVFP4 | 198.4 | 211.1 | 111.1 | 72.4 | 133.6 | 71.9 |
| Inkling-2-Mini | NVFP4 | 98.9 | 98.4 | 84.2 | 42.2 | 113.5 | 46.5 |
| Hy4-flash | NVFP4 | 482.0² | 479.0² | —² | 25.7 | 43.5 | 23.8 |

² `--community` refuses a run that reads experts from SSD, and the 148 GiB Hy4 pack cannot hold all of its
experts in 122 GiB, so Hy4 was measured with `basalt-bench -p 16384,65536`: 42.7 GiB resident, 52.4 GiB of experts
streamed from NVMe.

The community rows for these runs (the `community-1` JSON upstream collects) are:

| Row | commit of the engine that ran it |
| --- | --- |
| `docs/community/runs/qwen3.8-flash-next/47229f2e9f99.json` (IQ1_S) | `4e981b9aaf` |
| `docs/community/runs/qwen3.8-flash-next/ddd7e9ff247d.json` (IQ3_XXS) | `3aa6651022` |
| `docs/community/runs/qwen4-35b-a3b/358bc793bf0a.json` (NVFP4) | `3aa6651022` |
| `docs/community/runs/qwen3.6-35b-a3b/dca9665819fb.json` (NVFP4) | `4e981b9aaf` |
| `docs/community/runs/inkling-2-mini/d374082f905c.json` (NVFP4) | `3aa6651022` |

Each records `cpu = 14x Arm 0x41:0xd83, 14 cores` (the topology fix), `ram_gib = 123`, `ram_gbps = 128.6`, and
`gpus = [{name: Thor, vram_gib: 123, power_w: 130, h2d_gbps: 111.3}]`.

![Every model measured on this Thor](images/thor-basalt-speeds.png)

## Thor against DGX Spark (GB10) — same engine, same quant

The Spark column is upstream's own `community-1` row for a GB10, quoted unchanged from `docs/community/runs/` —
**not run side by side**, and the Spark's RAM reads ~87–107 GB/s against this Thor's measured 23.9 GB/s.

| Model / quant | Thor prefill 16K | Spark prefill 16K | ratio | Thor prefill 64K | Spark prefill 64K | ratio | Thor decode | Spark decode | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next IQ1_S | 1,466.4 | 2,075.6 | 0.71 | 1,563.2 | 2,121.0 | 0.74 | 59.7 | 121.5 | 0.49 |
| Qwen4-35B-A3B NVFP4 | 643.9 | 4,355.2 | 0.15 | 695.5 | 4,444.4 | 0.16 | 165.4 | 181.5 | **0.91** |
| Inkling-2-Mini NVFP4 | 98.9 | 4,042.8 | 0.02¹ | 98.4 | 3,605.3 | 0.03¹ | 84.2 | 99.2 | **0.85** |
| Hy4-flash NVFP4 | 482.0² | 835.8 | 0.58 | 479.0² | 842.2 | 0.57 | — | 47.2 | — |

¹ exactly the known Thor gap, and it sits entirely in prefill: `sm_110a` has no warp-level block-scaled FP4 MMA, so
NVFP4 **prefill** runs through the substitution above, while **decode** does not use it and stays close to the Spark
(Qwen4 0.91, Inkling 0.85). ² Hy4 with experts streamed from NVMe.

![Thor against DGX Spark](images/thor-vs-spark-basalt.png)

## Thor: basalt against Strata, on the same machine

Strata cells are that engine's own `standard-v1` 16K prompt cell (4 slots, T=0, medians of 3) and its 16K decode
median, taken from the Strata fork's campaign on this same Thor; Hy4 uses its probe (Strata's shape engine refuses
that suite's sampling profile) and Inkling uses its serial smoke number (its long cells return `truncated`).
basalt cells are the 16K prefill and community decode above. **Different protocols, so read it as an order of
magnitude, not a head-to-head.**

| Family | basalt prompt | Strata prompt | basalt decode | Strata decode |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next (IQ3_XXS vs IQ3_S) | 1,577.5 | 1,138.0 | 54.5 | 37.5 |
| Qwen4-35B-A3B (NVFP4 vs `.strata` Compact) | 643.9 | 872.0 | 165.4 | 44.2 |
| Qwen3.6-35B-A3B (NVFP4 vs UD-Q4_K_XL) | 198.4 | 1,434.0 | 111.1 | 24.7 |
| Hy4-flash (NVFP4 vs SQ-64) | 482.0 | 325.0 | 31.0 | 19.5 |
| Inkling-2-Mini (NVFP4 vs SQ-20) | 98.9 | — (truncated) | 84.2 | 23.0 |

![basalt against Strata on this Thor](images/thor-basalt-vs-strata.png)

## How much memory a model actually takes

Read from the engine's own planning lines, 64K context, one slot, `--kv int8`. Thor has no separate VRAM: the "GPU
share" and the host share come out of the same 122.8 GiB.

| Model | pack on disk | resident for the run | where the rest is | KV / pool as configured here |
| --- | ---: | ---: | ---: | ---: |
| Inkling-2-Mini NVFP4 | 19 GiB | 17.0 GiB (dense 1.14 + experts 14.59 + drafter 0.43 + embedding 0.86 in host RAM) | — | 49,118 MiB KV pool, 63,233 positions |
| Qwen3.6-35B-A3B NVFP4 | 22 GiB | 20.2 GiB | — | a few GiB at 66K |
| Qwen4-35B-A3B NVFP4 | 32 GiB | 31 GiB | — | a few GiB at 66K |
| Qwen3.8-Flash-Next IQ1_S | 66 GiB | 35.6 GiB | cold experts in the host page cache | a few GiB at 66K |
| Qwen3.8-Flash-Next IQ3_XXS | 82 GiB | 51.7 GiB | the rest streamed from NVMe / page cache | a few GiB at 66K |
| Hy4-flash NVFP4 | 148 GiB | 42.7 GiB (resident run) or 85.4 GiB (decode fixtures) | 52.4 GiB of experts on NVMe | sized by what RAM is left |

Practical floors measured here: keep **MemAvailable ≥ 20 GiB** for the small packs, **≥ 55 GiB** for Qwen3.8 IQ3_XXS,
and **≥ 95 GiB** if you want Hy4's experts resident instead of streamed.

## What is not claimed

- `sm_110` NVFP4/MXFP8 **prefill** is emulation; nobody has tuned a Thor fast path for it yet (cuBLAS FP16/BF16 or
  the `tcgen05` block-scaled forms are the obvious candidates), so treat the NVFP4 prefill column as a floor.
- No prebuilt Thor archive: build it, or point a Linux aarch64 CUDA 13 build at `-DCMAKE_CUDA_ARCHITECTURES=110`.
- No vision/picture path, no multi-GPU, no `deepseek41`/`ernie55`/`glm5next` model families built here, no long soak,
  and nothing measured on a second Thor.
- The `--community` preset needs `--power-label 130W` because NVML reports no power limit for an integrated Thor.

## Reproducing the tables and the figures

```sh
# one model at a time, MemAvailable checked first
./bin/basalt-bench --model /path/to/X.basalt --community --power-label 130W --submitter <you>
./tools/thor/make_thor_basalt_figures.py       # reads tools/thor/thor_basalt_data.json -> docs/images/
```

Community rows for this machine are the five JSONs listed under the measured table, in
`docs/community/runs/qwen3.8-flash-next/` (IQ1_S, IQ3_XXS), `docs/community/runs/qwen4-35b-a3b/`,
`docs/community/runs/qwen3.6-35b-a3b/` and `docs/community/runs/inkling-2-mini/`.
