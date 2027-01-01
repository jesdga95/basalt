# Arm64 and the integrated Blackwell GPU

Basalt builds for Arm64 with an integrated Blackwell GPU of compute capability 12.1: on Linux, the GB10 of the DGX Spark and the
machines built on it; on Windows on Arm, the N1X of the RTX Spark laptops. A build is for one CPU architecture and one compute
capability. x86-64 with 12.0 is the default and is described in [platforms](platforms.md).

## Building

Each release carries a `linux-arm64` and a `windows-arm64` archive, both built for 12.1
([release archives](platforms.md#release-archives)); to build from source:

Linux needs CUDA 13, GCC 13+, CMake 3.24+ and Ninja, as on x86.

```sh
export CUDACXX=/usr/local/cuda/bin/nvcc
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build -L cpu -LE avx512 -j 8 --output-on-failure
```

`-DBASALT_MODELS="inkling2;qwen4exp"` builds only the models named, which is much quicker for a first build; `all` builds every model.

`CUDACXX` names the toolkit's own `nvcc`: the `nvcc` of a distribution's CUDA package can stop on an SVE declaration in
`math-vector.h` from the system's glibc. CMake picks Arm64 from the machine and defaults the architecture to 121 there, so
`-DCMAKE_CUDA_ARCHITECTURES=121` only says it. `-DCMAKE_CUDA_ARCHITECTURES=120` on an Arm64 host builds for a discrete card.
A binary holds the code of one capability and refuses a card of another at start.

The tests that need a GPU run on the machine as they do on x86. The AVX tests and benches of the x86 kernels are not built on Arm64.

### Windows on Arm

Needs CUDA 13.4 or newer (CUDA's support for Windows on Arm begins with 13.4, its `windows-arm64` packages with 13.4.1; 13.5 and
MSVC 19.52 are tested) and an MSVC toolchain with the Arm64 compilers. From an Arm64 developer prompt, or after
`vcvarsarm64.bat`, as in [building on Windows](platforms.md#building-on-windows):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build -L cpu -LE avx512 -j 8 --output-on-failure
```

The prompt is what chooses the architecture on Windows: an x64 prompt builds an x86-64 binary, which then refuses this GPU at
start. The NEON kernels are the same sources under MSVC as under GCC, and CMake finds the toolkit's `lib/arm64` import libraries
itself. Serve it with an Arm64 Python.

## What an Arm64 build changes

- **CPU kernels are NEON.** The dot products and activation quantizers of every format a pack uses are generated from llama.cpp's
  Arm code (`tools/port/extract_ggml_neon.py`), NVFP4, MXFP4, MXFP8 and Q2_0 rows are Basalt's own, and the vision encoder's CPU product folds its
  lanes in the AVX2 file's order. They need the Armv8.2 dot product: GCC and Clang are passed `-march=armv8.2-a+dotprod`, MSVC has
  no such switch, so its gate is the run-time probe (`cpu_has_arm_dotprod`) the dispatch already consults.
- **No fused multiply-add the source did not ask for.** The build sets `-ffp-contract=off`, so a scalar reference rounds as it does
  on x86; the kernels ask for the FMAs they want. MSVC contracts nothing on its own and needs no switch.
- **Memory ordering.** x86 keeps loads and stores in order; Arm64 does not. The platform layer (`compiler.hpp`) has `store_fence`,
  `load_fence`, `prefetch` and `cpu_relax` (`isb`); a host thread that polls a word the GPU or another thread wrote takes a load
  fence before it reads what the word covers, and one that publishes takes a store fence first.
- **Synchronous copies.** A `cudaMemcpy` from pageable memory can return before the bytes reach the device, on a discrete card as on
  an integrated GPU, and a non-blocking stream does not wait for them. A synchronous copy whose bytes such a stream reads must go through
  `core/device_copy.hpp`, which synchronizes the default stream after it.

## Memory

The CPU and the GPU share one pool of memory. The GB10's driver reports the system's free memory (MemFree) as the GPU's free
memory, so the page cache counts as used: right after a large download or file read it can report a small fraction of what the
system has available. Its allocations take the page cache back on demand, so where NVML gives the card no size the planners read an
integrated GPU's free memory as the host's available RAM (`core/gpu_mem_info.hpp`), at most the pool's total: `MemAvailable` on
Linux, and on Windows `GlobalMemoryStatusEx`, which holds the file cache out of what it calls available and so gives the room the OS
counts rather than the room an allocation could win back by eviction. Where NVML also reports a carve-out size, see
below. At start Basalt logs one line per integrated card with the driver's own figure beside the host's:

```
basalt: gpu 0 is integrated: cudaMemGetInfo <free> MiB free of <total> MiB; host RAM <avail> MiB available of <total> MiB; --vram-reserve-mib <n>
```

The planner sizes the weights and caches from what is available and keeps the reserve clear of it. Anything the RAM tiers hold
comes out of the same pool, so `--vram-reserve-mib` and `--ram-reserve-mib` together are the room left for the rest of the system.
The reserve has no integrated-GPU default: set it to what the OS and anything else on the machine need (a few GiB).

Under Windows the GPU also has a dedicated carve-out sized in the NVIDIA Control Panel, which Windows excludes from
host RAM. When `cudaMemGetInfo` exposes a shared segment beyond that carve-out, the planners span that shared pool
while bounding free memory by `cudaMemGetInfo`, the carve-out's free bytes plus the host's available RAM (capped at
the shared segment's size), and the remaining commit charge (floored at the carve-out's own free bytes so an
unexpanded page file does not shrink the carve-out itself, and catching virtual-memory handles before their backing
faults in). Without a larger shared segment or host readings, both figures stay within NVML's carve-out. The GPU has
no DXGI non-local budget: host registrations take what the driver grants, as on Linux.

When an integrated GPU holds every routed expert in device memory and no explicit `--resident-budget-gib` is set, the
planner skips duplicating lendable expert slots and adaptive swap spares in host RAM (charging only the locked checkpoint
pool ahead of cache sizing rather than probing `cudaHostAlloc` against unified memory). When only part of the experts fit,
the RAM copy holds the experts no cache slot holds and the adaptive swaps' free places, not the slots the prompt path and
the elastic KV borrow. In both cases evicted or lent slots refill directly from the mapped expert file. When `--ple-io` is
omitted on an integrated GPU, Basalt selects `--ple-io ram` automatically only when the n-gram table, routed experts (net
of any dedicated carve-out for physical RAM), `--ram-reserve-mib`, and a 6 GiB safety margin fit within both available
physical RAM and remaining OS commit charge; passing `--ple-io direct` or `--ple-io ram` always takes precedence.

## Benchmarks

NVML reads little of an integrated GPU: no power limit or real PCIe link, and on Linux no memory size (on Windows it reports the
carve-out alone). `basalt-bench` detects an integrated GPU from CUDA's `cudaDevAttrIntegrated` via `basalt-device`, falling back
to the missing NVML memory size when `basalt-device` is absent. `basalt-bench --hardware` shows such a card as `integrated`, and
an Arm CPU is named by its core types from `/proc/cpuinfo` (`10x Cortex-A725 + 10x Cortex-X925`); Windows names it from the
registry instead (`NVIDIA RTX Spark N1X, 20 cores`). A `--community` row records the machine's unified memory (host RAM plus any
carve-out the OS excludes) as both `ram_gib` and the GPU's `vram_gib`, and takes its power from `--power-label W`, which it
requires on an integrated GPU (the SoC's limit is the system's, not the GPU's) and refuses beside a discrete card. Give the
number alone. It must round to a positive whole number of watts.

## Quality

The GPU kernels are the discrete card's, compiled for 12.1, and give the same output as on that card. The NEON expert kernels sum in a different order from the AVX-512 ones, so CPU
experts are not bit-identical to an x86 build. EXL3's NEON path follows the scalar EXL3 row accumulation order.

## Limits

- Windows on Arm's quality is not measured.
- Windows on Arm: with the display off (Modern Standby) the driver moves the GPU's memory out to RAM and the page file, and a
  running engine stalls. While serving on an integrated GPU under Windows, Basalt holds a system and display wake request to
  prevent idle display sleep; closing the lid or sleeping the machine manually still interrupts serving.
- The GPU kernels are the ones of the discrete card, compiled for 12.1; nothing is tuned for the integrated GPU's memory.
- Output of the NEON kernels is not bit-identical to the x86 kernels: greedy tokens can differ from an x86 build of the same pack
  when experts run on the CPU.
