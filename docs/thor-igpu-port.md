# Thor iGPU port (sm_110) — PEER_THOR peer tier + sm_110 main builds

Hardware: NVIDIA IGX Thor developer kit — integrated Thor GPU (compute capability
**11.0 / sm_110**, ~125 GiB unified memory) plus a discrete **RTX PRO 6000 Blackwell
Max-Q** (sm_120, 96 GiB). Host enumeration order on this kit: `0 = Thor`, `1 = RTX`
(main card must be listed first in `--gpu`).

Upstream Basalt builds for one compute capability, 12.0 or 12.1, and its peer tier
covers sm_89 / sm_86 / sm_80 only. This branch adds the Thor iGPU as a peer
(`PEER_THOR`) and, separately, an sm_110 **main** build (`-DCMAKE_CUDA_ARCHITECTURES=110`).

## Peer mode: RTX main + Thor peer

Build:

```sh
cmake -S . -B build-thor -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DPEER_THOR=ON -DBUILD_TESTING=ON \
  -DBASALT_MODELS=qwen4exp
```

Run (host order: main first):

```sh
LD_LIBRARY_PATH=$HOME/libs ./bin/basalt --model MODEL.basalt --gpu 1,0 \
  --gpu-mode peer --spec 3 --prefill 1024
```

What changed:

- `PEER_THOR` option (`CMakeLists.txt`, `cmake/core_libs.cmake`): the existing
  peer-tier source list additionally compiles for `compute_110` / `sm_110`,
  defining `BASALT_PEER_THOR`.
- `cuda_cc_peer_compiled` accepts 11.0 under `BASALT_PEER_THOR`;
  `gpu_select.cpp` reports `-DPEER_THOR=ON` for sm_110 peers.
- **No hardware P2P exists between the iGPU and the discrete card**
  (`cudaDeviceCanAccessPeer == 0`; `cudaMemcpyPeer` silently drops data).
  The qwen4exp head split, `PeerExperts::copy_to` and the loader's
  device→device path now stage through pinned host memory when P2P is absent.
  The qwen4exp prefill peer path already staged through pinned host buffers
  (`PeerStage`).
- `src/kernels/cuda/moe_tile_peer.cu`: the portable `rows_xh` / layout
  predicates split out of the sm_120a-only `moe_tile.cu` so they build for
  peer architectures too. Tile products stay CC ≥ 12-gated
  (`peer_experts_run`'s `tile_layer`).

Verified: `dec_moe_parity --a3b` and `peer_tile_parity` (device-1 `rows_xh`)
bitwise-equal on the Thor; end-to-end Qwen4-35B-A3B UD-Q4_K_XL in peer mode
(Thor loads a 19.9 GiB expert tier; 106–143 tok/s decode, 7,560 tok/s prefill).

## iGPU-only: sm_110 main build

```sh
cmake -S . -B build-thor110 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=110 -DBUILD_TESTING=OFF \
  -DBASALT_MODELS=qwen4exp -DBASALT_BIN_DIR=$PWD/bin-110
```

`cmake/target_arch.cmake` accepts 110. The Blackwell-only tensor-core
instructions (block-scaled FP8 / FP4 `mma.sync.kind`) are replaced for
CC < 1200 inside the same sources (`#if __CUDA_ARCH__ < 1200`); no stub
files are linked:

- `fp8_tma` / `prefill_fp8`: plain `m16n8k16` E4M3 MMA, two k16 steps per
  k32 block (the k32 fragment splits as a0/a1 + b0 = K 0..15, a2/a3 + b1 =
  K 16..31). Callers use unit block scales, so the row scales stay in the
  epilogue. `hc_fp8_mix` builds the same way.
- `fp4_dense` / `moe_fp4` (`src/prefill/moe_fp4_sm110.cu`): dequantize the
  E2M1 tiles to BF16 in registers and run plain BF16 k16 MMAs, folding
  each 16-value group's UE4M3 scale product into FP32; the quantizer uses
  a software E2M1 round-to-nearest-even encoder.
- `prefill_mxfp8` (`moe_mxfp8.cu`, `mx8_dense.cu`, helpers in
  `include/basalt/prefill/mxfp8_scale.cuh`): plain `m16n8k16` E4M3 MMAs;
  the k32 block's activation and weight UE8M0 scales are gathered across
  the warp (scale distribution of the block-scaled MMA) and folded into
  FP32 per output element; E2M1 (MXFP4) weight codes convert losslessly to
  E4M3 before the MMA. `run` (GATHER/SWIGLU/MXFP4/column-major), `dense`,
  `dense_paired` and `dense_relu2_mxfp8` all share the helper, so they are
  bitwise equal to each other.

Verified on the Thor iGPU: `fp8_gemm_test`, `fp8_a8_gemm_test`,
`hc_fp8_mix_parity`, `fp4_dense_tma_test`, `moe_fp4_tma_test`,
`moe_mxfp8_test`, `mx8_dense_test` (all bitwise equal), and
`qwen4_mx8_prefill_parity` pass. `--gpu 0` generates token-identical output
to the dual-GPU build; sustained 68.6 tok/s decode, 1,344 tok/s prefill @
16.7k tokens (Qwen4-35B-A3B Q4_K_XL).

## DeepSeek-V4.1-Flash on the dual-GPU stack

Build with `-DBASALT_MODELS="qwen4exp;deepseek41"` and convert the Unsloth
GGUF with `--dspark <drafter.gguf>`. Working serve config (see
`basalt_config.json` on the host):

```json
{ "model": "DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL.basalt", "gpu": "1,0",
  "gpu-mode": "peer", "max-context": 400000, "kv": "fp8",
  "expert-cache": 7000, "gpu-share": "2,1", "peer-reserve-mib": 4096,
  "ram-reserve-mib": 4096, "resident-budget-gib": 10, "spec": 3,
  "max-running": 2 }
```

Notes: deepseek41 KV is fp8 or fp16 only (no nvfp4); fp8 KV is ~0.03 GiB per
32k context, so 400k costs ~0.4 GiB. The expert-cache cap is per layer
(7000 / 40 = 175); uncapped wants 118.21 GiB > the Thor unified pool and is
refused. Thor VRAM is unified RAM, so `expert-cache` and `resident-budget`
both eat host RAM: resident-budget ≥ 20 hits the 1,024 MiB RAM hard floor
during prefill. Measured: decode 89 tok/s, pp16384 1,565 t/s, 350k-token
prompt in 156.4 s.

## sm_110 prefill and the stall watchdog (2026-12-24)

Dense-model prefill on the Thor iGPU runs at ~31-33 tok/s (Qwen3.8-27B
QUASAR NVFP4: pp2048 31 t/s, pp16384 33 t/s). That is slow enough that a
prompt over ~2000 tokens takes longer than the serve watchdog's default
`--stall-seconds 60` (`flag_defaults.hpp`), which ends the engine mid-prompt.
`basalt-bench` then reports "the engine exited during the request", and
older builds surfaced a misattributed `prefill fp4: batch gate/up: an
illegal memory access` from the same watchdog-killed state. It is not a
kernel bug: all depths pass with `--stall-seconds 0` (or raise the limit
for serving). Decode is unaffected.

The candidate build must include `qwen4exp` in `BASALT_MODELS` — the
qwen35/qwen35moe prefill (`fp4_fused`, `src/models/qwen4exp/prefill/
expert_fp4.cpp`) lives in `model_qwen4exp`. Without it the configure
succeeds but `build.ninja` contains no `expert_fp4` objects and ninja
relinks from stale objects silently. Verify before trusting a binary:

    grep -c expert_fp4 build-thor110-cand/build.ninja   # must be > 0
