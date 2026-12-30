# Mistral 5 Nano (GSQ-RCO IQ3_XXS GGUF) Benchmark

Benchmark results for `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.basalt` on a single RTX 5060 Ti.

## Hardware & Environment

- **GPU:** NVIDIA GeForce RTX 5060 Ti (`sm_120`, 16 GiB VRAM, 15.52 GiB total / ~14.66 GiB free)
- **GPU power limit:** 180 W
- **CPU:** 12th Gen Intel Core i5-12400F (6 physical cores / 12 threads, 18 MiB L3 cache, 1 NUMA node)
- **System RAM:** 31 GiB (~27.1 GiB available before load)
- **OS / CUDA:** Linux, CUDA driver 13.5 / runtime 13.5
- **Base commit:** `424927d03` (`main`); MMQ prefill commits: `70ee6f753`, `4764f5cf6`, plus zero-sync & fused `relu2_quantize`

## Model & Configuration

- **Pack:** `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.basalt` (40 GiB on disk; 14,848 routed experts = 34.45 GB / 32.1 GiB)
- **Context length:** `204800` (200K)
- **KV cache:** `int8`
- **Tool:** `basalt-bench` (`-t conv,struct,prose -p 16384` / `-p 65536`, `--seed 1`)

## Results

All decode numbers are `tok/s` with draft length (`dl`) in parentheses where the MTP drafter (`--spec 4`, default) is enabled.

| Configuration | SSD experts | pp16384 | pp65536 | tg conv | tg struct | tg prose |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`--vram-reserve-mib 512`, GPU KV, `--spec 4`, auto pool) | 4,495 (9.7 GiB) | 730 | — | 98 (dl 2.34) | 258 (dl 15.36) | 78 (dl 1.22) |
| `--ram-reserve-mib 2048` (`--vram-reserve-mib 512`, GPU KV, `--spec 4`, auto pool) | 4,466 (9.7 GiB) | 730 | — | 123 (dl 4.41) | 257 (dl 14.42) | 79 (dl 0.99) |
| `--kv-resident host` (`--ram-reserve-mib 2048`, `--spec 4`, auto pool) | 4,408 (9.5 GiB) | 725 | — | 118 (dl 3.25) | 196 (dl 10.39) | 89 (dl 1.30) |
| `--spec 0` (drafter off, `--ram-reserve-mib 2048`, GPU KV, auto pool) | 2,884 (6.1 GiB) | 735 | — | 92 | 108 | 90 |
| **`--vram-reserve-mib 320` (GPU KV, `--spec 4`, auto pool)** | **4,350 (9.4 GiB)** | **729** | **752** | **139 (dl 3.94)** | **249 (dl 13.77)** | **85 (dl 1.08)** |
| `--vram-reserve-mib 320 --pool-workers 6` | 4,350 (9.4 GiB) | — | — | 122 (dl 3.06) | 248 (dl 13.84) | 83 (dl 1.13) |
| `--vram-reserve-mib 320 --pool-workers 5` | 4,321 (9.3 GiB) | — | — | 129 (dl 3.31) | 243 (dl 13.54) | 78 (dl 1.00) |
| `--vram-reserve-mib 320 --pool-workers 10` | 4,321 (9.3 GiB) | — | — | 115 (dl 2.14) | 239 (dl 12.51) | 81 (dl 1.05) |

### Acceptance rates (`--vram-reserve-mib 320`, GPU KV, `--spec 4`, auto pool)

- `tg conv`: **139 tok/s**, 82.3% accept, draft len 3.94 (1,200 tokens)
- `tg struct`: **249 tok/s**, 93.4% accept, draft len 13.77 (8,192 tokens)
- `tg prose`: **85 tok/s**, 60.0% accept, draft len 1.08 (873 tokens)
- `pp16384` (initial FP16-dequant / `q8_1`): **729 tok/s** engine / 728 tok/s wall (14,856 tokens)
- `pp65536` (initial FP16-dequant / `q8_1`): **752 tok/s** engine / 751 tok/s wall (59,331 tokens)

## MMQ INT8 Tensor-Core Prefill Progression

Same configuration (`--max-context 204800 --kv int8 --ram-reserve-mib 2048 --vram-reserve-mib 320 --gpu 0 --seed 1`, **180 W**):

| Stage | `pp16384` | `pp65536` | `tg conv` | `tg struct` | `tg prose` | vs Initial Prefill |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Initial FP16-dequant + `native_expert_grouped` (`b6ee8dff6`) | 729 | 752 | 139 (dl 3.94) | 249 (dl 13.77) | 85 (dl 1.08) | — |
| MMQ INT8 (`70ee6f753`, 64 MiB tile + per-layer `down_off` fix) | 1,043 | 1,237 | 103 (dl 2.31) | 242 (dl 12.85) | 82 (dl 1.12) | +43% / +64% |
| **Hoisted MMQ + pinned bounds (`4764f5cf6`, 96 MiB tile)** | **1,172** | **1,400** | — | — | — | **+61% / +86%** |
| Zero-sync (`max_rows = n`) | 1,353 | 1,434 | — | — | — | +86% / +91% |
| **Zero-sync + fused `mmq::relu2_quantize`** | **1,388** | **1,474** | — | — | — | **+90% / +96%** |
| Tested & reverted (`192 MiB` tile + `opt_rows = ceil(pairs / NE)`) | 1,042 | 1,211 | — | — | — | -11% / -14% vs `4764f5cf6` |

- `pp16384` (zero-sync + fused `relu2_quantize`): **1,388 tok/s** engine / 1,383 tok/s wall (14,856 tokens, `4,466` experts / 9.7 GiB on SSD)
- `pp65536` (zero-sync + fused `relu2_quantize`): **1,474 tok/s** engine / 1,473 tok/s wall (59,331 tokens)
- **Correctness:** layer-0 tile-0 output matched `native_expert_grouped` (`0.0899 -0.1205 0.1815 0.0454`); 1024-token greedy test matched `T 1035`.

## Notes

- **GPU-resident `int8` KV** outperformed `--kv-resident host` on structured output (249–257 vs 196 tok/s) at 200K context.
- **MTP drafter (`--spec 4`)** increased structured decode by ~2.3× (249 vs 108 tok/s) and conversation decode by ~34–51% (123–139 vs 92 tok/s).
- **Prefill speed:** With `libmmq.a` enabled (`max_rows = n` zero-sync + fused `mmq::relu2_quantize`), non-MXFP8 prompt matrices and gateless IQ/K-quant routed experts run directly on INT8 tensor cores in bounded 96 MiB hidden tiles with hoisted scratch, lifting prefill from **729 / 752 tok/s** to **1,388 / 1,474 tok/s** on this card. Unsupported types/shapes still fall back to tiled FP16 dequant + cuBLAS and tiled `native_expert_grouped` (`q8_1`, `<= 320` rows).
- **SSD spill:** The pack's 32.1 GiB of routed experts exceed usable VRAM + RAM once the GPU prompt staging reserve (~5.7 GiB) and RAM floor (~8.5 GiB, including the 2 GiB reserve, host buffers, 1.50 GiB embedding, and pin-tracking overhead) are accounted for, leaving ~9.3–9.4 GiB of experts on SSD.

## Reproduce

```sh
./bin/basalt-bench \
  --model NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.basalt \
  -t conv,struct,prose -p 16384,65536 --seed 1 \
  -- --max-context 204800 --kv int8 --ram-reserve-mib 2048 --vram-reserve-mib 320 --gpu 0
```
