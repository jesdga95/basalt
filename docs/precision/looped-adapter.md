# Looped adapter precision

What `--loop-adapter` computes in and what it costs. Settings: [configuration](../configuration/index.md#looped-adapter).
Model: [Qwen3.8-Flash-Next](qwen38-flash-next.md).

Test setup: one RTX 5080 (16 GB) at 360 W, experts mostly in RAM (8.9 GiB of 63.3 GiB in VRAM), the NVFP4-DQ6_K pack, the
adapter checkpoint `ckpt_final` (core layers 16..31, coda LoRAs on 32..39, trained at 4 passes, `t_max` null). Build:
branch `loop-adapter` on 483f216d.

## Summary

- **Off by default and free when off.** Without `--loop-adapter` the build gives the same greedy tokens as 483f216d, byte
  for byte, and the same decode speed: -0.1% tokens/s over 16 warm repetitions per build, alternated A B B A, Welch t -0.3.
- **The loop matches the trained model.** At 2 passes the engine's greedy HumanEval+ code agrees more with the reference
  implementation's looped outputs than the stock engine does, and less with the reference's stock outputs (table below).
- **No measured quality gain on HumanEval+.** 153 of 164 stock, 151 / 152 / 153 at 2 / 3 / 4 passes: within the score's noise
  (about 3 items).
- **It costs decode speed in proportion to the passes:** 0.68x stock tokens/s at 2 passes, 0.57x at 3, 0.49x at 4.
- **Default 2 passes:** quality does not move between 2 and 4 passes, the cost does.

## Where it rounds

| Part | Format | Arithmetic |
|---|---|---|
| Entry, mixers, LoRA weights | fp32 from the checkpoint; per-pass gates and LoRA B folded on the host in double, rounded to fp32 once | |
| Grouped RMSNorm | fp32 | fp32 sums, eps 1e-6 |
| Entry and mixer low rank (128), LoRA (16) in decode | fp32 | one block per row and output, fixed order: a row's bits do not depend on the window |
| The same in the prompt path | fp32 | cuBLAS fp32 GEMM (no TF32) |
| LoRA inputs in decode | the layer's fp32 rows | |
| LoRA inputs in the prompt path | fp32 rows; the out, o and shared-down LoRAs read the f16 rows the base projection reads, widened | |
| A LoRA step's base kernels | the plain kernels (no fused mid chain, pair, wide QSA or read-fused router) | |

The reference implementation folds its LoRAs in bf16; this one keeps fp32.

## Kernel parity

`loop_parity` against a double reference at the model's geometry (max abs / max rel):

| Kernel | Error |
|---|---|
| Grouped RMSNorm | 6.5e-7 / 2.3e-7 |
| Workspace entry | 6.4e-7 / 2.4e-5 |
| Cross-pass mixer | 3.7e-7 / 1.3e-5 |
| LoRA, all 10 target shapes | at most 1.2e-6 / 7.0e-5 |
| Shared expert with its LoRAs (q8_1 rounding modelled) | 9.8e-6 / 1.4e-4 |

Every decode kernel gives a row the same bits alone and at every position of windows of 1..8 rows. The commit replays the
extra slots bit for bit (`dec_commit_parity --loop`).

## Measured

Decode: `basalt-bench -t conv,struct,prose -r 3 --seed 7`, production flags, repetitions 2..3. Prompt: 16384 tokens.
HumanEval+: QualityBench, greedy, thinking off, sandboxed. Agreement: the engine's greedy HumanEval+ code against the
reference implementation's greedy outputs (stock T1, looped T2), exact match and mean similarity.

| Run | conv ms/window | struct ms/window | prose ms/window | decode tok/s (conv / struct / prose) | prompt tok/s, 16k | HumanEval+ | code = reference stock (exact / similarity) | code = reference looped, 2 passes |
|---|---|---|---|---|---|---|---|---|
| Reference stock (not this engine) | | | | | | 138/164 | | |
| Reference looped, 2 passes (not this engine) | | | | | | 131/164 | | |
| Stock | 22.5 | 46.3 | 17.5 | 118.6 / 168.6 / 124.0 | 6058 | 153/164 | 34% / 0.860 | 25% / 0.835 |
| 2 passes | 34.0 | 67.9 | 26.2 | 80.7 / 114.8 / 85.0 | 4161 | 151/164 | 30% / 0.878 | 33% / 0.887 |
| 3 passes | 41.5 | 81.3 | 33.2 | 67.7 / 96.3 / 67.8 | 3250 | 152/164 | 35% / 0.893 | 36% / 0.891 |
| 4 passes | 46.2 | 96.2 | 37.2 | 58.7 / 81.3 / 58.6 | 2661 | 153/164 | 34% / 0.886 | 30% / 0.881 |
| Zeroed adapter, 4 passes | 45.7 | 96.8 | 38.1 | 59.3 / 80.7 / 57.8 | 2663 | 152/164 | 36% / 0.863 | 25% / 0.833 |

The reference runs used their own prompt, so their scores and this engine's are not on one scale; the agreement columns
compare the code only. A 65536-token prompt at 3 passes (past the 32768 cells `--kv-resident` keeps in VRAM) reads at
3197 tok/s.

Drafting does not change looped output: `--spec 1` and `--spec 7` give identical greedy tokens at 3 passes.

The zeroed adapter (every tensor 0: the entry returns the anchor, the mixers and LoRAs add nothing) runs the core again
on fresh state with the same input, so its output is the stock model's up to rounding: its code agrees with the references
as stock's does, and 12 of 32 greedy 256-token answers (QualityBench `spec_parity`) are identical to stock's. The LoRA
steps take the plain kernels, so the bits differ. With the real adapter 4 to 6 of 32 are identical to stock's.

A conversation parked and restored gives text that may differ from the unbroken run in a word or two, the same with and
without the adapter: the restored state reads the earlier replies as prompt text.

## Cost in memory

Each extra pass adds the core's state: 12 GDN states and 4 QSA caches per pass, so the KV cache is 2.0x stock at 4 passes and
1.33x at 2. The adapter's tables take 245 MiB of VRAM at 2 passes, 269 MiB at 3 and 292 MiB at 4; the expert cache sizes around them.
