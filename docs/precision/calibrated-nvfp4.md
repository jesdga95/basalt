# Calibrated NVFP4 packs

A BF16 or FP8 checkpoint's routed experts are rounded to NVFP4 by the converter. By default each 16 values take the UE4M3
scale with the least squared error, chosen from half to four times amax / 6. This needs no data and is deterministic.
A calibrated pack rounds the same experts against statistics of the inputs those experts see. The format, the byte layout
and the decode speed do not change. Only the codes and scales do.

## What changes

- **Weighted scales.** Each column's error counts in proportion to the mean square of that column's inputs. These are the
  tokens routed to that expert, plus 16 tokens' worth of the layer's mean, so that a rarely routed expert leans on its layer.
- **Error feedback (GPTQ).** Columns are rounded in order. Each column's error moves the columns not yet rounded, through the
  inverse Cholesky factor of the inputs' second moment H (damped by 0.01 times its mean diagonal, in blocks of 128 columns).
  A group's UE4M3 scale is picked when the group is reached, from its values after the earlier columns' errors have moved
  them (the weighted search, with H's diagonal as weights).
  - Gate and up: H is the layer's routed input correlation, scaled by each expert's own mean squares.
  - Down: H is each expert's own sum of h hᵀ over its routed tokens, where h = silu(x W_gate) * (x W_up). The layer's mean
    is added as a prior.

`checkpoint.nvfp4_quantize` is the shared rule (`checkpoint_qwen35.fp4q_rows` and `fp4q_gptq`). Two GPU paths cover the
two cases:

- **Calibrated or `--expert-device cuda` (`nvfp4_gptq_cuda`):** Qwen4 MoE's `CheckpointExperts` runs `fp4q_rows` and
  `fp4q_gptq` in torch when `--expert-device cuda` is passed.
- **Uncalibrated BF16 rows (`fp4q_cuda`):** `checkpoint_qwen35.fp4q_bf16` (used by the Gemma 4, Qwen 3.5/3.6, Hy4-flash
  and Inkling 2 converters) calls `tools/convert/fp4q_cuda.cu` when its shared library is built beside `fp4q_cuda.py`,
  producing output bit-identical to `fp4q_rows` without torch, and falls back silently to `fp4q_rows` on the CPU when
  the library is absent or no GPU answers. Build from `tools/convert/`:

  ```sh
  nvcc -O3 -fmad=false -arch=sm_120 -I../../include -Xcompiler -fPIC --shared -o libfp4q_cuda.so fp4q_cuda.cu   # Linux
  nvcc -O3 -fmad=false -arch=sm_120 -I../../include --shared -o fp4q_cuda.dll fp4q_cuda.cu                      # Windows
  ```

## Building one

1. Collect the statistics with `tools/convert/qwen4_expert_stats.py`.
   - It runs the model in vLLM over calibration conversations and hooks every routed MoE block. Routing is the router's
     top-k.
   - The conversations come from three sets: [smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (chat),
     [aya_dataset](https://huggingface.co/datasets/CohereForAI/aya_dataset) (its non-English rows) and
     [self-oss-instruct-sc2](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) (code). None of
     them is a quality-suite source.
   - It writes per layer: the inputs' squares (`x2`, `h2`), the routed tokens (`n`), the layer's correlations (`cx`,
     `ch`) and each expert's own down second moment (`hh`).

   ```
   python3 tools/convert/qwen4_expert_stats.py --model CHECKPOINT_DIR --data DATA_DIR --out stats.npz
   ```

2. Convert with the statistics:

   ```
   python3 tools/convert/convert.py --checkpoint CHECKPOINT_DIR --out MODEL.basalt --expert-stats stats.npz --expert-device cuda
   ```

   - The statistics file decides the rule. A file with only `x2`, `h2` and `n` gives weighted scales. One that also holds
     `cx` and `ch` gives error feedback, and `hh` gives the down matrices their own H.
   - `--expert-device cuda` rounds a layer at a time on the GPU, `--expert-batch` experts at once (32 by default, which
     fits a 32 GB card for Qwen4-35B-A3B). It needs torch with CUDA.
   - Without `--expert-device cuda` the same rule runs on the CPU workers. That route is much slower with error feedback,
     because the column loop runs in Python for every matrix.
   - The two routes apply the same rule, but float sums run in a different order. The last bits can then move a near tie
     between two scales' errors, and the error feedback through H's inverse. So a few bytes differ: on a Qwen4-35B-A3B
     layer, 99.993% of bytes are equal.

The pack records the rule it was built with in `meta.checkpoint.experts.repack`.

## Qwen4-35B-A3B

The [quality suite](quality-suite.md) subset (chat, multilingual and 20 code conversations, 139,711 rows). The packs differ
only in their experts' rounding and the n-gram table's format. The reference is the vLLM BF16 model. `unsloth UD-Q4_K_XL` is
the GGUF scored on the same rows. Its experts average about 5.3 bits per weight (Q4_K to Q6_K by layer), against NVFP4's 4.5.

| Experts | n-gram table | KLD mean | Top-1 | chat KLD | multi KLD | code KLD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Model Optimizer's rule (scale amax / 6) | Q8_0 | 0.1191 | 90.87% | 0.1230 | 0.1488 | 0.0197 |
| least-squares scales | Q8_0 | 0.1037 | 91.43% | 0.1074 | 0.1288 | 0.0178 |
| weighted scales | Q8_0 | 0.1016 | 91.56% | 0.1055 | 0.1255 | 0.0171 |
| weighted scales | IQ4_NL | 0.1029 | 91.56% | 0.1064 | 0.1281 | 0.0176 |
| error feedback (gate/up layer H, down own H) | IQ4_NL | 0.0966 | 91.86% | 0.0980 | 0.1256 | 0.0157 |
| unsloth UD-Q4_K_XL | IQ4_NL | 0.0675 | 93.30% | 0.0683 | 0.0881 | 0.0108 |

Paired against the first row, error feedback lowers KLD by 0.0225 ± 0.0013 and raises top-1 by 0.99 ± 0.08 points.
