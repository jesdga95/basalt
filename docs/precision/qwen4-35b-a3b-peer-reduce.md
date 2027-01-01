# Qwen4-35B-A3B precision with peer-side prompt reduction

What peer-side FP32 reduction (`PeerShare::Reduce`) changes in the rounding of
[Qwen4-35B-A3B](qwen4-35b-a3b.md#prompt-rows-on-a-peer) under `--gpu-mode peer`, and what it costs against raw row return
and the BF16 reference.

## What changes

On routed-only prompt chunks under `6,144` tokens, `balance_peer_layer` keeps its raw-return expert prefix (`take`) fixed and
enables `PeerShare::Reduce` only when returning a single `[T, N]` FP32 sum strictly lowers modeled layer time at that
assignment:

- **Expert assignment and activation precision:** unchanged for identical routing, placement, and link rates. Main GPU, peer
  GPU, and CPU compute the same experts in the same formats as raw return, so experts do not migrate between main FP4 (W4A4)
  and peer int8 MMQ (W4A8) activations.
- **FP32 summation order:** on layers where reduction wins, the peer deterministically accumulates its weighted expert
  outputs in expert-ID order into a preallocated `[T, N]` FP32 buffer, and `moe_combine_peer` folds the remaining main and
  CPU experts into that partial sum in router order. Layers where raw return wins stay bitwise identical. Decode does not
  change.

## Quality suite

Scored on the full [quality suite](quality-suite.md) (`Qwen4-35B-A3B-NVFP4.basalt`, `ref_qwen4_35b_assistant.safetensors`,
`417` conversations, `205,459` assistant rows, `--kv fp16 --expert-cache 2048 --prefill 2048 --adapt-swaps 0
--peer-adapt-swaps 0`, `--quality-max-context 36864`, RTX 5090 600 W + RTX 4090 450 W, 2,000 conversation-bootstrap
resamples, 1 SE).

To exercise peer-side reduction broadly across both short and long conversations while keeping expert placement identical
between builds, the peer card is constrained via `--peer-reserve-mib` (`19512` baseline / `19496` candidate, offsetting the
`16 MiB` fixed `[2048, 2048]` FP32 reduction buffer) to a matched RAM-spilling tier of `2,048` main VRAM (20%), `2,351`
peer GPU (23%), and `5,841` RAM-only experts (57%). On this placement, `309/417` conversations exercise active peer-side
reduction (`1,780/2,840` routed layers on the 7 long conversations under `--reproducible`, plus `32–40/40` layers on sampled
short conversations).

| Mode and build (`a17557a0a8` vs `4c84ee1b8a`) | Scope | KLD mean | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| default (`27.9/26.3 GB/s`), raw | all 417 (205,459 rows) | 0.071303 ± 0.003785 | 93.6615 ± 0.2562% | 1.046212 ± 0.002670 |
| default (`27.9/26.3 GB/s`), peer reduce | all 417 (205,459 rows) | 0.071467 ± 0.003791 | 93.6547 ± 0.2529% | 1.046489 ± 0.002722 |
| `--reproducible` (`28.4/28.4 GB/s`), raw | all 417 (205,459 rows) | 0.071303 ± 0.003785 | 93.6615 ± 0.2562% | 1.046212 ± 0.002670 |
| `--reproducible` (`28.4/28.4 GB/s`), peer reduce | all 417 (205,459 rows) | 0.071488 ± 0.003792 | 93.6562 ± 0.2531% | 1.046556 ± 0.002726 |
| default, raw | 7 long (4,011 rows) | 0.057494 ± 0.003699 | 94.0165 ± 0.3215% | 1.042865 ± 0.007947 |
| default, peer reduce | 7 long (4,011 rows) | 0.059396 ± 0.002273 | 93.8170 ± 0.1896% | 1.039561 ± 0.008129 |
| `--reproducible`, raw | 7 long (4,011 rows) | 0.057494 ± 0.003699 | 94.0165 ± 0.3215% | 1.042865 ± 0.007947 |
| `--reproducible`, peer reduce | 7 long (4,011 rows) | 0.060150 ± 0.002916 | 93.9417 ± 0.2338% | 1.043546 ± 0.010701 |

Paired on the same rows (peer reduce minus raw, 2,000 conversation-bootstrap resamples, 1 SE):

- **Default (`27.9/26.3 GB/s`, `309/417` convs changed, `146` KLD lower / `163` higher):** KLD `+0.000164 ± 0.000253`
  (`+0.65 SE`), top-1 `-0.0068 ± 0.0297` points (`-0.23 SE`, `+2,123 / -2,137` hits), PPL ratio `+0.000277 ± 0.000427`
  (`+0.65 SE`). On the 7 long conversations: KLD `+0.001902 ± 0.002690`, top-1 `-0.1995 ± 0.1717` points, PPL ratio
  `-0.003304 ± 0.001994`.
- **`--reproducible` (`28.4/28.4 GB/s`, `309/417` convs changed, `145` KLD lower / `164` higher):** KLD
  `+0.000185 ± 0.000251` (`+0.74 SE`), top-1 `-0.0054 ± 0.0296` points (`-0.18 SE`, `+2,121 / -2,132` hits), PPL ratio
  `+0.000345 ± 0.000426` (`+0.81 SE`). On the 7 long conversations: KLD `+0.002656 ± 0.001482`, top-1 `-0.0748 ± 0.1552`
  points, PPL ratio `+0.000681 ± 0.002941`.

All full-suite paired metrics are within 1 SE of zero in both modes.

```sh
basalt-bench --model Qwen4-35B-A3B-NVFP4.basalt --quality ref_qwen4_35b_assistant.safetensors --quality-max-context 36864 -o json -- --gpu 0,1 --gpu-mode peer --kv fp16 --expert-cache 2048 --peer-reserve-mib 19512 --prefill 2048 --adapt-swaps 0 --peer-adapt-swaps 0
basalt-bench --model Qwen4-35B-A3B-NVFP4.basalt --quality ref_qwen4_35b_assistant.safetensors --quality-max-context 36864 -o json -- --gpu 0,1 --gpu-mode peer --kv fp16 --expert-cache 2048 --peer-reserve-mib 19496 --prefill 2048 --adapt-swaps 0 --peer-adapt-swaps 0
```
