# Qwen4-35B-A3B precision with MXFP8 peer prompt prefill

What zero-copy MXFP8 peer prompt prefill (`moe_mxfp8_peer.cu` via `PeerShare`) changes in the rounding of
[Qwen4-35B-A3B](qwen4-35b-a3b.md#prompt-rows-on-a-peer) under `--gpu-mode peer`, and what it costs against streaming
peer-resident MXFP8 experts to the main card and against the BF16 reference.

## What changes

On routed-only prompt chunks under `6,144` tokens (and within `--prefill`), `balance_peer_layer` assigns a prefix of each
layer's peer-resident MXFP8 experts to execute in place on the peer GPU instead of streaming their blobs over PCIe to the
main card:

- **Activation precision:** the main card computes MXFP8 prompt experts with MXFP8 activations (W8A8 block-scaled FP8
  tensor cores). Experts assigned to the peer card run `expert_tile.cuh`'s `kMxfp8` BF16 `m16n8k16` tensor-core tiles
  with BF16 activations (W8A16) directly over peer-resident MXFP8 blobs (the same tile arithmetic used by decode), with
  FP32 accumulation.
- **FP32 summation order:** on layers where peer-side reduction (`PeerShare::Reduce`) lowers modeled layer time, the peer
  accumulates its weighted expert outputs in expert-ID order into a preallocated `[T, N]` FP32 buffer before returning
  that sum to `moe_combine_peer`. Decode, single-card MXFP8, and NVFP4 paths do not change.

## Quality suite

Scored on the full [quality suite](quality-suite.md) (`Qwen4-35B-A3B-MXFP8.basalt`, `ref_qwen4_35b_assistant.safetensors`,
SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`, `417` conversations, `205,459` assistant rows,
`--kv fp16 --expert-cache 5120 --prefill 2048 --adapt-swaps 0 --peer-adapt-swaps 0 --reproducible`,
`--quality-max-context 36864`, RTX 5090 `600 W` + RTX 4090 `450 W`, `2,000` conversation-bootstrap resamples, `1 SE`).

Both builds hold the same `50/50` tier split (`5,120` main VRAM `15.5 GiB`, `5,120` peer GPU `15.5 GiB`, `0` RAM-only
experts; `7,428` baseline / `7,409` candidate peer-resident experts including cold main-cache mirrors). On this placement,
`309/417` conversations (`134,034/205,459` assistant rows, including all `7/7` long conversations) change outputs via
active MXFP8 peer prompt prefill.

| Mode and build (`f176a92957` vs `03d12ea967`) | Scope | KLD mean | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| `--reproducible` (`28.4/28.4 GB/s`), main-only stream | all 417 (205,459 rows) | 0.039517 ± 0.002058 | 95.3314 ± 0.1853% | 1.011694 ± 0.000870 |
| `--reproducible` (`28.4/28.4 GB/s`), MXFP8 peer prefill | all 417 (205,459 rows) | 0.039267 ± 0.002045 | 95.3168 ± 0.1879% | 1.011599 ± 0.000834 |
| `--reproducible`, main-only stream | 7 long (4,011 rows) | 0.031652 ± 0.001611 | 95.7118 ± 0.1987% | 1.012427 ± 0.003522 |
| `--reproducible`, MXFP8 peer prefill | 7 long (4,011 rows) | 0.031102 ± 0.001163 | 95.6121 ± 0.2345% | 1.010221 ± 0.002839 |

Paired on the same rows (MXFP8 peer prefill minus main-only stream, `2,000` conversation-bootstrap resamples, `1 SE`):

- **All 417 conversations (`309/417` convs changed, `164` KLD lower / `145` higher):** KLD `-0.000250 ± 0.000230`
  (`-1.09 SE`), top-1 `-0.0146 ± 0.0290` points (`-0.50 SE`, `+1,997 / -2,027` hits), PPL ratio `-0.000096 ± 0.000393`
  (`-0.24 SE`).
- **7 long conversations (`7/7` changed, `3` KLD lower / `4` higher):** KLD `-0.000550 ± 0.001682` (`-0.33 SE`), top-1
  `-0.0997 ± 0.3179` points (`-0.31 SE`, `+70 / -74` hits), PPL ratio `-0.002206 ± 0.002335` (`-0.94 SE`).

All paired top-1 and PPL deltas are within `1 SE` of zero, and mean KLD is slightly lower (`-1.09 SE`) on the full suite.

```sh
basalt-bench --model Qwen4-35B-A3B-MXFP8.basalt --quality ref_qwen4_35b_assistant.safetensors --quality-role assistant --quality-max-context 36864 --quality-boot 2000 -o json -- --gpu 0,1 --gpu-mode peer --kv fp16 --expert-cache 5120 --prefill 2048 --adapt-swaps 0 --peer-adapt-swaps 0 --reproducible
```
