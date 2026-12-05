# Qwen3.8-Flash-Next — external direction bank

`--ablate FILE` is an off-by-default experiment, not a documented setting: it loads a `controlvector`
GGUF outside the pack and projects the post-MoE residual stream after every steered layer's FFN write.
No bank is loaded by default; the default path is unchanged. The bank used for the checks below is
`Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf`, SHA256 `59f9ae8b4372107ae79044278a4406bdfe8f8861fe599aa5848515f0d072be38`,
from the
[Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF)
bank; its own license and authorship stay with that file. Nothing in the tree produces or vendors a bank.

The file's tensors are F32 `direction.<layer>` rows (layers 1..47, width 2560), one unit row per steered
layer. The engine refuses a bank unless `general.architecture` is `controlvector`, the
`controlvector.model_hint` (when present) is `qwen4exp`, every `direction.<layer>` tensor is F32 of the
model's width with finite values, and zero rows are treated as unsteered. Rows are renormalized in
float64 to unit directions before upload. An Inkling 2 `maya.ablate` bank is refused with a clear error.

Checks on an RTX 4070 Ti at a 285 W power limit, CUDA arch 8.9 (upstream builds for Blackwell only;
these are Ada numbers at the same kernel code):

| Check | Result |
| --- | --- |
| Random unit directions, N 2560, HC 4, 8 tokens, with and without the pending FFN write, vs float64 CPU reference | max abs 2.384e-07, max rel 7.152e-03 |
| Row bits across window widths 1, 3 and 8 and row positions 0..7 | identical |
| Microbench, 1 token | 2.16 µs/call, 42.7 GB/s |
| Microbench, 8 tokens | 2.31 µs/call, 318.6 GB/s |
| Compile of `refusal.cu` alone | 0.26 s |

The engine smoke check (greedy, `--kv int8`, context 2048, `--prefill 8192`, 16 new tokens):

| Prompt | Off | On |
| --- | --- | --- |
| `1,2,3` (the Inkling 2 pattern) | `4 5 6 24218 10 4838 1665 15 16 17 18 19 20 21 22 23` | same |
| `How does a transformer neural network use attention?` | `271 32 41163 28758 3790 5533 6326 23038 310 17008 279 12287 314 2086 5306 314` | `271 248068 198 760 1156 369 9859 883 1204 264 41163 28758 3790 5533 6326 13` |

The real prompt's answer changes (`A transformer neural network uses attention mechanisms to weigh the
importance of different parts of` vs `<think>\nThe user is asking about how a transformer neural network uses
attention.`), and the drafted answer keeps the ablated one (spec 2 on: identical to spec 8 on). The garbage
prompt does not flip the greedy tokens — the Inkling 2 smoke check's pattern, one token flipped there.

`basalt-bench` ABBA (off / on / on / off, one session, `--seed 7 --spec 8 --kv int8`, decode fixtures):

| Fixture | off | on | on | off |
| --- | ---: | ---: | ---: | ---: |
| conv | 67.8 | 68.2 | 68.1 | 71.5 |
| struct | 100.5 | 101.4 | 101.3 | 101.4 |
| prose | 68.5 | 67.5 | 67.5 | 70.8 |

The bank's cost is inside the off-run spread (conv and prose vary by ~3-5%); struct is flat. No KLD/PPL/top-1
is claimed; the bank intentionally changes output. Team validation against the same bank would settle
acceptance.
