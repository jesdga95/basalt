# Runtime QSA LoRA precision

A Qwen4 or Flash-Next pack can load one `--qsa-lora FILE[:SCALE]` on a single GPU. The file holds Q and V
projections for full-attention layers. The pack's projection runs first. For each selected projection the engine adds
`SCALE * entry_scale * B(Ax)` to its output before the attention postprocessing or KV append. Omitting the file
uses the original model. Set `SCALE` to zero to check the base computation with the adapter allocated.

Both factors and the two matrix-vector accumulations use FP32. Decode reads FP32 input. Prefill reads its FP16
input and stores the sum in the projection's original format, FP32 or BF16. A fixed reduction order makes the
delta for the same input independent of the row's position or verification width. Q and V have disjoint scratch
space. Each projection allocates `4 × rank × (input width + output width + 512)` device bytes. The on-disk
conversation cache must be off because its model identity does not include adapter weights.

## Preparing an adapter

Use `python tools/tjlora/convert_peft_to_tjlora.py PEFT_DIR adapter.tjlora` for paired `q_proj` or `v_proj`
factors with uniform PEFT rank and alpha. Standard LoRA uses `alpha / rank` and rank-stabilized LoRA uses
`alpha / sqrt(rank)`. The runtime checks dimensions against the loaded pack and accepts ranks from 1 to 64.

To combine compatible adapters, use `python tools/tjlora/blend_tjlora.py out.tjlora --rank 8 --item 0.5:a.tjlora --item 0.5:b.tjlora`.
The blend operates on scaled weight deltas. Reducing the rank can discard information. The tool reports the
relative Frobenius norm of the discarded singular values for each projection.

## Measurement

The [quality suite](quality-suite.md) used the published Qwen4-35B-A3B BF16 assistant reference and the same
Qwen4-35B-A3B Uncensored NVFP4 pack in both arms. The test adapter comes from
`qsa_lora_parity --write-fixture fixture.tjlora`. It contains deterministic rank-8 Q and V factors for layer 39.
The fixture tests the numerical path. A trained adapter needs its own evaluation for its intended task.

| Metric | Base pack | With fixture | Paired base minus fixture |
| --- | ---: | ---: | ---: |
| Mean KLD | 0.1477974 ± 0.0072241 | 0.1477971 ± 0.0072231 | +0.0000003 ± 0.0000145 |
| Top-1 agreement (%) | 90.5290107 ± 0.3564991 | 90.5226834 ± 0.3570601 | +0.0063273 ± 0.0090109 pp |
| PPL / reference PPL | 1.1437157 ± 0.0075708 | 1.1437134 ± 0.0075696 | — |

Both runs cover 205,459 assistant positions in 417 conversations. Uncertainty is one
standard error from 2,000 whole-conversation bootstrap resamples. The scorer uses the top 256 returned entries
and bounds missing reference IDs by the row minimum. PPL excludes the one position whose next token was
outside the reference top-K. Absolute values include the difference between the pack and the reference.
