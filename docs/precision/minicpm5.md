# MiniCPM5 KV precision

Experimental INT8 reduces KV storage by **48.44%**. At 131,072 positions it saves 1,736 MiB for the target alone or 2,046 MiB with DSpark. These figures cover cache data and scales only.

The target and DSpark share a cache format. Each layer stores two 128-channel heads for each of K and V per position. FP16 takes 1024 bytes per position per layer. INT8 stores 512 signed codes and eight FP16 scales (528 bytes). Each group of 64 values uses its maximum absolute value divided by 127, rounded to FP16. Codes round to nearest against that scale. Checkpoints preserve both codes and scales.

| Layers at 131072 positions | FP16 | INT8 |
| --- | ---: | ---: |
| Target (28) | 3584 MiB | 1848 MiB |
| Target and DSpark (33) | 4224 MiB | 2178 MiB |

The [replay test](../models/minicpm5.md#check-session-replay) checks exact equality within each format. INT8 can change logits and draft acceptance.

## INT8 against FP16 KV

Both runs used the same MiniCPM5-15B-A2.5B NVFP4 weights. **FP16 refers only to the KV cache.** The target ran with 64 experts on the GPU and 96 in RAM per layer, with drafting off.

For each of 45 prompts, the target generated up to 64 greedy tokens with FP16 KV. Both formats then scored the same 2,689 tokens through teacher-forced decode. Each position had the same preceding tokens in both runs. Metrics weight each scored token equally. The intervals come from 2,000 paired bootstrap resamples of whole conversations.

| Metric | INT8 relative to FP16 KV | 95% interval |
| --- | ---: | ---: |
| Mean KLD (nats/token), FP16 → INT8 | 0.00321 | 0.00235–0.00424 |
| Top-1 agreement | 98.14% | 97.62–98.65% |
| PPL ratio, INT8 / FP16 | 1.00282 | 1.00059–1.00520 |

Top-1 differed at **50 positions across 28 of 45 conversations**. The 98.14% agreement describes individual predictions. Free-running answers can diverge after the first difference. PPL rose from 1.23691 to 1.24040 (+0.28%) on tokens selected by the FP16 baseline itself. This measures how the cache change affects those predictions, not general language quality.

The sample covers chat, code, reasoning, multilingual and tool prompts, plus three long prompts (4,132, 8,356 and 12,486 tokens). The long prompts share article prefixes, so the bootstrap treats correlated examples as independent. The 128K figures above describe storage only. This diagnostic does not establish quality at 128K or satisfy the [quality suite](quality-suite.md) requirement for a BF16 reference.
