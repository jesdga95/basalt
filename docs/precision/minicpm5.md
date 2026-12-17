# MiniCPM5 KV precision

The target and DSpark share a cache format. Each layer stores two 128-channel heads for each of K and V per position. FP16 takes 1024 bytes per position per layer. Experimental INT8 stores 512 signed codes and eight FP16 scales (528 bytes). Each group of 64 values uses its maximum absolute value divided by 127, rounded to FP16. Codes round to nearest against that scale. Checkpoints preserve both codes and scales.

| Layers at 131072 positions | FP16 | INT8 |
| --- | ---: | ---: |
| Target (28) | 3584 MiB | 1848 MiB |
| Target and DSpark (33) | 4224 MiB | 2178 MiB |

The [replay test](../models/minicpm5.md#check-session-replay) checks exact equality within each format. INT8 can change logits and draft acceptance. Its KLD, top-1 agreement and perplexity cost against a BF16 reference have not been measured.
