# Dory 2.0 precision

Where Dory 2.0 rounds and what that costs. Guide: [Dory 2.0 4B](../models/dory2.md).

## What it computes in

| Part | Format |
| --- | --- |
| Matrices | the release's NVFP4, MXFP8 or BF16, chosen per matrix, against bf16 activations |
| Norms, biases, convolutions | fp32, widened from the release's BF16 |
| K/V cache | fp16 |
| Attention | K, V, the scaled query and the probabilities in fp16, sums in fp32 |
| GDP state | fp32; bf16 with `--gdp-state bf16` |

Prompt rows and decode rows use the same formats. A prompt gives the same bits however it is cut. A chat's logits have the same bits
alone and beside other chats. `dory2_batch_test` and `dory2_forward_test` compare both. `--loop-draft` does not change the text.

## Quality against BF16

Method: the [quality suite](quality-suite.md). The reference is NVIDIA's BF16 release in vLLM, once per loop count. It wrote its own
greedy assistant turns at 4 loops (thinking off) for the suite's 417 conversations, 184,951 assistant tokens, and both references
score that text. Every conversation is scored, the long ones included (`--max-context 34000`).

| Pack | Loops | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 release | 2 | 0.0191 ± 0.0006 | 0.0021 | 0.189 | 94.96 ± 0.15% | 1.0250 ± 0.0009 |
| NVFP4 release | 4 | 0.0188 ± 0.0006 | 0.0019 | 0.189 | 95.15 ± 0.15% | 1.0259 ± 0.0010 |
| BF16 release | 2 | 0.0004 ± 0.00001 | 0.00005 | 0.003 | 99.16 ± 0.03% | 0.9996 ± 0.0001 |
| BF16 release | 4 | 0.0004 ± 0.00001 | 0.00005 | 0.003 | 99.32 ± 0.02% | 0.9997 ± 0.0001 |

The BF16 pack holds the reference's own weights, so its rows show what the engine's rounding costs. Almost all of the NVFP4 pack's
distance comes from the release's quantized weights.

## GDP state in bf16

`--gdp-state bf16` rounds the state after every token, which costs a little quality. It is off by default. The same suite and
references, NVFP4 pack:

| Loops | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio | KLD against fp32, paired | Top-1 against fp32, paired |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0195 ± 0.0006 | 0.0021 | 0.192 | 94.94 ± 0.15% | 1.0252 ± 0.0009 | +0.00032 ± 0.00005 | -0.019 ± 0.018 points |
| 4 | 0.0191 ± 0.0006 | 0.0019 | 0.192 | 95.11 ± 0.15% | 1.0261 ± 0.0009 | +0.00028 ± 0.00003 | -0.034 ± 0.016 points |

## Commands

```sh
Q=tools/quality_suite
python3 $Q/gen.py --model BF16_DIR --data DATA_DIR --out WORK --loops 4
python3 $Q/extract.py WORK/corpus.jsonl WORK/ref.safetensors --model BF16_DIR --loops 2
python3 $Q/slim_ref.py WORK/ref.safetensors WORK/ref_assistant.safetensors --roles 1
python3 $Q/basalt_score.py --pack PACK --ref WORK/ref_assistant.safetensors --out DIR --max-context 34000 \
    --engine-flags "--loops 2 --loop-draft 7"
python3 $Q/score.py WORK/ref_assistant.safetensors --basalt DIR/conv_*.txt
```

`--loop-draft 7` lets the scorer read 8 rows at a time. It does not change their bits.
