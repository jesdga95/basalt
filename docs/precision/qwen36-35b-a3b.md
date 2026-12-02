# Qwen3.6-35B-A3B precision

What the `qwen35moe` pack costs against the BF16 model. What each stage stores and where it rounds is in
[compute detail](qwen35moe.md); the method is the [quality suite](quality-suite.md).

- **KV cache:** `--kv fp16` (default), `--kv int8`, `--kv nvfp4` and the experimental `--kv k8v5`; the rounding is the one
  in [Qwen3.8-27B](qwen38-27b.md#where-each-stage-rounds). `k8v5` stores K as Q8_0 blocks and V as Q5_1 blocks, both turned
  by the normalized Hadamard transform, and turns the output back after attention; one card and not with `--kv-resident`.
- **Drafting:** greedy output with `--spec` on is bitwise identical to plain decoding.

## Quality against BF16

Method: the [quality suite](quality-suite.md). The reference is the BF16 model in vLLM writing its own greedy assistant turns
(thinking off, Qwen's chat template) for the suite's 417 conversations, then its top-K log-probabilities over those streams. The
pack scores through the decode path with every conversation, the long ones included (`--quality-max-context 34000`), on the
RTX 5090 alone.

| Pack | Conversations, rows | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 experts, Q8_0 attention, FP8 head | 417, 190,794 | 0.0119 ± 0.0004 | 0.0002 | 0.146 | 96.85 ± 0.09% | 1.0113 |

The reference and its corpus are in [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2)
(`qwen36-35b-a3b/`).

## Wikitext KLD

100 chunks of 512 tokens, 25,500 rows, one RTX 5090 at 475 W, `--spec 5`, one-token verify windows:

| KV cache | KLD mean | KLD p99.9 | Top-1 | PPL |
| --- | ---: | ---: | ---: | ---: |
| fp16 | 0.01289 | 0.405 | 94.73% | 6.7335 |
| int8 | 0.01284 | 0.350 | 94.73% | 6.7336 |
| k8v5 | 0.01320 | 0.344 | 94.76% | 6.7332 |
| nvfp4 | 0.01630 | 0.476 | 93.99% | 6.7538 |

Paired over the 100 chunks, 95% chunk-bootstrap interval: k8v5 against int8 dKLD +0.00036 [+0.00016, +0.00055] and
top-1 +0.02 [-0.13, +0.18] points (a measurable, small cost); against fp16 +0.00030 [+0.00014, +0.00048] and +0.02 points;
against nvfp4 -0.00310 [-0.00347, -0.00275] and +0.77 [+0.54, +1.00] points (better). Two runs of one format are row-for-row
identical, and so are T 3 windows against T 1 (5,100 of 5,100 rows bitwise equal). At 16,384 tokens prefill is 22,217 tok/s
against int8's 28,599 and fp16's 24,815; struct decode is 1,129 tok/s against 1,181 and 1,182.
