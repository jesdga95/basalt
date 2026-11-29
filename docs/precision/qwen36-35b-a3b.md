# Qwen3.6-35B-A3B precision

What the `qwen35moe` pack costs against the BF16 model. What each stage stores and where it rounds is in
[compute detail](qwen35moe.md); the method is the [quality suite](quality-suite.md).

- **KV cache:** `--kv fp16` (default), `--kv int8` and `--kv nvfp4`; the rounding is the one in
  [Qwen3.8-27B](qwen38-27b.md#where-each-stage-rounds).
- **Drafting:** greedy output with `--spec` on is bitwise identical to plain decoding.

## Quality against BF16

Method: the [quality suite](quality-suite.md). The reference is the BF16 model in vLLM writing its own greedy assistant turns
(thinking off, Qwen's chat template) for the suite's 417 conversations, then its top-K log-probabilities over those streams. The
pack scores through the decode path with every conversation, the long ones included (`--quality-max-context 34000`), on the
RTX 5090 alone.

| Pack | Conversations, rows | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 experts, Q8_0 attention, FP8 head | 417, 190,794 | 0.0119 ± 0.0004 | 0.0002 | 0.147 | 96.82 ± 0.10% | 1.0113 |

The reference and its corpus are in [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2)
(`qwen36-35b-a3b/`).
