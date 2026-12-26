# Clover-35B-A3B-Preview precision

The pack rounds and computes as every `qwen35moe` pack does: [compute detail](qwen35moe.md).

- **Drafting:** output with the block-diffusion draft pass is that of `--spec 0`, token for token, with one request or several. The pass only proposes tokens: the verify window decides every one that is written.
- **The draft pass:** its products run on the pack's rounded weights, and its gated delta-net preview in FP32 throughout. `block_draft_parity` compares the preview and the expert set with a double-precision reference.

## Quality against BF16

Method: the [quality suite](quality-suite.md). The reference is the BF16 model in vLLM (its layers are Qwen3.5-MoE's, so the
checkpoint loads under that architecture without the draft pass's tensors) writing its own greedy assistant turns, thinking off, for
the suite's 417 conversations, then its top-K log-probabilities over those streams. Every conversation is scored, the long ones
included (`--quality-max-context 34000`).

| KV cache | Conversations, rows | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fp16 | 417, 158,913 | 0.0253 ± 0.0010 | 0.0007 | 0.332 | 95.52 ± 0.14% | 1.0203 |
| int8 | 417, 158,913 | 0.0254 ± 0.0010 | 0.0007 | 0.341 | 95.51 ± 0.14% | 1.0206 |

Where it comes from, on the 21 conversations of `--smoke`, with the checkpoint's own PyTorch code run on weights decoded from the
pack:

| Weights | KLD mean | Top-1 |
| --- | ---: | ---: |
| BF16 checkpoint (what two BF16 implementations differ by) | 0.0043 | 98.18% |
| the pack's Q8_0 matrices and FP8 head, BF16 experts | 0.0056 | 97.89% |
| the pack's NVFP4 experts, the rest BF16 | 0.0203 | 96.13% |
| the whole pack | 0.0215 | 96.15% |
| the whole pack, in Basalt | 0.0216 | 96.11% |

The NVFP4 experts account for nearly all of it, and the engine adds nothing measurable to the pack's rounding.
