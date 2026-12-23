# Clover-35B-A3B-Preview precision

The pack rounds and computes as every `qwen35moe` pack does: [compute detail](qwen35moe.md).

- **Quality against BF16:** not measured. There is no [quality suite](quality-suite.md) reference for this model yet.
- **Drafting:** output with the block-diffusion draft pass is that of `--spec 0`, token for token, with one request or several. The pass only proposes tokens: the verify window decides every one that is written.
- **The draft pass:** its products run on the pack's rounded weights, and its gated delta-net preview in FP32 throughout. `block_draft_parity` compares the preview and the expert set with a double-precision reference.
