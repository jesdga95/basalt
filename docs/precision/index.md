# Precision

Each model has one page for what it computes in and what each rounding costs. The method is shared: the
[quality suite](quality-suite.md).

- [Qwen3.8-Flash-Next](qwen38-flash-next.md): stages, prefill, the measured costs, drafting and the lossy flags.
- [Flash-Next looped adapter](looped-adapter.md): what `--loop-adapter` computes in, kernel parity, and what each pass count
  costs in speed and quality.
- [Flash-Next EXL3 packs](exl3.md): the expert format, kernel parity, and measured quality and speed.
- [DeepSeek-V4.1-Flash](deepseek41.md): stages, the prompt path, verify windows, quality against its BF16 reference and the lossy
  routing flags.
- [Calibrated NVFP4 packs](calibrated-nvfp4.md): routed experts rounded against their inputs' statistics (weighted scales, GPTQ error
  feedback, on the GPU), how to build one, and what it buys Qwen4-35B-A3B.
- [Qwen3.8-27B](qwen38-27b.md): the dense stack's roundings and quality against its BF16 reference.
- [Qwen4-35B-A3B](qwen4-35b-a3b.md): the pack's per-part formats, decode and prompt roundings, and quality against its BF16
  reference by kind.
- [Qwen4-35B-A3B automatic prefill](qwen4-35b-a3b-prefill.md): the effect of overlapping direct n-gram reads on decode quality.
- [Qwen4-35B-A3B in tensor mode](qwen4-35b-a3b-tensor.md): how two cards sum their halves, and the cost against one card and BF16.
- [Qwen4-35B-A3B peer-side prompt reduction](qwen4-35b-a3b-peer-reduce.md): fixed-split peer-side FP32 reduction in routed prompt prefill, and paired quality-suite results against raw return.
- [Qwen3.6-35B-A3B](qwen36-35b-a3b.md): NVFP4 routed experts, KV cache roundings, and quality against its BF16 reference.
- [Qwen3.6-35B-A3B, compute detail](qwen35moe.md): the experts' roundings in decode and in prompt chunks, and long-prompt quality.
- [Hy4.1-flash](hy41-flash.md): expert formats (Q6_K, Q5_K, NVFP4, STQ `PAIR1` v8), placement, KV cache formats and long-context drafting against its BF16 reference.
- [Hy4-flash](hy4-flash.md): weights, stages, the attention caches, drafting, quality against its BF16 reference and the lossy
  routing flags.
- [Inkling 2 Mini](inkling2.md): weights, stages, the attention caches and quality against its reference (the release with
  its experts dequantized to BF16, not a true BF16 model).
- [Gemma 4](gemma4.md): weights, stages, the attention caches, quality against its BF16 reference (the CPU experts included).
- [ERNIE-5.5-Flash](ernie55.md): weights, stages, the HCA/MLA-DSA attention caches, drafting and the lossy routing flags.
- [Mistral 5 Nano](mistral5.md): the pack's per-part formats (the release's MXFP4 experts bit for bit, MXFP8 projections), the prompt and
  decode roundings, the image encoder against a float32 reference, and quality against the vLLM BF16 reference by kind.
- [Muse Glimmer 1.5](museglimmer.md): NVFP4 and dense STQ (`PAIR1`) weights, decode and prompt roundings, KV caches, and quality against its BF16 reference.
- [GLM-5.3-Flash](../models/glm-5-3-flash.md): what it computes in and what each rounding costs, in its guide rather than a page of
  its own - quality against the BF16 base, the engine measured against llama.cpp reading the same IQ1_S bytes, and the tensor audit of
  the pack beside both ([parity](../models/glm-5-3-flash.md#parity), [against the BF16
  reference](../models/glm-5-3-flash.md#against-the-bf16-reference)).
- [How quality is measured](quality.md): the suite in brief, the lossy routing flags, greedy identity and wikitext KLD
  (its BF16 bases and reproduction commands).
- [Quality suite](quality-suite.md): the quality measure. A stored BF16 reference on chat conversations, scored by KLD, top-1
  and PPL ratio with conversation-bootstrap error bars, paired A/B and a smoke slice.
