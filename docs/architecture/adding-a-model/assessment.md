# Assess a checkpoint

[Adding a model](../adding-a-model.md) · Next [Performance budget](performance.md)

Before writing a kernel, work out which tensors a generated token touches, where those bytes can live
and which reference will tell you whether the result is right. Put the answers in the design discussion
or PR. Keep scratch calculations out of the repository.

## Trace one token and one prompt

Pin the checkpoint revision, configuration, tokenizer, license and upstream forward implementation.
Follow a prompt through the first decode step. Repeat where the attention pattern changes.
Read the tensor index alongside the code. Configuration defaults can differ from the released weights.

| Inspect | Record for each distinct layer or operation |
| --- | --- |
| Layer schedule | Order, repeats, hidden widths, residual paths, normalization and accumulation types |
| Attention | Query and KV heads, dimensions, scaling, RoPE positions, masks, sliding window, sparse selection and ties |
| Experts | Counts, top-k, groups, shared branch, selection bias, renormalization and activation |
| State | Recurrent and convolution history, cache layout, absolute positions and update order |
| Extra embeddings | Engram or PLE hashing, history, table placement, lookup frequency and padding |
| Output | Tied weights, vocabulary padding, logits transforms and special IDs |
| Inputs | Pre-tokenizer, template, protocol, image or video encoder and positional tracks |
| Drafting | Target taps, shared weights, vocabulary map, block width, correction and commit rules |

For each row identify the Basalt implementation, its shape and dtype restrictions, and a test that would
fail if those assumptions were wrong. Classify it as reuse, parameterization, shared extension or new
model code. Check the old model again whenever a shared assumption changes.

## Find the closest existing implementation

| Need | Start here | Check before reusing |
| --- | --- | --- |
| Dense GDN and gated attention | [Dense stack](../../../include/basalt/dense/model.hpp) | Geometry, layer schedule, drafter and gate conventions |
| Expert execution | [ExpertTier](../../../include/basalt/core/expert_tier.hpp) | Layout, activation type, admission and RAM fallback |
| Peer prompt staging | [PromptStage](../../../include/basalt/core/prompt_stage.hpp) | Eligible layers, transfer sizes and buffer lifetime |
| Growing state | [ElasticArray](../../../include/basalt/core/elastic_array.hpp) and [KV pool](../../../include/basalt/core/pooled_kv.hpp) | Growth granularity, slot ownership and rollback |
| Weight reads | [LoadPlan](../../../include/basalt/core/loader.hpp) | File ranges, transforms and readiness dependencies |
| Sampling and telemetry | [HeadDraws](../../../include/basalt/core/head_draws.hpp) and [tier reports](../../../include/basalt/core/tier_reports.hpp) | Row order, stream and layer order |
| Kernels | [Shared kernels](../../../src/kernels) and the closest model's parity tests | Widths, strides, tail padding, reduction order and dispatch |

Hy4 first computed RAM experts privately. Moving that work into the shared tier also gave it placement
and admission. Check the shared path before designing a scheduler. See the [three ports](examples.md).

## Decide what fits

Pick a representative Blackwell card and host RAM budget. State context, slots, expected prompt length,
draft width and any additional placement users will need. For each plausible format estimate the following.

1. Sum file bytes by section. Separately sum runtime allocations after conversions, replication and alignment.
2. Subtract fixed weights, state, peak simultaneous workspace, reserve and mapping costs from each card.
   Divide remaining room by resident expert size for uniform experts. For mixed layouts count actual
   layer allocations. Check host RAM for unplaced weights, pinned copies and file cache pressure.
3. Evaluate one short prompt, the intended context and the worst concurrent allocation.
   Include verification, vision and prompt loans when live. Identify where a growing cache evicts experts.
4. Estimate active bytes from routed hits and misses, alongside dense reads and cache traffic.
   An expert's share of storage does not predict its share of lookups.

Record predicted bottlenecks and how to falsify each prediction. If the model fits only with disk spill,
change the proposed placement or describe that limitation before making a speed claim. Carry the budget
into [execution](execution.md) and the arithmetic assumptions into [precision](precision.md).
