# Qwen4-MoE

Qwen4-MoE is Hugging Face transformers' `qwen4_moe`: the Qwen4-Exp architecture (Gated DeltaNet and QSA layers, hyper-connections,
per-layer n-gram embeddings, routed experts and a shared one) with the QSA indexer on and widths of its own. It is the
architecture [Flash-Next](qwen38-flash-next.md) runs, so a Qwen4-MoE pack is a `qwen4exp` pack and builds with
`-DBASALT_MODELS=qwen4exp`. **It is not validated on real weights**: no official checkpoint is published, and everything
below was checked against transformers on small randomly initialized models.

## Pack

```sh
python3 tools/convert/convert.py --checkpoint QWEN4_MOE_DIR --out MODEL.basalt [--name NAME] [--workers N] [--force]
```

The checkpoint is the NVFP4 safetensors layout the Flash-Next converter reads, under transformers' tensor names (per-expert NVFP4
matrices, BF16 dense tensors, the n-gram table as NVFP4, FP8, BF16 or F32 shards). The pack has no drafter and no vision sections,
and its metadata carries the config's widths, the router's top-k normalization, the GDN output gate activation and the rope layout.
A BF16 release (per-expert matrices, or transformers' fused `gate_up_proj` and `down_proj`) has its experts quantized to NVFP4 by the
converter, with Model Optimizer's rule. A config with no per-layer embeddings (`ple_layer_ids` empty, the transformers default) converts
to a pack without the n-gram table; a config with several PLE layers gets one table per layer (`per_layer_token_embd.weight`,
`per_layer_token_embd.1.weight`, ...), with the hash constants of the k-th table under `qwen4exp.ple.<k>.`. The engine feeds one PLE layer
and refuses a pack with more.

The converter also reads transformers' dense `qwen4` (the same layers with a gated MLP, no experts and no PLE), and a dense GGUF
from llama.cpp's converter, into a `qwen4exp` pack: `ffn_gate`, `ffn_up` and `ffn_down` in each layer, `qwen4exp.feed_forward_length`,
with no `expert_count` and no experts section. The engine then builds no expert cache, RAM copy, pool or peers, and every path (verify
windows, prompt path, single token) runs the gated MLP in place of the router and the experts; a dense model runs on one GPU. Packs from
llama.cpp's Qwen4 GGUFs convert too: its merged `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject` weights are split back.

## What the engine takes

One binary runs both shapes. The widths that make a shape (hidden size, attention heads, GDN value heads, indexer head width, expert
width) must be Flash-Next's or Qwen4-MoE's together, as the table below; the load picks the shape from the pack's metadata and refuses
any other with both named. The kernels that hold those widths as compile-time constants are built once per shape and called through
the active one, so Flash-Next runs the code it always ran. The layer count, the expert count and the indexer's budget come from the
pack, as do the hash constants of the n-gram embedding.

| | Flash-Next | Qwen4-MoE (transformers defaults) |
| --- | --- | --- |
| Width, heads | 2560, 24 | 2048, 16 |
| GDN value heads | 48 | 32 |
| Indexer head width | 128 | 256 |
| Expert width | 640 | 512 |
| GDN output gate | sigmoid | `output_gate_type`, else `hidden_act` (silu); both are read from the pack |
| Router top-k normalization | yes | `norm_topk_prob`; read from the pack |
| PLE | one layer, the second, 160-wide rows | none by default; a pack with PLE at these widths is refused |

The Qwen4-MoE shape runs on the generic window path: the fused hyper-connection read, the mid chain and the other Flash-Next-only fast
paths stay off for it, and the CPU expert tier and the drafter are not built for it.

## Parity

Parity is measured with the [quality suite](../precision/quality-suite.md): a reference file of top-K log-probabilities from
transformers over random token streams, scored with `basalt-bench --quality`. The reference model is built from the pack's own
dequantized weights, so what is left is the engine's arithmetic. The tiny models have a few layers and experts, at Flash-Next's widths and at Qwen4-MoE's.
