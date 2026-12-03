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
A BF16 release needs its experts quantized to NVFP4 first; the converter does not do that.

## What the engine takes

The layer count, the expert count and the indexer's budget come from the pack. Every other width is a kernel contract: a pack whose
metadata names another one is refused at the start, with the key and the width the kernels are built for. The hash constants of the
n-gram embedding come from the pack's metadata.

Known differences from Flash-Next that the engine does not take yet:

| | Flash-Next | Qwen4-MoE (transformers defaults) |
| --- | --- | --- |
| Width, heads | 2560, 24 | 2048, 16 |
| GDN value heads | 48 | 32 |
| Indexer head width | 128 | 256 |
| Expert width | 640 | 512 |
| GDN output gate | sigmoid | `output_gate_type`, else `hidden_act` (silu) |
| Router top-k normalization | yes | `norm_topk_prob` |
| PLE layers | one, the second layer | `ple_layer_ids`, any linear-attention layers |
| PLE row width | 160 | `ple_embed_dim` over the n-gram heads |

## Parity

Parity is measured with the [quality suite](../precision/quality-suite.md): a reference file of top-K log-probabilities from
transformers over random token streams, scored with `basalt-bench --quality`. The reference model is built from the pack's own
dequantized weights, so what is left is the engine's arithmetic. The tiny models have Flash-Next's widths, a few layers and
experts, and the sigmoid GDN gate.
