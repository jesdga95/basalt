# Qwen4-MoE

Qwen4-MoE is Hugging Face transformers' `qwen4_moe`: the Qwen4-Exp architecture (Gated DeltaNet and QSA layers, hyper-connections,
per-layer n-gram embeddings, routed experts and a shared one) with the QSA indexer on and widths of its own. It is the
architecture [Flash-Next](qwen38-flash-next.md) runs, so a Qwen4-MoE pack is a `qwen4exp` pack and builds with
`-DBASALT_MODELS=qwen4exp`. The released checkpoint, Qwen4-35B-A3B, has its own [page](qwen4-35b-a3b.md) with its
quality and speed; the other widths below were checked against transformers on small randomly initialized models.

## Pack

```sh
python3 tools/convert/convert.py --checkpoint QWEN4_MOE_DIR --out MODEL.basalt [--name NAME] [--workers N] [--force]
```

The checkpoint is a safetensors release under transformers' tensor names: NVFP4 (per-expert matrices), BF16 (per-expert matrices,
or transformers' fused `gate_up_proj` and `down_proj`) or E4M3 with 128 x 128 block scales (`weight_scale_inv`); BF16 and FP8 experts
are quantized to NVFP4 by the converter with Model Optimizer's rule, dense tensors to Q6_K or Q8_0. The n-gram table may be NVFP4, FP8,
BF16 or F32, sharded or one tensor. A checkpoint with `model.visual.*` gets the vision sections (the Qwen3-VL tower as a
`qwen3vl_merger` projector, which needs its `preprocessor_config.json`; `--no-vision` leaves them out), and one with `mtp.*` tensors
gets the drafter's (dense tensors by name, Q2_0 expert blobs at the model's widths). The metadata carries the config's widths, the
top-k, the router's normalization, the GDN output gate activation and the rope layout. A config with no per-layer embeddings (`ple_layer_ids` empty, the transformers default) converts
to a pack without the n-gram table; a config with several PLE layers gets one table per layer (`per_layer_token_embd.weight`,
`per_layer_token_embd.1.weight`, ...), with the hash constants of the k-th table under `qwen4exp.ple.<k>.`. The engine feeds one PLE layer, the
second, with rows a sixteenth of the hidden size, and refuses any other.

The converter also reads transformers' dense `qwen4` (the same layers with a gated MLP, no experts and no PLE), and a dense GGUF
from llama.cpp's converter, into a `qwen4exp` pack: `ffn_gate`, `ffn_up` and `ffn_down` in each layer, `qwen4exp.feed_forward_length`,
with no `expert_count` and no experts section. The engine then builds no expert cache, RAM copy, pool or peers, and every path (verify
windows, prompt path, single token) runs the gated MLP in place of the router and the experts; a dense model runs on one GPU. Packs from
llama.cpp's Qwen4 GGUFs convert too: its merged `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject` weights are split back.

A draft vocabulary is optional: `--draft-vocab FILE` (int32 token ids in rising order) with `--checkpoint` writes `mtp/draft_vocab`,
and the drafter's head then scores those rows of the main head and 512 rows for tokens of the context, in place of the whole
vocabulary. A pack that exists takes one without a rebuild, and `--roll-back` takes it out:

```sh
python3 tools/convert/convert.py --draft-vocab FILE --into MODEL.basalt --undo-dir DIR
```

The draft head reads a Q8_0 head of width 2560 (bit planes) or 2048 (plain rows). The output is the same with or without it; only the
drafts differ.

## What the engine takes

One binary runs every built shape. The widths that make a shape (hidden size, attention heads, GDN value heads, indexer head width,
expert width, hyper-connection rank) must be one row of the table below together; the load picks the shape from the pack's metadata
and refuses any other, naming the built ones. The kernels that hold those widths as compile-time constants are built once per shape and called through
the active one, so Flash-Next runs the code it always ran. The layer count, the expert count and the indexer's budget come from the
pack, as do the top-k (1 to 10) and the hash constants of the n-gram embedding.

| | Flash-Next | Qwen4-MoE (transformers defaults) | [Qwen4-35B-A3B](qwen4-35b-a3b.md) |
| --- | --- | --- | --- |
| Width, heads | 2560, 24 | 2048, 16 | 2048, 16 |
| GDN value heads | 48 | 32 | 32 |
| Indexer head width | 128 | 256 | 128 |
| Expert width | 640 | 512 | 512 |
| Hyper-connection rank | 320 | 320 | 256 |
| Experts, top-k | 512, 10 | from the pack | 256, 8 (from the pack) |
| GDN output gate | sigmoid | `output_gate_type`, else `hidden_act` (silu) | sigmoid; read from the pack |
| Router top-k normalization | yes | `norm_topk_prob` | yes; read from the pack |
| PLE | the second layer, 160-wide rows | none by default; 128-wide rows on the second layer | the second layer, 128-wide rows |

The Qwen4-35B-A3B row is the released checkpoint's config; its indexer kernels are Flash-Next's 128-wide ones and its attention
kernels Qwen4-MoE's 16-head ones. The routers have warp kernels for 512 or 256 experts and 10 or 8 picks, a generic kernel for any other.
The 2048-wide shapes read their hyper-connections with the `hc8` kernels (int8 copies, two launches a read); the fused read, the mid
chain and the other Flash-Next-only fast paths stay off for them. The drafter runs at their widths (its fused read stays Flash-Next's).

## Parity

Parity is measured with the [quality suite](../precision/quality-suite.md): a reference file of top-K log-probabilities from
transformers over random token streams, scored with `basalt-bench --quality`. The reference model is built from the pack's own
dequantized weights, so what is left is the engine's arithmetic. The tiny models have a few layers and experts, at each shape's widths.
