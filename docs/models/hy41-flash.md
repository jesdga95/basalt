# Hy4.1-flash

Tencent's Hy4.1-flash (`tencent/Hy4.1-flash`) runs on the `hy4flash` architecture. Its architecture, memory, cards, slots
and tools work as on [Hy4-flash](hy4-flash.md). This page covers what differs: the pack, the DFly2.1 drafter and the thinking levels.

- [Precision](../precision/hy41-flash.md): quality against BF16, KV cache formats and long-context checks.
- [Speed](#speed): decode and prompt read on one and two cards.

## Choosing a pack

Experts that do not fit in GPU memory run from system RAM, which is slower. If NVFP4 fits on your card, it avoids that. If experts
run from RAM with either pack, the standard one keeps more quality.

| Your machine | Pack | Conversion option / source | Loaded weights | Top-1 against BF16 |
| --- | --- | --- | ---: | ---: |
| One 96 GB card (more context headroom) or 96–128 GB RAM + smaller cards | [STQ-Trellis 4.000 bpw](#community-stq-packs) | [Hugging Face](https://huggingface.co/florian862-art/Hy4.1-flash-STQ-Basalt) | about 78.2 GiB | 87.36% |
| One 96 GB card (more context headroom) or 96 GB RAM + smaller cards | [STQ-Trellis 3.500 bpw](#community-stq-packs) | [Hugging Face](https://huggingface.co/florian862-art/Hy4.1-flash-STQ-Basalt) | about 69.5 GiB | 86.32% |
| One 96 GB card (maximum context headroom) or 64–96 GB RAM + smaller cards | [STQ-Trellis 3.000 bpw](#community-stq-packs) | [Hugging Face](https://huggingface.co/florian862-art/Hy4.1-flash-STQ-Basalt) | about 60.9 GiB | 83.79% |
| One 96 GB card | NVFP4 | `--nvfp4` | about 85.4 GiB | 85.97% |
| Smaller cards with the experts mostly in RAM | Q6_K and Q5_K (standard) | none | 110.3 GiB | 89.32% |

The standard pack does not fit a 96 GB card, so part of its experts would run from RAM there. With NVFP4, an RTX PRO 6000
[held every expert](https://github.com/jesdga95/basalt/pull/4492#issuecomment-8042188543) at an 8K context, using a pack of a
modified Hy4.1-flash. Longer contexts take GPU memory from the experts. The community STQ-Trellis packs leave additional VRAM
headroom on 96 GB cards (and keep active RAM + VRAM lower on smaller-GPU hosts) while scoring higher top-1 agreement than NVFP4
in [the WikiText-2 check](../precision/hy41-flash.md#stq-trellis-pair1-v8-packs). NVFP4 is also a faster choice than Q6_K/Q5_K on smaller cards, at
[lower agreement with BF16](../precision/hy41-flash.md#against-the-bf16-reference). The NVFP4 size is its measured 86.4 GiB less
what the [smaller drafter](#drafting) saves. Decoding speed at long context has not been measured for either pack.

The NVFP4 pack is on [Hugging Face](https://huggingface.co/jesdga/Hy4.1-flash-Basalt). The standard pack is built [from BF16](#convert-from-bf16).

```sh
hf download jesdga/Hy4.1-flash-Basalt Hy4.1-flash-NVFP4.basalt --local-dir models
```

### Quantized GGUF inputs

The converter preserves quantized GGUF tensor bytes and their individual codecs. A target-only GGUF does not need a
next-n block. Engram rows support E4M3, Q5_0 and Q8_0, with packed byte strides independent of the row's value width.
Embedding rows use the shared CPU decoder. The output head accepts BF16 (quantized to Q8_0 at load) or stored Q8_0.

Routed gate and up may differ when the grouped kernels and CPU dot products support both codecs; the prompt path must
also have MMQ tiles for the geometry. Separate mixed gate/up projections support IQ2_XXS, IQ2_S, IQ3_S, IQ4_XS, Q5_K and
Q6_K. Unsupported formats and blob layouts are refused during model admission. Native experts within one layer must
share its gate/up/down formats and blob size; per-expert native codec variation is not supported.

Mixed gate/up layers do not use prompt CPU sharing or the prompt zero-copy optimization. Peer MMQ sharing is refused
before loading such a model; use one GPU or layer split. Existing uniform-format and E4M3/Q8_0 fast paths remain in use.
Q5_1 and Q6_K absorbed-attention heads use a shared batched decode product: one strided Q8_1
quantization and one per-head product launch for the window, rather than two launches per token and head.
The activation quantizer, codec dot products and reductions are unchanged, including padded token/head strides.
The Q8_0 path and large-prefill MMQ path are unchanged. Other admitted codecs retain their native per-head products.

Synthetic codec parity does not establish end-to-end quality for an arbitrary quantized checkpoint. MMQ and decode
use different activation/scale precision: the mixed-format tests check MMQ against its quantized operands, including
Q5_K tile scales/minima rounded to FP16; they do not assume bitwise prefill/decode equivalence.

### Community STQ packs

STQ-Trellis (`PAIR1`, `experts.layout` v8) packs quantize each of the 41 × 512 routed experts individually —
Hessian-calibrated trellis coding over Hadamard-rotated tiles — directly from
[Tencent's BF16 checkpoint](https://huggingface.co/tencent/Hy4.1-flash/tree/e08355106a4203e212bc512c809912a28d2509ff).
The dense trunk (Q8_0 / BF16), the E4M3 Engram table (`59.01 GiB`, kept in the file and read by row by default via
`--ple-io direct`), the SigLIP2 vision tower and the DFly2.1 drafter stay as published. Published on
[Hugging Face](https://huggingface.co/florian862-art/Hy4.1-flash-STQ-Basalt)
([precision](../precision/hy41-flash.md#stq-trellis-pair1-v8-packs)):

| Pack | Routed experts avg bpw | Routed experts | Disk | Loaded (`--ple-io direct`) | System RAM |
| --- | ---: | ---: | ---: | ---: | --- |
| `Hy4.1-Flash-STQ-4.000bpw-exp.basalt` | 4.000 | 69.55 GiB | 139.57 GiB | ~78.2 GiB (`137.2 GiB` with `--ple-io ram`) | 96 to 128 GB (or 1× 96 GB VRAM) |
| `Hy4.1-Flash-STQ-3.500bpw-exp.basalt` | 3.500 | 60.90 GiB | 130.92 GiB | ~69.5 GiB (`128.5 GiB` with `--ple-io ram`) | 96 GB (or 1× 96 GB VRAM) |
| `Hy4.1-Flash-STQ-3.000bpw-exp.basalt` | 3.000 | 52.25 GiB | 122.27 GiB | ~60.9 GiB (`119.9 GiB` with `--ple-io ram`) | 64 to 96 GB (or 1× 96 GB VRAM) |

SHA-256 checksums:
- `Hy4.1-Flash-STQ-4.000bpw-exp.basalt`: `fc8a68baeb5908e95226367b7f31e92d17c5c2efb420d5bcde4eefb9ac0f8178`
- `Hy4.1-Flash-STQ-3.500bpw-exp.basalt`: `e493fa3a3b9baebdf66f2e29f95cc6f5595b778b48ee90e6e1f8969e5b7b73f1`
- `Hy4.1-Flash-STQ-3.000bpw-exp.basalt`: `3b4586ab65f61f8952434ae34e5720f5a1eae97e5207e3a3f81298081285bf10`

```sh
hf download florian862-art/Hy4.1-flash-STQ-Basalt \
    Hy4.1-Flash-STQ-4.000bpw-exp.basalt Hy4.1-Flash-STQ-4.000bpw-exp.basalt.sha256 --local-dir models
(cd models && sha256sum -c Hy4.1-Flash-STQ-4.000bpw-exp.basalt.sha256)
```

Runs on one GPU, two GPUs in `split` mode, or multi-GPU `peer` mode — on `peer`, compact per-expert slots hold each
expert at its own size, and prompt chunks of 64 rows or more run through `StqPeerPrefill` beside the main card:

```sh
bin/basalt serve models/Hy4.1-Flash-STQ-4.000bpw-exp.basalt
bin/basalt serve models/Hy4.1-Flash-STQ-4.000bpw-exp.basalt --gpu 0,1 --gpu-mode split
bin/basalt serve models/Hy4.1-Flash-STQ-4.000bpw-exp.basalt --gpu 0,1 --gpu-mode peer
```

## Convert from BF16

**The default keeps routed experts at Q6_K in layers 17–33 and stores the other 24 expert layers as Q5_K.** On an RTX 5090
with an 8 GB RTX 5060 Ti it decoded about 13 to 17% faster than all Q6_K. The two ran in
different sessions, and one pack's speed moved by up to 15% within the later one. Top-1 agreement stayed
[within noise](../precision/hy41-flash.md#against-the-bf16-reference), with slightly higher KLD. Dense projections stay Q8_0,
Engram tables use E4M3 and the DFly2.1 drafter stays BF16 in the file. The engine rounds it to
[Q4_0 and Q8_0 as it loads](#drafting), so it needs no conversion option. The standard pack takes about 172.8 GiB
on disk and loads 110.3 GiB of weights. It loaded 111.3 GiB, with a BF16 drafter, in the [WikiText-2 comparison](../precision/hy41-flash.md#against-the-bf16-reference).
Allow additional room for the context and working buffers. The KV cache defaults to FP16.
For a smaller sparse cache, experimental `--kv int8` kept 88.79% top-1 agreement on the short WikiText-2 check.
`--kv fp8` and `--kv nvfp4` save more memory with [larger losses in agreement](../precision/hy41-flash.md#cache-precision).
Image preprocessing and the encoder run, but the projector output has not been compared with BF16.

From the Basalt checkout, set `LLAMA` to a llama.cpp checkout with Hy4.1 support (tested with
`3a4d30417`). Install the Python dependencies for both converters. Start with
[Tencent's BF16 tensors](https://huggingface.co/tencent/Hy4.1-flash/tree/e08355106a4203e212bc512c809912a28d2509ff).
The full BF16 GGUF takes another 409 GiB. Skip the download or GGUF export if you have those inputs.

```sh
HF="$PWD/Hy4.1-flash"
hf download tencent/Hy4.1-flash --revision e08355106a4203e212bc512c809912a28d2509ff --local-dir "$HF"
python3 "$LLAMA/convert_hf_to_gguf.py" "$HF" --outtype bf16 --outfile Hy4.1-flash-BF16.gguf
python3 "$LLAMA/convert_hf_to_gguf.py" "$HF" --outtype bf16 --mmproj --outfile mmproj-Hy4.1-flash.gguf
python3 tools/convert/convert.py --gguf Hy4.1-flash-BF16.gguf --hf-dir "$HF" \
    --mmproj mmproj-Hy4.1-flash.gguf --dfly "$HF/model-00132-of-00132.safetensors" \
    --workers 16 --out Hy4.1-flash-Q6_K-Q5_K.basalt
python3 tools/convert/convert.py --verify Hy4.1-flash-Q6_K-Q5_K.basalt --gguf Hy4.1-flash-BF16.gguf \
    --hf-dir "$HF" --workers 16
```

The converter recognizes a `Hy4.1-flash` prefix in the BF16 GGUF name or filename. For generic filenames
pass `--name "Hy4.1-flash Q6_K-Q5_K"`. Omit `--dfly` for a target-only pack. For text only, skip the projector
export and replace `--mmproj mmproj-Hy4.1-flash.gguf` with `--no-vision`. For the [NVFP4 pack](#choosing-a-pack),
add `--nvfp4` and change both output and verification filenames. The separate `--dense-q6k` option
changes dense projections on the NVFP4 path. For all Q6_K, add `--experts-q5k none`.
`--experts-q5k LAYERS` names other Q5_K layers (`1-41` for all). Change the output filename with either. Rebuild from BF16 to change expert precision.

## Attaching DFly2.1 to an existing INT4 pack

For a target-only Hy4.1 INT4 pack whose config describes a separate FP8 drafter head, use the BF16
checkpoint's shared-head drafter instead. Set `HF` to the BF16 checkpoint directory. This changes the
pack in place, so use a working copy. Keep the undo directory for rollback.

```sh
python3 tools/convert/convert.py --into Hy4.1-INT4-copy.basalt --undo-dir undo-dfly21 \
  --dfly "$HF/model-00132-of-00132.safetensors" --hf-dir "$HF"
```

The converter compares the target and donor drafter settings, allowing the head and its provenance
to differ. It preserves the original target config. The standalone FP8 drafter head remains unsupported.

If the engine reports a missing correction projection, check that the engine and converter both support
DFly2.1. The `dfly2` record in the pack's `meta` section should have `logit_correction_rank` 128 and
`vocab_size` 120832. If either is missing, rebuild from a target-only copy with the matching BF16 shard
and config. Keep the `logit_correction.*` names. DFly2's `hidden_correction.*` uses different shapes,
and DFly2.1 still needs the fusion and confidence tensors.

## Smaller intermediate GGUF

To save intermediate disk space during either conversion, the BF16 GGUF can omit **all** routed expert
matrices, the Engram table or both. Keep the routers and shared experts. Pass the original BF16 checkpoint as `--hf-dir` for both
conversion and `--verify`. Basalt reads each expert's gate and up halves from the fused `gate_up_proj` and
the matching `down_proj` from the checkpoint, then applies the same rounding as for a complete GGUF.
The source files must come from the same checkpoint revision. A partially populated expert set fails conversion.

For the pinned Hy4.1 checkpoint, the 82 routed expert tensors each occupy their own shard. To prepare a smaller
GGUF, create a separate directory with links to the tokenizer, configuration files and all shards except those
holding `model.layers.*.mlp.experts.*` or `model.dfly_layers.*`. Give that directory a copy of the safetensors
index listing only the linked shards. Keep the original checkpoint intact. Run llama.cpp's
`convert_hf_to_gguf.py` on the separate directory with `--outtype bf16 --no-ple`. This leaves the Engram
metadata in the GGUF. Basalt reads the four BF16 tables from the original checkpoint in layer order.

## Building the BF16 reference

For a [WikiText KLD reference](../precision/quality.md), use the **full** GGUF from the first example.
The smaller GGUF above needs Basalt's checkpoint reader and cannot run by itself in llama.cpp. With
llama.cpp `3a4d30417`, check the dry run for 1,380 tensors (about 438.8 GB), including 41 sets of
gate, up and down expert weights and the combined Engram table. Use a separate output from Hy4-flash.
Keep automatic BOS insertion off so each chunk uses the same first token that Basalt reads from the base.

```sh
llama-perplexity -m Hy4.1-flash-BF16.gguf -f wikitext-2-raw/wiki.test.raw --no-escape \
    --kl-divergence-base hy41flash-bf16-base.kld -c 512 -b 2048 -ub 2048 --chunks 100 \
    --override-kv tokenizer.ggml.add_bos_token=bool:false --cpu-moe -ot per_layer_token_embd=CPU \
    --load-mode mmap --no-repack
```

## Drafting

Hy4.1-flash uses DFly2.1. It drafts up to seven tokens starting at the anchor, with an eight-token verification
window. With `--suffix-draft 0`, the default window is still eight rows for DFly2.1 and six for DFly2.
Use `--spec 6` to cap DFly2.1 at five drafts plus the anchor.

The draft policy estimates the cost of a verification window from the fraction of routed
experts outside GPU memory. It counts expert slots across both cards in peer or split mode
and excludes the dense layer. This gives wider windows a higher starting cost when experts
spill to RAM. Measured window times refine the estimate unless `--reproducible` is set.

Three gates mix the same projection into the first three rows. At each step a rank-128 correction,
scaled for that slot, changes the vocabulary scores before greedy selection. Confidence uses both the hidden
row and the scaled correction. Once the first slot passes the confidence check, DFly2.1 scores the full
vocabulary for all requested rows together. It applies corrections in order because each one uses the
previous token. A later early stop skips the remaining corrections. The shared target head stays Q8_0.

As with DFly2, the attention's gate and output and the MLP matrices are rounded to Q4_0 on load and the other projections
to Q8_0. The KV expansion stays BF16. The drafter then takes 0.56 GiB of GPU memory instead of 1.59 GiB in BF16, which
made decoding about 7% faster with no measurable loss in acceptance.
The target checks every draft, so the drafter's rounding affects speed only. Packs converted earlier need no rebuild.

## Speed

`basalt-bench -t conv,struct,prose --seed 1` with FP16 KV, DFly2.1 on and `--suffix-draft 0`, on an RTX 5090 alone or with an
RTX 5060 Ti at 180 W as `--gpu-mode peer`. Tokens/s; a range is the lowest and highest of two runs:

| Pack | Cards | Conversation | Structured | Prose | Prompt read, 16K |
| --- | --- | ---: | ---: | ---: | ---: |
| Q6_K and Q5_K (standard) | RTX 5090 + RTX 5060 Ti 8 GB | 60.8 | 96.7 | 67.5 | not measured |
| NVFP4 | RTX 5090 | 51 to 58 | 95 | 62 to 64 | 3,679 |
| NVFP4 | RTX 5090 + RTX 5060 Ti 16 GB | 87 to 89 | 169 | 87 to 88 | 3,903 |

The standard row is the mean of four runs with the RTX 5090 at 475 W. The NVFP4 rows come from another machine, with the
RTX 5090 at 400 W and 121 GiB of RAM, on engine `c7d05afe2`, so the packs do not compare exactly. Every expert was in RAM or on a card
in the NVFP4 runs. At 120K, NVFP4 read 4,691 tokens/s on one card and 4,199 with the peer.

## Chat

The released Hy4.1 template supports `high` (the default) and `none`. `low`, `medium`, `xhigh`
and `max` render as `high`. Read the supported tiers from `/v1/models` when switching between
Hy4 releases. The original Hy4-flash template also supports `max`.
