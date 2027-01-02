# Mistral 5 Nano pack

The pack (`Mistral-5-Nano-Preview-MXFP4.basalt`) is built from Mistral's consolidated release alone
([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`, Mistral 5 Ecosystem Open-Weight License): `consolidated-*.safetensors`,
`params.json` and `tekken.json`. The MTP drafter's block is in the release. [checkpoint_mistral5.py](../../tools/convert/checkpoint_mistral5.py)
is what `convert.py --checkpoint` runs on a directory that holds `params.json` and `tekken.json`; `--head` does not apply,
and `--drafter` only with `--into` ([DFlash 2 drafter](#dflash-2-drafter)).

The built pack is on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

To convert it yourself:

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --local-dir Mistral-5-Nano-Preview
python3 tools/convert/convert.py --checkpoint Mistral-5-Nano-Preview \
  --out Mistral-5-Nano-Preview-MXFP4.basalt --workers 16
```

`--no-vision` leaves the image encoder out; `--name` sets the name the API reports. The conversion reads the release once,
holds no tensor whole, and takes a few minutes on a machine with enough cores and a fast disk.

## What the file holds

The model has 72 blocks (32 DeltaProduct mixers, 8 sparse attention, 28 MoE and 4 dense MLP) and the MTP block.

| Part | Format |
| --- | --- |
| Routed experts of the 28 MoE layers and the MTP block (512 a layer, top 10, hidden 3,072, expert width 4,096, latent 768) | MXFP4, the release's bits, packed unchanged |
| Sparse attention projections, indexer queries | MXFP8 under the release's own block-32 scales |
| Shared experts, dense MLPs, MTP input projection | MXFP8 under the release's own block-32 scales |
| DeltaProduct mixer projections | MXFP8, the smallest power-of-two scale per 32 values |
| Output head | MXFP8, the smallest power-of-two scale per 32 values (the drafter screens with a 2-bit copy of its rows made at load; the main model verifies, in one-request windows through a 2-bit copy of the whole head where the card has room) |
| Token embedding, routers, latent projections, decay and beta projections, indexer keys and head weights | BF16, as stored |
| Norms, short convolutions, decay terms, residual streams' read, write and retain logits, router biases | F32 |
| Vision tower, merger and adapter | BF16, as stored |

## Sections

- `experts`, `experts.layout`: the routed experts of the 28 MoE layers and of the MTP block (last), 512 to a layer, one MXFP4
  (ggml type 39, 17 bytes per 32 values) blob per expert in `[up | down]` order (there is no gate matrix), packed bit for bit
  from the release's E2M1 nibbles and UE8M0 block scales. `experts.layout` has one `layer gu_type d_type offset blob_bytes`
  line per layer after a header line.
- `gguf`: every other tensor under Basalt's `mistral5` names, each in one form (`meta.tensors` gives type, shape, size and how
  it was made):
  - MXFP8 (type 46, four UE8M0 scales then 128 E4M3 codes per 128 values), rounded once from BF16: under the release's
    own block-32 scales for the sparse attention's projections, the indexer's queries, the shared experts, the dense MLPs and
    the MTP input projection (`mxfp8_release`); under the smallest power-of-two scale per 32 values that brings the largest
    magnitude within 448 for the DeltaProduct projections and the output head (`mxfp8_own`).
  - BF16 as stored: the token embedding, the routers, the latent projections, the decay and beta projections, the indexer's
    keys and head weights, and the vision tower, merger and adapter.
  - F32: norms, the short convolutions, decay terms, the residual streams' read, write and retain logits, router biases.
- `tokenizer/*`: the vocabulary, merges, token types and a tokenizer file, from `tekken.json` (the byte-level ranks as
  merges; the 1,000 control tokens first).
- `meta`: the model's settings from `params.json` (`gguf_kv`), the tensor table, the sources (file names, sizes and a
  fingerprint of each shard), the hashes of `params.json` and `tekken.json`, and the license.
- `dflash2`, only in a pack a [DFlash 2 drafter](#dflash-2-drafter) was added to: the drafter's tensors, each at a
  256-byte boundary, with their table and the drafter's settings in `meta.dflash2`.

There is no `vision/mmproj` section: the image encoder's tensors (`v.*`) are in `gguf`, and the engine stages them from there.
How each tensor rounds and what it costs in quality: [precision](../precision/mistral5.md).

## DFlash 2 drafter

A DFlash 2 block drafter for the model
([tlwu/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2), 1.04 GiB of BF16, under
the model's license) joins a pack that exists as its `dflash2` section, 0.51 GiB:

```sh
hf download tlwu/NemoChonk-Nano-95B-A7B-DFlash2 --local-dir Mistral-5-Nano-DFlash2
python3 tools/convert/convert.py --drafter Mistral-5-Nano-DFlash2 \
  --into Mistral-5-Nano-Preview-MXFP4.basalt --undo-dir UNDO
```

The section and a new `meta` go past the file's end and the header is replaced in one write: no other section moves or
changes. `UNDO` (a new directory) keeps the old header and meta, and
`convert.py --roll-back --into Mistral-5-Nano-Preview-MXFP4.basalt --undo-dir UNDO` puts the file back bit for bit.
`--verify` reads a pack as converted, so it goes before the drafter or after `--roll-back`.
A drafting start refuses a `dflash2` record the engine does not run, with no fall back to the MTP block: `--spec 1` starts
without a drafter, and `--roll-back` takes the section out.

- **Tensors:** the 81 of the drafter's file. The fc, the five layers' attention projections (q, k, v, o) and MLP projections
  (gate, up, down) are NVFP4_PLANES, rounded once from BF16, the matrix's FP32 scale in its record. The norms, the
  convolutions' kernels and kernel projections and the candidate selector (its projection and two codebooks) are BF16 as
  stored. The drafter only shapes drafts, so its rounding changes speed, never output.
- **`meta.dflash2`:** each tensor's type, shape, offset from the start of the section and bytes, and the settings: a block
  of 16 rows, mask token 999, five layers of 16 heads over 2 key and value heads of 128, a sliding window of 2,048, causal
  inside the block, two-tap convolutions in groups of 16, a selector of rank 256 over 32 candidates.
- **`target_layers`** (5, 21, 39, 57, 72) are readouts, the drafter's `tap_mode`: for a sublayer, the normed input its mixer
  reads; for the number of sublayers (72), the final readout the head reads. The converter refuses a drafter of another
  tap mode, and a target that is neither a mixer (`M` or `*` in `mistral5.layer_pattern`) nor the final readout.

## Verify

```sh
python3 tools/convert/convert.py --verify Mistral-5-Nano-Preview-MXFP4.basalt --checkpoint Mistral-5-Nano-Preview --workers 16
```

reads the pack back against the release it was built from and writes nothing: every section's SHA-256, the sources and the
two JSON files against `meta`, the tensor table against the converter's plan of the release, every expert and every tensor
repeated from the release (the roundings are deterministic) and compared byte for byte, the experts layout, and the
tokenizer sections. It exits 0 when everything agrees. `tools/convert/test_checkpoint_mistral5.py` converts and verifies a
small synthetic release and shows that a flipped byte in any section kind is refused.
