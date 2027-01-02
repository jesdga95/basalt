# `.basalt` file format changelog

The version is the `u32` after the magic in the file's header. The engine reads versions 2 and 3; the
[model file](model-file.md) page describes the current one.

## Version 3

The current version, written for every pack, in one file or in parts. Its sections are version 2's.

- **Parts:** a pack may come in files `NAME-01.basalt`, `NAME-02.basalt`, ...; the header's reserved bytes hold the file's
  part number, the number of later parts and the pack id, a section entry names the part that holds it, and part 1's index
  lists the later parts' sizes. Zero in those fields is a one-file pack. Version 2 packs are always one file; parts under
  version 2 are refused. An engine that reads version 2 only refuses any version 3 pack as a newer format. See
  [packs in parts](model-file.md#packs-in-parts).

## Version 2

Still read (a pack of one file). The engine refuses version 1 files and names
[tools/migrations/basalt_v1_to_v2.py](../tools/migrations/README.md), which writes a version 2 file from a version 1 file without a
download or any re-quantizing.

- **Contains:** `meta`, `tokenizer/*`, `dense`, `dense.index`, `experts`, `experts.layout`, `gguf`, `mtp/*`, `hc8`,
  `dspark/gguf`, `vision/*`.
- **Added `hc8`, now required:** the int8 copies of the hyper-connection matrices the decode reads, so a
  start reads them as they are and skips reading and quantizing the BF16 matrices.
- **Removed `profile`:** the expert profile decides which experts start in VRAM. It is placement policy that improves
  independently of the weights, so it moved to the engine (`data/profiles`), where a better profile needs no new file.
- **`experts.layout` v7, no version change:** a layer whose gate and up rows differ in type (Unsloth's UD-IQ1_S: IQ2_S gate
  and IQ2_XXS up on one layer) gives the up type as a sixth column under an `# experts v7` header. The converter writes v7
  only for such a model; every other pack keeps v5 (GGUF) or v6 (NVFP4). An engine from before v7 refuses a v7 pack and asks
  for an update.
- **EXL3 expert types, no version change:** `experts.layout` v5 types `160 + 2K`
  (K = 1 to 8, 1.5, 2.5, 3.5; [model file](model-file/qwen38-flash-next.md#flash-next-exl3-pack)). An engine from before them
  refuses such a pack as an expert format it has no kernels for.
- **`experts.layout` v8 and STQ PAIR1 expert types (`192..212`, `213..216` and `217..227`), no version change:** `# experts v8` stores
  per-expert `(gu_type, d_type, offset, blob_bytes)` records so mixed-rate packs pack each expert tightly in the file
  and RAM tier without padding to the widest expert. STQ PAIR1 trellis experts use W16 type ids `192..212`
  (`192 + (n - 24) / 2` for even `n` in `24..64`, 16-bit codeword window, `1.50` to `4.00` bpw in `0.125`-bpw steps)
  and appended sub-24 W16 type ids `213..216` (`213 + (n - 16) / 2` for even `n` in `16..22`, `1.00` to `1.375` bpw,
  reusing the `n=24/26` codebook row while leaving `192..212` unchanged), plus W18 type ids `217..227`
  (`217 + (n - 44) / 2` for even `n` in `44..64`, 18-bit codeword window), over the same Hadamard-128 rotated
  16 x 16 tile layout as EXL3, with a LUT-free bit-arithmetic codebook (`tools/convert/stq_pack.py`). A pack may use
  either window or mix both per expert (`meta.stq.window` `16`, `18` or `16+18`). An engine from before v8 / PAIR1,
  before the sub-24 types (`213..216`) or before the W18 types (`217..227`) refuses such a pack.
- **Dense STQ `PAIR1` (`stq` section and `stq.layout`), no version change:** dense models (Muse Glimmer 1.5) store
  per-projection `STQ_PAIR1` blobs in the `stq` section under type ids `192..212` (`rate_n = 24..64`, 1.50 to 4.00 bpw)
  with `meta.stq` / `stq.layout` metadata ([Muse Glimmer 1.5 pack](model-file/museglimmer.md#stq-packs)). An engine from
  before dense STQ support refuses such a pack.
- **EXL3 n-gram row types, no version change:** `per_layer_token_embd.weight` of type `180 + K` (K = 1 to 8, `2 + 20K`
  bytes per 160-value row) with `per_layer_token_embd.head_bias` (F16, 160 x 16) beside it
  ([model file](model-file/qwen38-flash-next.md#flash-next-exl3-pack)). An engine from before them refuses the table by type.
  The row width is the tensor's `ne0` (`2 + ne0 K / 8` bytes, the bias `ne0` x 16), the model's `n_embd` / 16: Qwen4-35B-A3B's
  rows are 128 values ([model file](model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack)). The file allows any multiple of 16;
  the engine reads whole 32-value blocks, at most 160. v0.7.0 to v0.7.2 refuse a table of another width than 160 by its block
  geometry.
- **Tensor type 45, `NVFP4_PLANES`, no version change:** NVFP4 as a code plane and 128 x 4-tiled UE4M3 scales (the TMA
  layout; [model file](model-file/qwen38-27b.md#nvfp4_planes-tensor-type-45)), the FP32 scale a separate `<name>.scale`. The Qwen3.8-27B
  pack's MLP and head use it; the engine refuses that pack's older ggml-block form.
- **Tensor type 44, `F8_E4M3`, no version change:** one E4M3 code per value with the matrix's FP32 scale as a separate
  `<name>.scale` tensor (F32 [1]), as NVIDIA's FP8 checkpoints store them. The Qwen3.8-27B pack's projections use it. An engine
  from before it refuses such a tensor by name ("the dense kernels read ...").
- **Engram row types, no version change:** the `engram` section holds rows of IQ4_NL, Q5_K, Q6_K, MXFP4 or MXFP8
  (type 43: one E8M0 scale, then 32 E4M3 codes per 32 values, as Unsloth's standalone table stores it), with the
  geometry in `meta.engram` (`type_id`, `row_values`, `row_bytes`). An engine from before the wider set refuses an
  unknown `type_id`.
- **Added `dspark/gguf`, optional, no version change:** a DeepSeek pack's DSpark drafter. The engine ignores sections it
  does not name, so an engine from before it runs such a pack plain, and a pack without it runs plain on any engine.
- **Added `dmtp`, optional, no version change:** a qwen4exp pack's DMTP drafter (a DFlash2 draft over hyper-connections
  with the MTP T1 residual), stored whole with its tensor table in `meta.dmtp`
  ([tools/convert/dmtp_attach.py](../tools/convert/dmtp_attach.py)). It sits beside the `dflash2` section and needs the
  pack's `mtp/*` sections and a `gguf_kv.general.name` naming a model a published draft exists for (Qwen4-35B-A3B); the
  engine ignores sections it does not name, so an engine from before it runs such a pack
  plain, and a pack without it runs plain on any engine.
- **Added `meta.dflash2.mean_layers`, optional, no version change:** in place of `target_layers` when a qwen4exp pack's DFlash 2
  drafter reads the mean of those layers' hyper-connection streams. An engine from before it refuses the drafter;
  `--drafter mtp` runs there.
- **Added `dflash2` to mistral5 packs, optional, no version change:** a Mistral 5 pack's DFlash 2 block drafter, the
  section and `meta.dflash2` in the form a qwen4exp pack's have
  ([model file](model-file/mistral5.md#dflash-2-drafter)). Its `target_layers` are readouts: a sublayer names the normed
  input its mixer reads, the number of sublayers the final readout. The engine ignores sections it does not name, so an
  engine from before it drafts such a pack with the MTP block, and a pack without it runs as before.
- **Trimmed `meta`:** no `sampling` (the server reads the GGUF metadata's `general.sampling.*` keys), no `profile` or
  `hc8` records and no converter revision, provenance that changed whenever a section was replaced.

## Version 1

- **Contains:** `meta` (with `sampling`, `profile` and `hc8` records and the converter's git revision),
  `tokenizer/*`, `dense`, `dense.index`, `experts`, `experts.layout`, `gguf`, `mtp/*`, `profile`, optionally `hc8`,
  `vision/*`.
- The first single-file format: everything the engine, the server and the vision sidecar load. Without `hc8` the
  engine quantized the hyper-connection matrices at every start.
