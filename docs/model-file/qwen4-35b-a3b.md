# Qwen4-35B-A3B pack

`Qwen4-35B-A3B-NVFP4.basalt` is built from Qwen's official BF16 checkpoint ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)) and
RadixArk's DFlash 2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)). Five
steps, each reading what the one before wrote:

```sh
hf download Qwen/Qwen4-35B-A3B --local-dir Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir Qwen4-35B-A3B-Dflash2

# 1. statistics of the inputs each routed expert sees (vLLM over calibration conversations)
python3 tools/convert/qwen4_expert_stats.py --model Qwen4-35B-A3B --data DATA_DIR --out stats.npz

# 2. the pack: calibrated NVFP4 experts, an IQ4_NL n-gram table, the vision tower, the MTP drafter and its draft vocabulary
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --out BASE.basalt \
    --expert-stats stats.npz --expert-device cuda --ple-q iq4_nl

# 3. the dense projections as int8 rows, the only copy of them
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --dense-i8 only --splice BASE.basalt --out I8.basalt

# 4. the output head's int8 rows, the hyper-connections' FP8 rows and the DFlash 2 drafter; every other section is copied
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --splice I8.basalt --head-i8 --hc-fp8 \
    --drafter Qwen4-35B-A3B-Dflash2 --out HEAD.basalt

# 5. every tensor in one form: the copies the int8 and FP8 sections replace leave the other sections
python3 tools/convert/convert.py --one-copy --splice HEAD.basalt --out Qwen4-35B-A3B-NVFP4.basalt
```

Without `--expert-stats` the experts are rounded without calibration data (per 16 values the UE4M3 scale of least squared error);
`--expert-device cpu` (the default) runs the same rule on the CPU workers, much slower with error feedback. The pack records the
rule in `meta.checkpoint.experts.repack`.

`--splice PACK --ple-q iq4_nl --checkpoint Qwen4-35B-A3B --out NEW.basalt` rounds the n-gram table of a pack built from the same
checkpoint again with the converter's current rule: the table keeps its place in `gguf`, `meta` records the new rule, and every
other section is copied byte for byte. `--ple-q q8_0` the same way builds the pack with its table as Q8_0 rows (about 10 GB larger,
20.3 GiB of RAM with `--ple-io ram`); the other tensors of `gguf` keep their bytes and move with the larger table.

## From Unsloth's GGUF

Unsloth's Q8_K_XL GGUF keeps llama.cpp's next-n block as its last block. The converter writes that block as the engine's
MTP sections, so the resulting pack runs with the GGUF's own drafter:

```sh
# no vision: the pack is the trunk plus mtp/dense, mtp/dense.index and mtp/experts
python3 tools/convert/convert.py --gguf Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
    --compat-bf16 --no-vision --out Qwen4-35B-A3B-Q8_K_XL.basalt

# with the vision projector, when the release ships one beside the shards
python3 tools/convert/convert.py --gguf Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
    --mmproj mmproj.gguf --compat-bf16 --out Qwen4-35B-A3B-Q8_K_XL.basalt
```

Name shard 1; the other shards are found beside it. The source declares 41 blocks with one next-n layer, so the pack
records `qwen4exp.block_count = 40` (the trunk) and keeps `nextn_predict_layers = 1`; the per-layer lists
(`attention.compress_ratios`, `attention.recurrent_layers`) are trimmed to 40. Every `blk.40.*` tensor leaves `dense`,
`gguf` and `meta.tensors` (the drafter's indexer tensors are dropped: the engine's MTP attention reads no indexer state);
its attention, norms, hyper-connections and shared expert become the engine's `mtp/dense`
rows (26 of them, including the six `input_mix_weight_*` matrices whose `hc8` copies the pack also carries, and the two
`block_inject_weight` ones), and its routed experts, already quantized in the UD release, are rounded a second time to Q2_0
for `mtp/experts` (so the drafter is a little weaker than the checkpoint-built one). `--compat-bf16` is required: the trunk's
`hc_*_down_inject` and
`ssm_beta_alpha` are stored Q8_0 and the engine reads them as BF16 (the routers are exactly BF16 already, so they
convert without rounding). Without `--mmproj` there is no vision section, so pass `--no-vision` rather than relying on the
default. The shipped draft vocabulary is added automatically for the 248320-token vocabulary; `--draft-vocab FILE` selects another one.

Unsloth's engram file (`engram/Qwen4-35B-A3B-engram-BF16.gguf_file`) carries the n-gram table BF16, [128, 160003584],
40,960,917,504 bytes; the GGUF shards carry it Q8_0 (about 20.3 GiB). `--ple-gguf` takes the table from the standalone
file byte for byte, type and shape as stored, instead of the shards' copy: the engine reads BF16 PLE rows unchanged, so
the table is not rounded. `--verify` must be given the same flag; without it, the pack's BF16 table is compared with
the shards' Q8_0 copy and reported as differing by design.
The BF16 table is ~18 GiB (19.2 GB) larger than the shards' Q8_0 copy inside the pack, its direct-I/O rows are 256 B instead of
136 B, `--ple-io ram` holds the whole 38 GiB table, and the device gather decodes IQ4_NL/Q8_0/EXL3 rows only (BF16 stays
on the host path). Choose it for quality, not for speed.
The pack records the source and type in `meta.ple`. The engram file's own GGUF metadata is ignored: the n-gram
constants come from the shards, so editing the engram's `qwen4exp.ple.*` keys changes nothing.

```sh
python3 tools/convert/convert.py --gguf Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
    --ple-gguf engram/Qwen4-35B-A3B-engram-BF16.gguf_file --compat-bf16 --no-vision --out Qwen4-35B-A3B-Q8_K_XL-BF16PLE.basalt

python3 tools/convert/convert.py --verify Qwen4-35B-A3B-Q8_K_XL-BF16PLE.basalt \
    --gguf Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf --ple-gguf engram/Qwen4-35B-A3B-engram-BF16.gguf_file
```

The trunk's BF16 attention, GDN and shared-expert projections (`.attn_qkv`, `.attn_gate`, `.ssm_out`, the QSA
`.attn_q/.attn_k/.attn_v/.attn_output` and `.ffn_gate_shexp/.ffn_up_shexp/.ffn_down_shexp`) cannot be served as they
are: the engine's native dense path uploads only quantized matrices, so the converter dequantizes each and rounds it
once to Q8_0 in `gguf` (the GGUF's own Q8_0/Q6_K projections are kept as they are). `meta.conversions.gguf` names
the ten, and `--verify` repeats the rounding and compares the bytes.

With `--sections-from`, a base pack supplies the drafter and vision tower and the next-n block is left out of the trunk instead.
Quality of this pack against BF16: [precision](../precision/qwen4-35b-a3b.md#from-the-ud-q8_k_xl-gguf).

## Sections

- `experts`, `experts.layout`: 256 routed experts per layer, NVFP4 blobs ending in an FP32 tail `{s_gate, s_up, s_down, 0}`. The
  codes come from error-feedback (GPTQ) rounding of the BF16 weights against the statistics file.
- `dense_i8`: every dense projection of the layers (attention, GDN, QSA, shared expert), the indexer's q and k as int8
  codes `[out][in]`, then one FP32 scale per row (amax / 127). It is the only copy of the layers' attention, GDN and shared-expert
  projections; the prompt and decode paths read it.
- `gguf`: the n-gram table as IQ4_NL and the token embedding as Q8_0, in llama.cpp-style names.
- `hc_fp8`: the hyper-connections' down and up matrices (and the draft layer's) as E4M3 codes with one BF16 scale per row,
  rounded once from BF16, their only copy; the prompt and decode paths read it.
- `head_i8`: the output head as int8 rows with one FP32 scale per row (amax / 127), rounded once from the BF16 `lm_head`, its
  only copy.
- `dense`, `dense.index`: the small tensors the decode path reads from one pool (routers, convolutions and norms), their only copy.
- `mtp/dense`, `mtp/experts`, `mtp/draft_vocab`: the model's MTP layer (Q8_0 and BF16 dense, Q2_0 experts) and its draft vocabulary.
- `dflash2`: RadixArk's drafter, its fc, attention and MLP projections Q8_0, the convolutions' kernel projections and the
  candidate selector BF16.
- `vision/mmproj`, `vision/text_vocab`, `tokenizer/*`, `meta`: the vision tower, the tokenizer and chat protocol, the checkpoint's
  geometry and the Apache License 2.0.

A pack without `hc_fp8`, `head_i8` or `dense_i8` runs too: the engine reads each tensor in the form the pack holds (hyper-connections
from `hc8` int8 copies, the head from the GGUF `output.weight`, the dense projections from the GGUF Q6_K or Q8_0 tensors), chosen
once at load and never by window size.

How each stage rounds and what it costs in quality: [precision](../precision/qwen4-35b-a3b.md).
