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
`--expert-device cuda` needs PyTorch with CUDA in the converter's environment; `requirements.txt` covers only the CPU path.

`--splice PACK --ple-q iq4_nl --checkpoint Qwen4-35B-A3B --out NEW.basalt` rounds the n-gram table of a pack built from the same
checkpoint again with the converter's current rule: the table keeps its place in `gguf`, `meta` records the new rule, and every
other section is copied byte for byte. `--ple-q q8_0` the same way builds the pack with its table as Q8_0 rows (about 10 GB larger,
20.3 GiB of RAM with `--ple-io ram`); the other tensors of `gguf` keep their bytes and move with the larger table.

`--splice PACK --mtp --checkpoint DIR --out NEW.basalt` converts the draft layer of a `--one-copy` pack again from DIR's `mtp.*`
tensors, for a checkpoint revision that changes only its MTP weights: `mtp/dense`, `mtp/experts` and the draft layer's matrices in
`hc_fp8` are written as the five steps write them, `meta.sources` follows DIR's shards, and every other section is copied byte for
byte. DIR needs only `config.json` and the shards that hold `mtp.*` tensors; their shapes must be the pack's.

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

## Qwen4-35B-A3B EXL3 pack

From an ExLlamaV3 checkpoint ([Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3), one branch per bitrate),
as the [Flash-Next EXL3 pack](qwen38-flash-next.md#flash-next-exl3-pack) is; the tokenizer, drafter, vision and n-gram table come
from BASE. BASE is a Q8_0 pack converted from a GGUF ([Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)):
the published pack keeps its dense projections only as `dense_i8`, which `--exl3` cannot take its tensor list from.

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "Q8_0/*" --local-dir gguf
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 6.08bpw_h6_ng8 --local-dir exl3-608 --exclude "cal_trace.*"

# 1. BASE: the GGUF's weights with the published pack's DFlash 2 drafter and vision
python3 tools/convert/convert.py --gguf gguf/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --compat-bf16 \
    --sections-from Qwen4-35B-A3B-NVFP4.basalt --name "Qwen4-35B-A3B Q8_0" --out Qwen4-35B-A3B-Q8_0.basalt

# 2. the EXL3 pack
python3 tools/convert/convert.py --sections-from Qwen4-35B-A3B-Q8_0.basalt --exl3 exl3-608 --ngram-from-base \
    --out Qwen4-35B-A3B-EXL3-6.08.basalt
```

- The checkpoint's `ngram_embedding.safetensors` has rows of 128 values (`n_embd` 2048 / 16); the engine's EXL3 n-gram rows
  (`180 + K`) are 160, so `--ngram-from-base` keeps BASE's table.
- Leave `cal_trace.safetensors` (calibration input ids) out of the download: the converter refuses a non-shard file that is
  not a model file.
- The GGUF names the unused ids 248077 and up `[PADn]` where the published pack has `<|reserved_token_n|>`; `--sections-from`
  takes them as the same vocabulary. The GGUF has no `bos_token_id`, which `--exl3` accepts because neither side adds a BOS.
- The drafter is BASE's `dflash2`, with `mtp/draft_vocab`. The published pack is `--one-copy`, so its MTP layer's
  hyper-connection matrices exist only in `hc_fp8`, which `--sections-from` does not copy; step 1 prints a note and leaves the
  MTP layer out. The pack drafts with DFlash 2 only, so a layer split runs without a drafter
  ([drafting](../models/qwen4-35b-a3b.md#drafting)).
