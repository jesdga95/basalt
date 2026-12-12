"""Build the single .basalt model file from the source GGUF shards.

    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \\
        [--mtp-source DIR] [--mtp-dense FILE] [--draft-vocab FILE] [--name NAME] [--compat-bf16] [--no-vision] [--force]
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --sections-from BASE.basalt --out MODEL.basalt [--mtp-checkpoint DIR] \\
        [--name NAME] [--force]
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --hf-dir HF_DIR --out MODEL.basalt [--name NAME] [--force]
    python3 tools/convert/convert.py --gguf Hy4-flash-BF16.gguf --nvfp4 --hf-dir HF_DIR --mmproj MMPROJ.gguf [--dfly FILE] --out MODEL.basalt \\
        [--dense-q6k] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --verify PACK.basalt --gguf MODEL-00001-of-0000N.gguf
    python3 tools/convert/convert.py --dspark FILE --into PACK.basalt --undo-dir DIR
    python3 tools/convert/convert.py --drafter DFLASH2_DIR --into QWEN4EXP_PACK.basalt --undo-dir DIR
    python3 tools/convert/convert.py --dmtp DMTP_DIR --into QWEN4EXP_PACK.basalt --undo-dir DIR
    python3 tools/convert/convert.py --sections-from BASE.basalt --checkpoint DIR --out MODEL.basalt [--dense-q8-0] [--mtp-dense FILE] \\
        [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --sections-from DEEPSEEK.basalt --checkpoint DIR --out MODEL.basalt [--stream-shards] \\
        [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint QWEN4_MOE_DIR --out MODEL.basalt [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint QWEN35_DIR --out MODEL.basalt [--drafter DFLASH2_DIR] [--head nvfp4] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint INKLING2_DIR --out MODEL.basalt [--dflash2 DFLASH2_DIR] [--trunk bf16] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint ERNIE55_DIR --out MODEL.basalt [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --sections-from BASE.basalt --exl3 DIR --out MODEL.basalt [--dense-q8-0] [--ngram-from-base] \\
        [--name NAME] [--workers N] [--force]

Inputs
  --gguf FILE        the model's GGUF: shard 1 of a split model (the others are found beside it) or --gguf per shard
  --sections-from BASE.basalt  with --gguf: the drafter, DSpark and vision sections are copied from BASE byte for byte
                     (BASE's vocabulary must be the GGUF's; an unused id may be [PADn] in one and <|reserved_token_n|> in
                     the other); replaces --mmproj, --mtp-*, --draft-vocab and --dspark. A tensor with a section of its own
                     (the Engram table) whose shard stops after its header is copied from BASE's section of the same
                     tensor. An MTP layer whose hyper-connection matrices only BASE's hc_fp8 holds is left out
  --mtp-checkpoint DIR  with --gguf and --sections-from: the draft layer (mtp/dense, mtp/experts and its copies in hc8)
                     converted from DIR's mtp.* tensors instead of copied from BASE, so a --one-copy BASE still gives a
                     pack with an MTP drafter; DIR needs config.json and the shards that hold mtp.* tensors. BASE's
                     mtp/draft_vocab and block drafter are copied as before
  --mmproj FILE      the vision projector GGUF (required unless --no-vision)
  --hf-dir DIR       hy_v4_flash only: the tencent/Hy4-flash directory (LICENSE and config.json are embedded, the
                     weights are not read); the pack is the GGUF's tensors as they are, with the next-n block as mtp/*
  --nvfp4            hy4flash: the release pack from the BF16 GGUF (tools/convert/hy4flash_bf16.py): routed experts rounded
                     to NVFP4, projections to Q8_0 (--dense-q6k: Q6_K where rows are whole blocks), the Engram table to
                     E4M3; needs --hf-dir (its tokenizer files must equal the GGUF's); --dfly FILE adds the drafter
  --verify PACK      read PACK back against its source --gguf: every section's SHA-256, and every source tensor's
                     bytes (type, shape and SHA-256) at the place the pack's index and layout name; writes nothing.
                     A pack made with --nvfp4 is checked by repeating its roundings
  --dspark FILE      deepseek41 only: the DSpark drafter GGUF, stored whole as the dspark/gguf section
  --mtp-source DIR   the draft layer's BF16 tensors from `mtp_fetch.py fetch --out DIR`; without it there is no drafter
  --mtp-dense FILE   a tuned `mtp/dense` section (raw bytes, same layout as the source; needs --mtp-source); the packs
                     with a self-distilled MTP layer carry one. Its size is checked and its SHA-256 goes to meta.mtp.
                     With --sections-from and --checkpoint it replaces the mtp/dense copied from BASE (same size required)
  --draft-vocab FILE the token subset the draft head may propose (int32 ids; needs --mtp-source)

From an NVFP4 checkpoint (--sections-from with --checkpoint)
  --checkpoint DIR   NVIDIA Model Optimizer's NVFP4 safetensors (config.json, the model-NNNNN-of-NNNNN shards, the FP8
                     n-gram table shards, tokenizer files, generation_config.json, README.md). The routed experts keep
                     their E2M1 codes and UE4M3 scales, moved into Basalt's blocks with the FP32 tail {s_gate, s_up,
                     s_down, 0} from weight_scale_2. A dense projection the checkpoint stores in a quantized form is
                     decoded to its values and quantized once: MXFP8 (E4M3 codes, one E8M0 scale per 32) and FP8 (one
                     FP32 scale) to Q6_K, NVFP4 (as NVIDIA's quantization-aware distillation exports its shared
                     experts) likewise to Q6_K or Q8_0, and BF16 where the checkpoint has BF16. Each form goes to Q6_K
                     where rows are whole 256-value blocks, Q8_0 elsewhere and for the output head and token embedding;
                     the other tensors keep BF16 or become F32/F16 as the engine reads them; the n-gram table (FP8
                     code x scale, or BF16) as Q8_0, or as IQ4_NL with --ple-q. The GGUF metadata and the tokenizer come from the
                     checkpoint's files.
                     Model Optimizer's FP4-Local layout is read too: the shards in tensors/, expert scales as CSF stream
                     pairs (decoded bit for bit), MXFP8 projections, F32 norm weights, and an NVFP4 n-gram table (E2M1
                     code x UE4M3 block scale x weight_scale_2 as Q8_0)
  --dense-q8-0       Q8_0 projections instead of Q6_K (the 8-bit dense variant)
  The drafter and vision sections come from BASE byte for byte; BASE's vocabulary must be the checkpoint's.

From NVIDIA's DeepSeek-V4.1 NVFP4 checkpoint (a deepseek41 BASE; tools/convert/checkpoint_deepseek41.py)
  --checkpoint DIR   config.json, model.safetensors.index.json and the shards. The routed experts are repacked as above
                     (w1 gate, w3 up, w2 down); the FP8 projections become Q8_0 of their exact values (BF16 where BASE
                     reads BF16); the MXFP4 Engram rows are kept. Tokenizer, metadata, vision and drafter are BASE's
  --stream-shards    the shards may arrive while the conversion runs, in file order (another process downloads them), and
                     each is deleted once its tensors are written: the disk holds the pack and a shard or two

From a Qwen4-MoE checkpoint (no --sections-from; the Qwen4-Exp architecture at the widths of its config.json)
  --checkpoint DIR   the same NVFP4 safetensors layout as above (transformers' tensor names, per-expert NVFP4 matrices, BF16
                     dense tensors, the n-gram table as NVFP4, FP8, BF16 or F32 shards). The pack has no drafter or vision
                     sections; the architecture is qwen4exp, its widths come from the metadata.

From a dense qwen35 NVFP4 checkpoint (no --sections-from; tools/convert/checkpoint_qwen35.py)
  --checkpoint DIR   an NVFP4 checkpoint of a Qwen3.5-family dense model, NVIDIA Model Optimizer's
                     (nvidia/Qwen3.8-27B-NVFP4) or compressed-tensors' (QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4): NVFP4
                     projections keep their codes and scales, FP8 ones their E4M3 codes, NVFP4 GDN a / b become BF16 of
                     their values, a BF16 head becomes FP8 E4M3 rows, the drafter's BF16 projections Q8_0, the vision
                     tower an mmproj GGUF; tokenizer and metadata from the checkpoint's files. Everything comes from DIR.
  --drafter DIR      z-lab's DFlash 2 block drafter for the model (z-lab/Qwen3.8-27B-DFlash2), added as dflash.* tensors;
                     with a gemma4 checkpoint, Google's assistant drafter (google/gemma-4-*-it-assistant) as assistant.*
  --head fp8|nvfp4   a BF16 head as FP8 E4M3 rows with an FP32 scale per row (amax / 448, the default) or rounded once
                     to NVFP4 (UE4M3 scale of least squared error per 16 values); a head already NVFP4 is kept
  --mlp-nvfp4        with a gemma4 checkpoint (tools/convert/checkpoint_gemma4.py): the MLP's projections rounded once to
                     NVFP4 planes, the attention's FP8 (a dense model too large for its card in FP8)

From an Inkling 2 checkpoint (no --sections-from; tools/convert/checkpoint_inkling2.py)
  --checkpoint DIR   Thinking Machines' Inkling 2 checkpoint (NVFP4 / MXFP8 experts, BF16 dense projections and vision
                     tower, mtp.safetensors beside the shards)
  --dflash2 DIR      a DFlash 2 block drafter for Inkling 2 (incoai/Inkling-2-Mini-DFlash2), embedded as dflash2.*
                     tensors in place of dspark.*
  --trunk bf16       store the fused attention projections (q, k, v, output, gate, rel, sink) BF16 instead of Q8_0:
                     the trunk is then lossless in the pack (decode reads twice the trunk bytes)

From an ERNIE-5.5-Flash checkpoint (no --sections-from; tools/convert/checkpoint_ernie55.py)
  --checkpoint DIR   Baidu's ERNIE-5.5-Flash-Preview checkpoint (baidu/ERNIE-5.5-Flash-Preview): MXFP4 routed experts
                     kept bit for bit, 128x128 FP8 dense projections rounded once to Q8_0, embeddings and head BF16,
                     norms / mHC / sinks / routers F32. Attach the bundled DSpark drafter (`model.mtp.*`) afterwards
                     with tools/convert/dspark_ernie55_attach.py --checkpoint DIR --into MODEL.basalt.

From an EXL3 checkpoint (--sections-from with --exl3)
  --exl3 DIR         an ExLlamaV3 EXL3 checkpoint of the model (config.json and the model-NNNNN-of-NNNNN shards). The
                     routed experts keep their trellis words and fp16 scale vectors (tools/convert/exl3_checkpoint.py).
  --chat-template FILE  with --exl3: FILE becomes the pack's chat template (tokenizer/chat_template.jinja and the
                     tokenizer.chat_template metadata), instead of the one --sections-from carries. For a tuned template
                     of the same model; its tokenizer and vocabulary are unchanged.
                     Every other language-model tensor is computed from its EXL3 form in double and stored once in
                     the form the engine reads: projections and shared experts as Q6_K where the source matrix has at most
                     6 bits per weight and its rows are whole 256-value blocks, else Q8_0; output head and token
                     embedding as Q8_0, the rest BF16, F32 or F16 as in the NVFP4 conversion. The n-gram table is the
                     checkpoint's ngram_embedding.safetensors when DIR holds it (its rows byte for byte, with its head
                     biases), BASE's otherwise or with --ngram-from-base; the conversion prints which. The GGUF metadata, tokenizer, drafter and vision sections
                     are BASE's, so BASE must be a pack of the same model (its vocabulary must be DIR's tokenizer's,
                     its merges those of merges.txt or, with tiktoken.model in DIR, the ones a pack built from it has).
                     BASE's other forms of its own projections, head and hyper-connection matrices (dense_i8, head_i8,
                     hc_fp8) are left out; so is an MTP layer whose matrices only hc_fp8 held (a --one-copy BASE), as
                     with --sections-from.
  --dense-q8-0       Q8_0 projections and shared experts whatever the source bitrate
  --ngram-from-base  BASE's n-gram table even when DIR holds ngram_embedding.safetensors

Qwen4 routed experts as MXFP8 (a qwen4exp pack spliced)
    python3 tools/convert/convert.py --splice BASE.basalt --experts-mxfp8 LAYERS --checkpoint DIR --out MODEL.basalt [--workers N] [--force]
  BASE is a qwen4exp pack built from DIR, a BF16 checkpoint. The routed experts of LAYERS (0-39 for every layer of
  Qwen4-35B-A3B) are rounded once from DIR's BF16 weights to MXFP8 (type 46: per 32 values the UE8M0 scale that brings
  the largest magnitude within 448, E4M3 codes to nearest), gate, up and down alike; the other layers keep BASE's
  experts and every other section is copied byte for byte. A Q8_0 n-gram table is a separate --splice --ple-q q8_0 pass.

The 8-bit Qwen4 pack (MXFP8 experts, Q8_0 projections), straight from the BF16 checkpoint
    python3 tools/convert/convert.py --checkpoint DIR --experts-mxfp8 0-39 --dense-q8-0 --ple-q q8_0 --head-i8 --drafter DFLASH2_DIR --out MODEL.basalt [--workers N] [--force]
  DIR is the BF16 checkpoint (its mtp.* tensors become the draft layer; its vision tower the vision sections). Every
  layer's routed experts are rounded once to MXFP8 (as in the splice above, with no NVFP4 pack to start from), the
  projections and shared experts stay Q8_0 blocks, the n-gram table is Q8_0, the output head also gets the head_i8
  section (int8 rows, rounded once from the BF16 lm_head), and DFLASH2_DIR (model.safetensors and config.json of a
  DFlash 2 block drafter) becomes the dflash2 section. The hc8 section is written as for every pack. --head-i8,
  --drafter, --dense-q8-0 and --ple-q also work without --experts-mxfp8 (NVFP4 experts).

Dense requantization
    python3 tools/convert/convert.py --requant-dense-q6k PACK.basalt [--checkpoint DIR] --out MODEL.basalt [--workers N] [--force]
  Every Q8_0 dense projection whose rows are whole 256-value blocks (GDN qkv/z/out, attention q/k/v/o, the shared
  experts' gate and up) is written as Q6_K; everything else is copied byte for byte. --checkpoint DIR quantizes from the
  BF16 shards (each tensor is checked against the Q8_0 copy in PACK); without it the Q8_0 values are requantized.

Adding the drafter to a deepseek41 pack that exists
  --dspark FILE --into PACK.basalt --undo-dir DIR
                     writes dspark/gguf and a new meta past the file's end and replaces the header in one write: no other
                     section moves or changes. DIR (new) keeps the old header and meta;
  --roll-back --into PACK.basalt --undo-dir DIR
                     puts them back and cuts the file to its old size.

Options
  --name NAME        the model's name, reported by the server
  --compat-bf16      convert small projections stored in another form to BF16 (round-to-nearest-even, recorded in
                     meta.conversions)
  --no-vision        leave out the vision projector
  --force            overwrite --out

Every mode writes a version 2 file; its `hc8` section is computed from the file's own hyper-connection matrices
(tools/convert/hc8.py). Sections are listed in include/basalt/core/model_format.hpp. Everything is streamed.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file, gguf_reader, tokenizer
import arch as A  # noqa: E402
import hc8 as H  # noqa: E402
import model_sections as S  # noqa: E402
import qwen4moe_spec as Q4  # noqa: E402
import tiktoken_tokenizer as TT  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile, ModelWriter, Stream, append_section, undo_append  # noqa: E402

FINGERPRINT_BYTES = 64 << 20

MTP_LAYER_SECTIONS = ("mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/experts.layout")

QWEN = A.for_architecture("qwen4exp")


def model_license(kv: dict) -> dict:
    """Flash-Next's license, with its full text (the license requires it in every copy)."""
    return QWEN.license(kv)


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


# ------------------------------------------------------------------ helpers
def fingerprint(path: Path) -> str:
    """sha256 over the first and last 64 MiB and the size: fast, and enough to tell two files apart."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        f.seek(max(0, size - FINGERPRINT_BYTES))
        h.update(f.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", size))
    return h.hexdigest()


def source_record(path: Path) -> dict:
    return {"path": path.name, "size": path.stat().st_size, "fingerprint_sha256_first_last_64mib_and_size": fingerprint(path)}


def check_dspark(path: Path) -> None:
    """Stops on what the engine's drafter cannot read: another architecture, or dense tensors no decode kernel reads."""
    from gguf_reader import GGUFFile
    if not path.is_file():
        die(f"missing input: {path}")
    try:
        g = GGUFFile(path)
    except (ValueError, KeyError, struct.error) as e:
        die(f"{path}: {e}")
    if g.metadata.get("general.architecture") != "dflash":
        die(f"{path} is not a DSpark (dflash) drafter GGUF")
    for t in g.tensors:
        if t.name == "fc.weight" and t.type_name in ("BF16", "F16", "F32"):
            die(f"{path}: {t.name} is {t.type_name}, which no decode kernel reads; take the Q8_0 drafter")


def add_dense_i8(a) -> None:
    """--dense-i8 both with --into: the int8 copy of the dense projections joins a qwen4exp pack built from --checkpoint,
    beside the Q6_K / Q8_0 copies; no other section moves, and --roll-back restores the pack bit for bit."""
    import multiprocessing
    import checkpoint as C
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if C.DenseInt8.SECTION in m.sections:
        die(f"{pack} has an int8 dense copy already")
    try:
        di8 = C.DenseInt8(C.CheckpointDense(C.Checkpoint(a.checkpoint), True), a.dense_i8_scale)
    except S.ConvertError as e:
        die(str(e))
    for name in di8.replaced:
        t, rec = meta.get("tensors", {}).get(name), di8.tensors[name]
        if t is None or [int(d) for d in t["shape"]] != [rec["in"], rec["out"]]:
            die(f"{pack}: {name} is {t and t['shape']} in the pack, [{rec['in']}, {rec['out']}] in {a.checkpoint}")
    with tempfile.TemporaryDirectory(dir=pack.parent) as tmp, multiprocessing.Pool(a.workers) as pool:
        sec = Path(tmp) / "dense_i8.bin"
        with open(sec, "wb") as f:
            for b in di8.chunks(pool):
                f.write(b)
        if sec.stat().st_size != di8.total:
            die(f"the int8 copy is {sec.stat().st_size} bytes, its plan {di8.total}")
        meta["dense_i8"] = di8.record(False)
        try:
            append_section(str(pack), di8.SECTION, str(sec),
                           json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
        except (ValueError, FileExistsError) as e:
            die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(di8.SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")


def splice_dense_i8(a) -> None:
    """--dense-i8 only --splice BASE --checkpoint DIR --out PACK: BASE (a qwen4exp pack built from DIR) with the int8 copy
    as the only copy of the projections it stands in for. Those leave gguf, whose other tensors keep their bytes and are
    packed again; dense_i8 joins; meta.tensors follows the new gguf; every other section is copied byte for byte."""
    import multiprocessing
    import checkpoint as C
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    if C.DenseInt8.SECTION in base.sections or meta.get("dense_i8"):
        die(f"{src} has an int8 dense copy already; splice the pack without it")
    try:
        di8 = C.DenseInt8(C.CheckpointDense(C.Checkpoint(a.checkpoint), True), a.dense_i8_scale)
    except S.ConvertError as e:
        die(str(e))
    tens = meta["tensors"]
    for name, rec in di8.tensors.items():
        if name.startswith("mtp."):
            continue          # the draft layer's: mtp/dense, which stays
        t = tens.get(name)
        if t is None or [int(d) for d in t["shape"]] != [rec["in"], rec["out"]]:
            die(f"{src}: {name} is {t and t['shape']} in the pack, [{rec['in']}, {rec['out']}] in {a.checkpoint}")
    gone = set(di8.replaced)
    if bad := sorted(n for n in gone if tens[n]["type"] not in ("Q6_K", "Q8_0")):
        die(f"{src}: {bad[0]} is {tens[bad[0]]['type']} in the pack, Q6_K or Q8_0 in {a.checkpoint}")
    g_off, g_size = base.section("gguf")
    if any(t["offset"] + t["bytes"] > g_size for t in tens.values()):
        die(f"{src}: meta.tensors runs past the gguf section")
    keep = sorted((n for n in tens if n not in gone), key=lambda n: tens[n]["offset"])
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            moved = {}
            for name in base.names():
                if name == "meta":
                    continue
                off, size = base.section(name)
                if name != "gguf":
                    job.file(name, src, off, size)
                    if w.entries[-1][3] != base.sections[name][2]:
                        die(f"section {name}: the copy's SHA-256 differs from {src}'s")
                    continue
                t = time.time()
                offs = w.add_parts("gguf", [(str(src), g_off + tens[n]["offset"], tens[n]["bytes"]) for n in keep],
                                   TENSOR_ALIGN)
                job._report("gguf", w.entries[-1][2], time.time() - t)
                moved = dict(zip(keep, offs))
            job.chunks(di8.SECTION, di8.chunks(pool), di8.total)
        meta["tensors"] = {n: {**t, "offset": moved[n]} for n, t in tens.items() if n not in gone}
        meta["dense_i8"] = di8.record(True)
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def splice_head_i8(a) -> None:
    """See _splice_head_i8; the drafter's staged section file is removed however it ends."""
    with contextlib.ExitStack() as stack:
        _splice_head_i8(a, stack)


def _splice_head_i8(a, stack: contextlib.ExitStack) -> None:
    """--splice BASE --out PACK with any of --head-i8 --checkpoint DIR, --hc-fp8 --checkpoint DIR and
    --drafter DIR: BASE (a qwen4exp pack, built from DIR) with the head_i8 section added (the output head as int8 rows
    rounded once from DIR's BF16 lm_head), the hc_fp8 section added (checkpoint.HcFp8) and the dflash2 section in place of BASE's (dflash2_attach.py's rounding of the
    drafter's BF16 tensors). Every other section is copied byte for byte; BASE is never touched."""
    import multiprocessing
    import checkpoint as C
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    hd = None
    if a.head_i8:
        if C.HeadInt8.SECTION in base.sections or meta.get("head_i8"):
            die(f"{src} has an int8 head already")
        try:
            hd = C.HeadInt8(C.Checkpoint(a.checkpoint))
        except S.ConvertError as e:
            die(str(e))
    hc = None
    if a.hc_fp8:
        if C.HcFp8.SECTION in base.sections or meta.get("hc_fp8"):
            die(f"{src} has an hc_fp8 section already")
        try:
            hc = C.HcFp8(C.Checkpoint(a.checkpoint))
        except S.ConvertError as e:
            die(str(e))
    drafter = None
    if a.drafter:
        import dflash2_attach as DF
        d = Path(a.drafter)
        dsrc, dcfg = d / "model.safetensors", d / "config.json"
        if not dsrc.is_file() or not dcfg.is_file():
            die(f"{d}: expected model.safetensors and config.json")
        kv = meta.get("gguf_kv") or {}
        vocab = len(kv["tokenizer.ggml.tokens"]) if isinstance(kv.get("tokenizer.ggml.tokens"), list) \
            else int(kv.get("qwen4exp.vocab_size", 0))
        drafter = DF.dflash2_record(dsrc, json.loads(dcfg.read_text()), int(kv["qwen4exp.embedding_length"]), vocab,
                                    int(kv["qwen4exp.block_count"]))
        dtmp = stack.enter_context(DF.staged_file(out.parent, ".dflash2-"))
        DF.write_section(dsrc, drafter["tensors"], dtmp)
        drafter["bytes"] = dtmp.tell()
        dtmp.close()   # the job reads it by name
        meta["dflash2"] = drafter
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for name in base.names():
                if name == "meta" or (drafter is not None and name == "dflash2"):
                    continue
                off, size = base.section(name)
                job.file(name, src, off, size)
                if w.entries[-1][3] != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            if drafter is not None:
                job.file("dflash2", Path(dtmp.name), 0, drafter["bytes"])
            if hd is not None:
                job.chunks(hd.SECTION, hd.chunks(pool), hd.total)
            if hc is not None:
                job.chunks(hc.SECTION, hc.chunks(pool), hc.total)
        if hd is not None:
            meta["head_i8"] = hd.record()
        if hc is not None:
            meta["hc_fp8"] = hc.record()
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def splice_ple(a) -> None:
    """--splice BASE --ple-q Q --checkpoint DIR --out PACK: BASE (a qwen4exp pack built from DIR) with its n-gram table
    rounded again from DIR's stored values as Q rows. The other tensors of gguf keep their bytes (and, when the table keeps
    its size, their offsets); meta.tensors and the conversion record follow the new table; every other section is copied
    byte for byte."""
    import multiprocessing
    import checkpoint as C
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    name = "per_layer_token_embd.weight"
    tens = meta["tensors"]
    t = tens.get(name)
    if t is None:
        die(f"{src} has no n-gram table")
    try:
        ck = C.Checkpoint(a.checkpoint)
        ple = C.ple_table(ck, Q4.Spec.from_text_config(ck.text).ple_head_dim, quant=a.ple_q)
    except (S.ConvertError, Q4.SpecError) as e:
        die(str(e))
    rec = [c for c in (meta.get("conversions") or {}).get("tensors") or [] if c.get("name") == name]
    if len(rec) != 1:
        die(f"{src}: meta.conversions has {len(rec)} records of {name}")
    g_off, g_size = base.section("gguf")
    order = sorted(tens, key=lambda n: tens[n]["offset"])
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for sec in base.names():
                if sec == "meta":
                    continue
                off, size = base.section(sec)
                if sec != "gguf":
                    job.file(sec, src, off, size)
                    if w.entries[-1][3] != base.sections[sec][2]:
                        die(f"section {sec}: the copy's SHA-256 differs from {src}'s")
                    continue
                t0 = time.time()
                parts = [Stream(ple.nbytes, ple.chunks(pool)) if n == name
                         else (str(src), g_off + tens[n]["offset"], tens[n]["bytes"]) for n in order]
                offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
                if ple.nbytes == t["bytes"] and (w.entries[-1][2] != g_size
                                                 or any(o != tens[n]["offset"] for n, o in zip(order, offs))):
                    die("the new gguf section does not keep every tensor's offset and the section's size")
                job._report("gguf", w.entries[-1][2], time.time() - t0)
        for n, o in zip(order, offs):
            tens[n]["offset"] = o
        t.update(type=ple.type_name, type_id=ple.type_id, bytes=ple.nbytes)
        rec[0].update(ple.conversion)
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def base_expert_layout(text: str) -> list[tuple[int, int, int, int, int]]:
    """A v5 / v6 `experts.layout` as (layer, gu_type, d_type, offset, blob_bytes) lines."""
    head = text.splitlines()[0] if text else ""
    m = re.match(r"# experts v(\d+):", head)
    if not m or int(m.group(1)) not in (5, 6):
        die(f"the base pack's expert layout is not v5 or v6: {head!r}")
    out = []
    for line in text.splitlines()[1:]:
        if line.strip():
            out.append(tuple(int(v) for v in line.split()[:5]))
    return out


def splice_experts_mxfp8(a) -> None:
    """--splice BASE --experts-mxfp8 LAYERS --checkpoint DIR --out PACK: BASE (a qwen4exp pack built from DIR, a BF16
    checkpoint) with the routed experts of LAYERS rounded once from DIR's weights to MXFP8. The other layers' experts
    keep BASE's bytes; experts, experts.layout and meta.checkpoint.experts follow; every other section is copied byte
    for byte."""
    import multiprocessing
    import checkpoint as C
    import checkpoint_gemma4 as G4
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    layers = G4.parse_layers(a.experts_mxfp8)
    if not layers:
        die("--experts-mxfp8 names no layer")
    try:
        ck = C.Checkpoint(a.checkpoint)
        ex = C.ExpertsMxfp8(ck, layers, base_expert_layout(base.read("experts.layout").decode("utf-8")),
                            (str(src), base.section("experts")[0]))
    except S.ConvertError as e:
        die(str(e))
    old = (meta.get("checkpoint") or {}).get("experts")
    rec = {"format": "mxfp8" if len(ex.layers) == ex.n_layers else "nvfp4 + mxfp8", "source": "weight (BF16)",
           "repack": ex.repack_text()}
    if len(ex.layers) < ex.n_layers and old is not None:
        rec["other_layers"] = old
    meta.setdefault("checkpoint", {})["experts"] = rec
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for sec in base.names():
                if sec == "meta":
                    continue
                if sec == "experts":
                    t0 = time.time()
                    w.add_parts("experts", list(ex.parts(pool)), 16)
                    if w.entries[-1][2] != ex.total:
                        die(f"the experts section is {w.entries[-1][2]} bytes, its layout {ex.total}")
                    job._report("experts", w.entries[-1][2], time.time() - t0)
                elif sec == "experts.layout":
                    job.bytes(sec, ex.layout_text())
                else:
                    off, size = base.section(sec)
                    job.file(sec, src, off, size)
                    if w.entries[-1][3] != base.sections[sec][2]:
                        die(f"section {sec}: the copy's SHA-256 differs from {src}'s")
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def hc8_with_draft(base: ModelFile, src: Path, dense_index: bytes, mtp_dense: bytes, mtp_index: bytes) -> bytes:
    """BASE's hc8 section with the draft layer's copies made from `mtp_dense`: the main layers' copies come from BASE's
    dense section as before, and must come out as BASE's bytes (table, offsets and blobs)."""
    off, size = base.section("dense")
    with open(src, "rb") as f:
        def read(name, o, n):
            if name == "mtp/dense":
                return mtp_dense[o:o + n]
            f.seek(off + o)
            return f.read(n)
        try:
            new = H.section(read, dense_index, mtp_index)
        except H.Hc8Error as e:
            die(f"hc8: {e}")
    old = base.read("hc8")
    if len(new) != len(old):
        die(f"{src}: hc8 would take {len(new)} bytes, not {len(old)}")
    n = H.HEADER.unpack_from(old, 0)[2]
    table_end = H.HEADER.size + n * H.ENTRY.size
    if new[:table_end] != old[:table_end]:
        die(f"{src}: hc8's table would change")
    for i in range(n):
        raw, _, _, _, _, at, nb = H.ENTRY.unpack_from(old, H.HEADER.size + i * H.ENTRY.size)
        name = raw.rstrip(b"\0").decode()
        if not name.startswith("mtp.") and new[at:at + nb] != old[at:at + nb]:
            die(f"{src}: hc8's copy of {name} would change; its dense section is not what hc8 was made from")
    return new


def mtp_sources(meta: dict, shards: list[dict], src: Path) -> None:
    """meta after --mtp takes the draft layer from the checkpoint shards `shards` (source records). A pack converted from
    the checkpoint updates those shards' rows of meta.sources. A pack converted from a GGUF took its draft layer from
    --sections-from's pack: meta.mtp.checkpoint names the shards and sections_from no longer lists mtp/* as copied."""
    sources = {r["path"]: r for r in meta.get("sources") or []}
    if any(p.endswith(".gguf") for p in sources):         # beside them, an attached drafter's own files (--drafter)
        meta["mtp"]["checkpoint"] = shards
        sf = meta.get("sections_from")
        if sf and "copied" in sf:
            sf["copied"] = [n for n in sf["copied"] if not n.startswith("mtp/")]
        return
    for r in shards:
        if r["path"] not in sources:
            die(f"{src}: meta.sources has no {r['path']}; the pack comes from a checkpoint with other shards")
        sources[r["path"]].update(r)


def splice_mtp(a) -> None:
    """--splice BASE --mtp --checkpoint DIR --out PACK: BASE (a qwen4exp pack whose draft layer is its checkpoint's mtp.*
    tensors) with that layer converted again from DIR's mtp.* tensors, as a build from DIR writes it. Two kinds of BASE:
    a --one-copy pack (mtp/dense, mtp/experts and the draft layer's matrices in hc_fp8, as a build followed by --hc-fp8
    and --one-copy writes them), or a pack whose draft layer is only in mtp/* and hc8 (a --checkpoint build, or a --gguf
    one with --sections-from: mtp/dense, mtp/experts and hc8's copies of the draft layer's matrices). DIR holds the same
    tensors at the same shapes (config.json and the shards with mtp.* tensors suffice), so every section keeps its place
    and size. meta.sources follows DIR's shards (a pack converted from a GGUF records them in meta.mtp.checkpoint
    instead); every other section, and every other copy in hc_fp8 or hc8, is copied byte for byte."""
    import multiprocessing
    import checkpoint as C
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    rec = meta.get("mtp") or {}
    if rec.get("from") != "checkpoint mtp.*" or (rec.get("dense") or {}).get("tuning"):
        die(f"{src}: its draft layer is not its checkpoint's mtp.* tensors as converted; --mtp converts only those")
    fp8 = (meta.get("hc_fp8") or {}).get("tensors") or {}
    draft_i8 = any(n.startswith("mtp.") for n in (meta.get("dense_i8") or {}).get("tensors") or {})
    one_copy = "hc8" not in base.sections and bool(fp8) and not draft_i8
    if not one_copy and ("hc8" not in base.sections or fp8 or draft_i8):
        die(f"{src} holds draft-layer tensors in more than one form; --mtp takes a --one-copy pack, or one whose draft "
            "layer is only in mtp/* and hc8")
    draft_fp8 = {n: e for n, e in fp8.items() if n.startswith("mtp.")}
    try:
        ck = C.Checkpoint(a.checkpoint)
        mtp = C.CheckpointMtp(ck, {n[len("mtp."):] for n in draft_fp8})
        hc = C.HcFp8(ck, draft_only=True) if one_copy else None
        dense = b"".join(mtp.dense_chunks())
    except S.ConvertError as e:
        die(str(e))
    index = mtp.dense_index()
    if index != base.read("mtp/dense.index"):
        die(f"{a.checkpoint}: its draft layer's tensors or shapes are not {src}'s (mtp/dense.index would change)")
    if mtp.expert_bytes != base.section("mtp/experts")[1]:
        die(f"{a.checkpoint}: its draft experts take {mtp.expert_bytes} bytes, {src}'s {base.section('mtp/experts')[1]}")
    if one_copy:
        hc_at = base.section("hc_fp8")[1] - hc.total     # the draft layer's matrices are the section's last
        if {n: {**e, "codes": hc_at + e["codes"], "scales": hc_at + e["scales"]} for n, e in hc.entries.items()} != draft_fp8:
            die(f"{src}: hc_fp8 does not end with the draft layer's matrices at {a.checkpoint}'s shapes")
        new_hc8 = None
    else:
        new_hc8 = hc8_with_draft(base, src, base.read("dense.index"), dense, index)
    mtp_sources(meta, [source_record(p) for p in sorted({ck.t[n][0] for n in ck.t if n.startswith("mtp.")})], src)
    rec["source_sha256"] = mtp.source_sha256()
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for name in base.names():
                if name == "meta":
                    continue
                off, size = base.section(name)
                # a section added later with --into sits past the gap the old meta left (zeroed): keep that gap
                w.f.seek(0, os.SEEK_END)
                if w.f.tell() < off:
                    w.f.write(b"\0" * (off - w.f.tell()))
                if name == "mtp/dense":
                    job.bytes(name, dense)
                elif name == "mtp/dense.index":
                    job.bytes(name, index)
                elif name == "mtp/experts":
                    job.chunks(name, mtp.expert_chunks(pool))
                elif name == "hc8" and new_hc8 is not None:
                    job.bytes(name, new_hc8)
                elif name == "hc_fp8" and hc is not None and hc.total:
                    t = time.time()
                    w.add_parts(name, [(str(src), off, hc_at), Stream(hc.total, hc.chunks(pool))], C.I8_ALIGN)
                    job._report(name, w.entries[-1][2], time.time() - t)
                else:
                    job.file(name, src, off, size)
                    if w.entries[-1][3] != base.sections[name][2]:
                        die(f"section {name}: the copy's SHA-256 differs from {src}'s")
                if w.entries[-1][1:3] != (off, size):
                    die(f"section {name} would not keep its place and size")
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def splice_one_copy(a) -> None:
    """--one-copy --splice BASE --out PACK: BASE (a qwen4exp pack with an hc_fp8 section) with every tensor in one form.
    The hyper-connection down and up matrices stay only as hc_fp8 (they leave gguf, dense, dense_i8, mtp/dense and the hc8
    section goes); the draft layer's int8 rows leave dense_i8; the dense pool's tensors leave gguf; with a head_i8 section,
    output.weight leaves gguf (its dense index row stays: the head's shape). The sections that lose tensors are packed again
    with their other tensors' bytes as they are; every other section is copied byte for byte; BASE is never touched."""
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    fp8 = set(((meta.get("hc_fp8") or {}).get("tensors") or {}))
    if not fp8:
        die(f"{src} has no hc_fp8 section: its hyper-connection matrices have no other form to keep")
    tens = meta["tensors"]
    # the dense pool: its rows, without the FP8 matrices
    idx = base.read("dense.index").decode("utf-8").splitlines()
    head = [l for l in idx if l.startswith("#")]
    rows = [l.split() for l in idx if l and not l.startswith("#")]
    align = int(head[1].split()[2]) if len(head) > 1 and head[1].startswith("# align") else 64
    pool_rows = [r for r in rows if r[0] not in fp8]
    pooled = {r[0] for r in rows if int(r[4]) > 0}
    gone_gguf = {n for n in tens if n in pooled or n in fp8}
    if meta.get("head_i8"):   # the head's int8 rows are its only form
        gone_gguf.add("output.weight")
    d_off, _ = base.section("dense")
    g_off, _ = base.section("gguf")
    keep = sorted((n for n in tens if n not in gone_gguf), key=lambda n: tens[n]["offset"])
    # dense_i8 without the FP8 matrices and without the draft layer's rows (the drafter reads its mtp/dense projections)
    di8 = meta.get("dense_i8")
    i8_keep = []
    if di8:
        i8_off, _ = base.section("dense_i8")
        scale_bytes = 4 if di8.get("scale", "fp32") == "fp32" else 2
        i8_keep = sorted((n for n in di8["tensors"] if n not in fp8 and not n.startswith("mtp.")),
                         key=lambda n: di8["tensors"][n]["offset"])
    # mtp/dense without the FP8 matrices (named mtp. + their mtp/dense name in hc_fp8)
    mtp_rows = None
    if "mtp/dense.index" in base.sections:
        mi = base.read("mtp/dense.index").decode("utf-8").splitlines()
        mtp_head = [l for l in mi if l.startswith("#")]
        mtp_rows = [l.split() for l in mi if l and not l.startswith("#") and "mtp." + l.split()[0] not in fp8]
        m_off, _ = base.section("mtp/dense")
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        print("writing sections:", flush=True)
        for name in base.names():
            if name in ("meta", "hc8", "dense.index", "mtp/dense.index"):
                continue
            off, size = base.section(name)
            t = time.time()
            if name == "gguf":
                offs = w.add_parts("gguf", [(str(src), g_off + tens[n]["offset"], tens[n]["bytes"]) for n in keep],
                                   TENSOR_ALIGN)
                moved = dict(zip(keep, offs))
            elif name == "dense":
                byte_rows = [r for r in pool_rows if int(r[4]) > 0]
                offs = w.add_parts("dense", [(str(src), d_off + int(r[3]), int(r[4])) for r in byte_rows], align)
                for r, o in zip(byte_rows, offs):
                    r[3] = str(o)
                at = 0
                for r in pool_rows:
                    r[5] = str(at)
                    at += (int(r[6]) + align - 1) // align * align
                text = ["# dense index v3\n", "# align %d pool %d tensors %d\n" % (align, at, len(pool_rows))]
                text += [" ".join(r) + "\n" for r in pool_rows]
                job._report("dense", w.entries[-1][2], time.time() - t)
                job.bytes("dense.index", "".join(text).encode("utf-8"))
                continue
            elif name == "dense_i8" and di8:
                ts = di8["tensors"]
                parts = []
                for n in i8_keep:
                    r = ts[n]
                    parts += [(str(src), i8_off + r["offset"], r["in"] * r["out"]),
                              (str(src), i8_off + r["scales_offset"], r["out"] * scale_bytes)]
                offs = w.add_parts("dense_i8", parts, int(di8.get("align", 256)))
                di8["tensors"] = {n: {**ts[n], "offset": offs[2 * i], "scales_offset": offs[2 * i + 1]}
                                  for i, n in enumerate(i8_keep)}
                di8["bytes"] = w.entries[-1][2]
            elif name == "mtp/dense" and mtp_rows is not None:
                offs = w.add_parts("mtp/dense", [(str(src), m_off + int(r[4]), int(r[5])) for r in mtp_rows], 256)
                for r, o in zip(mtp_rows, offs):
                    r[4] = str(o)
                job._report(name, w.entries[-1][2], time.time() - t)
                job.bytes("mtp/dense.index", "".join(l + "\n" for l in mtp_head).encode("utf-8") +
                          "".join(" ".join(r) + "\n" for r in mtp_rows).encode("utf-8"))
                continue
            else:
                job.file(name, src, off, size)
                if w.entries[-1][3] != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
                continue
            job._report(name, w.entries[-1][2], time.time() - t)
        meta["tensors"] = {n: {**tens[n], "offset": moved[n]} for n in keep}
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def dspark_record(path: Path) -> dict:
    return {"section": "dspark/gguf", "bytes": path.stat().st_size, "architecture": "dflash"}


def add_dspark(a) -> None:
    """--dspark with --into: the drafter joins a pack that exists, whose other sections stay where and as they are."""
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    if a.roll_back:
        try:
            undo_append(str(pack), a.undo_dir)
        except (ValueError, OSError) as e:
            die(str(e))
        print(f"done: {pack} is back to {pack.stat().st_size} bytes")
        return
    dspark = Path(a.dspark)
    check_dspark(dspark)
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "deepseek41":
        die(f"{pack} is no deepseek41 pack")
    meta["dspark"] = dspark_record(dspark)
    meta["sources"].append(source_record(dspark))
    try:
        append_section(str(pack), "dspark/gguf", str(dspark), json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    m = ModelFile(str(pack))
    if not m.verify("dspark/gguf") or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")


def json_safe(v):
    """GGUF metadata as JSON: non-finite floats become strings, which JSON cannot carry."""
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    if isinstance(v, list):
        return [json_safe(x) for x in v]
    return v


def load_vision_helper():
    import pack_vision
    return pack_vision.vision_sections


def export_tokenizer(first_gguf: Path, out_dir: Path) -> list[Path]:
    """The tokenizer files (tools/tokenizer.py) of the model's first shard, written under `out_dir`/tokenizer."""
    import tokenizer
    tokenizer.extract(first_gguf, out_dir)
    return sorted(p for p in (out_dir / "tokenizer").iterdir() if p.is_file())


def source_architecture(first_gguf: Path) -> str | None:
    """`general.architecture` from the first shard's header."""
    from gguf_reader import GGUFFile
    return GGUFFile(first_gguf).metadata.get("general.architecture")


def source_tensors(model: S.SourceModel, own_sections=()):
    """(kv, [(name, shard path, absolute offset, size, TensorInfo)]) over every shard, expert tensors and the tensors
    that get a section of their own (`own_sections`) excluded."""
    kv, tensors = {}, []
    for p, g in zip(model.paths, model.files):
        for k, v in g.metadata.items():
            kv.setdefault(k, json_safe(v))
    for name, (g, t, p) in model.where.items():
        if S.is_expert(name) or name in own_sections:
            continue
        a, n = g.data_start + t.offset, t.expected_bytes()
        tensors.append((name, p, a, n, t))
    order = {p: i for i, p in enumerate(model.paths)}
    tensors.sort(key=lambda x: (order[x[1]], x[2]))      # sequential reads per shard
    return kv, tensors


# ------------------------------------------------------------------ the conversion
class DryWriter:
    """ModelWriter's interface without writing: sections get the offsets and sizes a real build would give them."""

    def __init__(self):
        self.pos = 64 << 10
        self.entries: list[tuple[str, int, int, bytes]] = []

    def _start(self, name):
        if any(e[0] == name for e in self.entries):
            raise ValueError(f"duplicate section: {name}")
        self.pos = (self.pos + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN
        return self.pos

    def add_size(self, name, size):
        off = self._start(name)
        self.pos = off + size
        self.entries.append((name, off, size, b""))
        return size

    def add_bytes(self, name, data):
        self.add_size(name, len(data))

    def add_file(self, name, src, offset=0, size=None):
        self.add_size(name, os.path.getsize(src) - offset if size is None else size)

    def add_chunks(self, name, chunks):
        return self.add_size(name, sum(len(b) for b in chunks))

    def add_parts(self, name, parts, align=TENSOR_ALIGN):
        pos, offsets = 0, []
        for part in parts:
            pos += (-pos) % align
            offsets.append(pos)
            pos += len(part) if isinstance(part, (bytes, bytearray)) else part.size if isinstance(part, Stream) else part[2]
        self.add_size(name, pos)
        return offsets

    def close(self):
        pass


class Job:
    def __init__(self, writer: ModelWriter):
        self.w = writer
        self.rows: list[tuple[str, int]] = []
        self.t0 = time.time()
        self.dry = isinstance(writer, DryWriter)
        self.index: dict[str, bytes] = {}        # a dry run's dense indexes: the hc8 section's size comes from them

    def _report(self, name, nbytes, secs):
        mbs = nbytes / (1 << 20) / secs if secs > 0 else float("inf")
        print(f"  {name:<44} {nbytes / (1 << 30):9.3f} GiB {mbs:9.0f} MB/s", flush=True)
        self.rows.append((name, nbytes))

    def bytes(self, name, data: bytes):
        t = time.time()
        self.w.add_bytes(name, data)
        if self.dry and name in ("dense.index", "mtp/dense.index"):
            self.index[name] = data
        self._report(name, len(data), time.time() - t)

    def file(self, name, src, offset=0, size=None):
        t = time.time()
        self.w.add_file(name, str(src), offset, size)
        if self.dry and name in ("dense.index", "mtp/dense.index"):
            with open(src, "rb") as f:
                f.seek(offset)
                self.index[name] = f.read() if size is None else f.read(size)
        self._report(name, self.w.entries[-1][2], time.time() - t)

    def chunks(self, name, chunks, size=None):
        t = time.time()
        n = self.w.add_size(name, size) if size is not None and self.dry else self.w.add_chunks(name, chunks)
        self._report(name, n, time.time() - t)

    def hc8(self):
        """The `hc8` section, from the `dense` and `mtp/dense` sections already written."""
        t = time.time()
        if self.dry:
            try:
                n = self.w.add_size("hc8", H.size(self.index["dense.index"], self.index.get("mtp/dense.index")))
            except H.Hc8Error as e:
                raise S.ConvertError(f"hc8: {e}")
            self._report("hc8", n, time.time() - t)
            return
        self.w.f.flush()
        at = {e[0]: (e[1], e[2]) for e in self.w.entries}
        with open(self.w.path, "rb") as f:
            def read(name, off, size):
                f.seek(at[name][0] + off)
                return f.read(size)
            whole = lambda n: read(n, 0, at[n][1]) if n in at else None
            try:
                data = H.section(read, whole("dense.index"), whole("mtp/dense.index"))
            except H.Hc8Error as e:
                raise S.ConvertError(f"hc8: {e}")
        self.w.add_bytes("hc8", data)
        self._report("hc8", len(data), time.time() - t)


def source_paths(given) -> list[Path]:
    paths = [Path(p) for p in given]
    for p in paths:
        if not p.is_file():
            die(f"missing input: {p}")
    return S.expand_shards(paths[0]) if len(paths) == 1 else paths


def mtp_lost_matrices(base: ModelFile, base_meta: dict) -> list[str]:
    """The MTP layer's hyper-connection matrices BASE holds only in hc_fp8 (a --one-copy pack strips them from mtp/dense),
    which --sections-from does not copy: without them the MTP layer cannot run."""
    fp8 = (base_meta.get("hc_fp8") or {}).get("tensors") or {}
    if not fp8 or "mtp/dense.index" not in base.sections:
        return []
    have = {"mtp." + n for n in H._dense_rows(base.read("mtp/dense.index").decode("utf-8"))}
    return sorted(n for n in fp8 if n.startswith("mtp.") and n not in have)


def mtp_lost_note(pack) -> str:
    """The note printed when mtp_lost_matrices is not empty."""
    return (f"note: {pack}'s MTP layer keeps its hyper-connection matrices only in hc_fp8 (a --one-copy pack), which is "
            "not copied: left out; mtp/draft_vocab is copied")


def mtp_from_checkpoint(d: str, arch, kv: dict, mtp_gguf):
    """--mtp-checkpoint DIR: the draft layer from DIR's mtp.* tensors (checkpoint.CheckpointMtp), every tensor in mtp/dense
    as a --checkpoint build writes it before --one-copy; refused unless the GGUF's model has DIR's widths."""
    import checkpoint as C
    if not arch.side_sections or mtp_gguf is not None:
        raise S.ConvertError(f"{arch.name} packs take no draft layer from --mtp-checkpoint")
    m = C.CheckpointMtp(C.Checkpoint(d))
    p = str(kv.get("general.architecture")) + "."
    want = {"hidden_size": kv.get(p + "embedding_length"), "num_experts": kv.get(p + "expert_count"),
            "moe_intermediate_size": kv.get(p + "expert_feed_forward_length")}
    have = {"hidden_size": m.h, "num_experts": m.ne, "moe_intermediate_size": m.ff}
    if any(want[k] is not None and int(want[k]) != have[k] for k in want):
        raise S.ConvertError(f"{d}: its draft layer is {have}, the GGUF's model {want}")
    return m


def same_tokens(a, b) -> bool:
    """Two token lists of one vocabulary: equal, except that an unused id may be `[PADn]` in one (llama.cpp's name) and
    `<|reserved_token_n|>` in the other (tiktoken_tokenizer.py's, as in a pack built from the Qwen4 checkpoint)."""
    if a is None or b is None or len(a) != len(b):
        return a == b
    return all(x == y or {x, y} == {f"[PAD{i}]", TT.reserved_name(i)} for i, (x, y) in enumerate(zip(a, b)))


def convert(a) -> None:
    out = Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = None
    dry = getattr(a, "dry_run", False)
    try:
        paths = source_paths(a.gguf)
    except S.ConvertError as e:
        die(str(e))
    arch = A.for_architecture(source_architecture(paths[0]))
    if not arch.side_sections:
        given = [o for o, v in (("--mmproj", a.mmproj and not arch.mmproj_only), ("--mtp-source", a.mtp_source), ("--mtp-dense", a.mtp_dense),
                                ("--draft-vocab", a.draft_vocab))
                 if v]
        if given:
            die(f"{arch.name} packs have no MTP drafter or hc8 sections; drop {', '.join(given)}")
    hf_dir = Path(a.hf_dir) if getattr(a, "hf_dir", None) else None
    if arch.needs_hf_dir != (hf_dir is not None):
        die(f"{arch.name} packs {'need' if arch.needs_hf_dir else 'take no'} --hf-dir")
    dspark = Path(a.dspark) if getattr(a, "dspark", None) else None
    if dspark is not None:
        if not arch.dspark_ok:
            die(f"{arch.name} packs take no --dspark drafter")
        check_dspark(dspark)
    vision = arch.side_sections and not a.no_vision
    if arch.mmproj_only and a.mmproj and not a.no_vision:
        vision = True
        with open(a.mmproj, "rb") as f:
            head = f.read(1 << 20)
        if head[:4] != b"GGUF" or arch.projector_type.encode() not in head:
            die(f"{a.mmproj} is not a {arch.projector_type} projector GGUF")
    if a.sections_from:
        base = ModelFile(a.sections_from) if Path(a.sections_from).is_file() else die(f"missing input: {a.sections_from}")
        if a.mtp_source or a.mtp_dense or a.draft_vocab or a.mmproj or a.no_vision or getattr(a, "dspark", None):
            die("--sections-from supplies the drafter and vision sections; do not combine it with "
                "--mtp-source, --mtp-dense, --draft-vocab, --mmproj, --dspark or --no-vision")
        base_meta = json.loads(base.read("meta"))
    mmproj = Path(a.mmproj) if a.mmproj else None
    side = [Path(x) for x in (a.draft_vocab, a.mtp_dense) if x]
    if vision and base is None:
        side.append(mmproj if mmproj else Path("<--mmproj>"))
    for p in side:
        if not p.is_file():
            die(f"missing input: {p}")
    if a.draft_vocab and not a.mtp_source:
        die("--draft-vocab needs --mtp-source")
    if a.mtp_dense and not a.mtp_source:
        die("--mtp-dense needs --mtp-source")

    err = None
    try:
        print("reading the source GGUFs ...", flush=True)
        model = S.SourceModel(paths, frozenset(arch.own_sections) if base is not None else frozenset(),
                              size_of=lambda name, t: arch.own_section_bytes(name, t))
        arch.split_source(model, {k: v for g in model.files for k, v in g.metadata.items()})
        kv, tensors = source_tensors(model, arch.own_sections)
        own = {n: model.where[n][1] for n in arch.own_sections if n in model.where}
        if not arch.side_sections:
            arch.check(kv, own)
        arch.check_tensors({n: t for n, _, _, _, t in tensors})
        for k, v in arch.sampling_kv.items():
            kv.setdefault(k, v)
        hf_meta = arch.hf_meta(hf_dir) if hf_dir else {}
        mtp_ids = arch.mtp_layers(kv)
        in_mtp = lambda n: (m := re.match(r"blk\.(\d+)\.", n)) is not None and int(m.group(1)) in mtp_ids
        mtp_gguf = None
        if mtp_ids:
            # the drafter's layers come from the GGUF itself: its own dense pool and experts, the main sections without them
            # the drafter's float tensors move to mtp/dense; its quantized ones stay where every other quantized
            # tensor is served from, the `gguf` section, and are listed as kind-0 rows of mtp/dense.index
            tensors = [x for x in tensors if not in_mtp(x[0]) or x[4].type_name not in S.FLOAT]
            dense = S.Dense(model, a.compat_bf16, arch, only=lambda n: not in_mtp(n))
            experts = S.Experts(model, [l for l in range(min(mtp_ids)) if f"blk.{l}.ffn_gate_exps.weight" in model.where])
            mtp_gguf = (S.Dense(model, a.compat_bf16, arch, only=in_mtp), S.Experts(model, mtp_ids))
        else:
            dense = S.Dense(model, a.compat_bf16, arch)
            # a dense model (no routed experts, qwen4exp's n_expert 0) has no experts section
            experts = S.Experts(model) if any(n.endswith("_exps.weight") for n in model.where) else None
        mtp = S.Mtp(a.mtp_source, a.mtp_dense) if a.mtp_source else None
        n_vocab = len(kv.get("tokenizer.ggml.tokens") or []) or None
        draft_vocab = S.draft_vocab_bytes(a.draft_vocab, n_vocab) if a.draft_vocab else None
        if base is not None:
            if not same_tokens(base_meta.get("gguf_kv", {}).get("tokenizer.ggml.tokens"), kv.get("tokenizer.ggml.tokens")):
                die(f"{a.sections_from}'s vocabulary differs from the GGUF's; its drafter and vision sections would not fit")
        ck_mtp = mtp_from_checkpoint(a.mtp_checkpoint, arch, kv, mtp_gguf) if getattr(a, "mtp_checkpoint", None) else None
    except S.ConvertError as e:
        err = str(e)
    if err is not None:
        # Drop every view of the source files so they are unmapped (and deletable) before the process exits.
        model = dense = experts = mtp = ck_mtp = None
        gc.collect()
        die(err)

    vision_extra = []
    if vision and base is None and not arch.mmproj_only:
        fn = load_vision_helper()
        if fn is None:
            print("note: pack_vision.py (vision_sections) not found; only vision/mmproj is written")
        else:
            vision_extra = list(fn(str(mmproj), [str(p) for p in model.paths]))

    if out.parent and not out.parent.exists():
        die(f"{out.parent} does not exist")
    partial, w = (None, DryWriter()) if dry else S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            print("planning sections:" if dry else "writing sections:", flush=True)
            for p in export_tokenizer(model.paths[0], Path(tmp)):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            if experts is not None:
                job.chunks("experts", experts.chunks(), experts.total)
                job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            offs = w.add_parts("gguf", [(src, off, size) for _, src, off, size, _ in tensors], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tensor_offsets = dict(zip((x[0] for x in tensors), offs))
            own_entries = {}
            copied = []
            for name, section in arch.own_sections.items():
                t = own[name]
                if name in model.short:   # its shard stops after the header: the same tensor's section in the base
                    size = arch.own_section_bytes(name, t)
                    bt = base_meta.get("tensors", {}).get(name, {})
                    if (bt.get("section"), bt.get("type_id"), bt.get("shape"), bt.get("bytes")) != \
                            (section, t.type_id, [int(d) for d in t.shape], size) or section not in base.sections:
                        die(f"{name}: its shard holds only the header, and {a.sections_from} has no section of that tensor")
                    off, _ = base.section(section)
                    job.file(section, a.sections_from, off, size)
                    if not dry and w.entries[-1][3] != base.sections[section][2]:
                        die(f"section {section}: the copy's SHA-256 differs from {a.sections_from}'s")
                    copied.append(section)
                else:
                    src, off, _ = model.abs_range(name)
                    size = arch.own_section_bytes(name, t)
                    # Bound the copy by the nearest tensor that starts after it in the shard (the directory lists
                    # tensors in name order, not offset order); the last tensor is bounded by the end of the file
                    # (its own directory offset is all the shard tells us of it).
                    g = model.where[name][0]
                    after = [x.offset for x in g.tensors if x.offset > t.offset]
                    if after:
                        limit = g.data_start + min(after) - off
                        if size > limit:
                            die(f"{name}: its shard holds {limit} bytes from its offset before the next tensor, "
                                f"the section needs {size}")
                    else:
                        avail = Path(src).stat().st_size - off
                        if size > avail:
                            die(f"{name}: its shard holds {avail} bytes from its offset, the section needs {size}")
                    job.file(section, src, off, size)
                own_entries[name] = {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.shape],
                                     "bytes": size, "offset": 0, "section": section}
            mtp_lost = mtp_lost_matrices(base, base_meta) if base is not None and mtp_gguf is None and ck_mtp is None else []
            if base is not None:
                prefixes = ("vision/", "dspark/") if mtp_gguf is not None else ("mtp/", "vision/", "dspark/")
                if mtp_lost:
                    print(mtp_lost_note(a.sections_from), flush=True)
                for name in base.names():
                    if (mtp_lost or ck_mtp is not None) and name in MTP_LAYER_SECTIONS:
                        continue
                    # the block drafters (hy4flash's DFly 2, qwen4exp's DFlash 2) read the model's own hidden states and
                    # tokens, so a pack of the same model takes them as they are
                    if name != "vision/text_vocab" and (name in ("dfly", "dflash2") or name.startswith(prefixes)):
                        off, size = base.section(name)
                        job.file(name, a.sections_from, off, size)
                        if not dry and w.entries[-1][3] != base.sections[name][2]:
                            die(f"section {name}: the copy's SHA-256 differs from {a.sections_from}'s")
                        copied.append(name)
                if "vision/text_vocab" in base.sections:
                    import pack_vision
                    for p in model.paths:
                        data = pack_vision.vocab_only_gguf(str(p))
                        if data is not None:
                            job.bytes("vision/text_vocab", data)
                            break
                    else:
                        die("none of the source GGUF files carries the tokenizer metadata the vision sidecar needs")
            if mtp_gguf is not None:
                m_dense, m_experts = mtp_gguf
                job.chunks("mtp/dense", m_dense.chunks())
                job.bytes("mtp/dense.index", m_dense.index_text())
                job.chunks("mtp/experts", m_experts.chunks(), m_experts.total)
                job.bytes("mtp/experts.layout", m_experts.layout_text())
            if mtp is not None:
                job.chunks("mtp/dense", mtp.dense_chunks())
                job.bytes("mtp/dense.index", mtp.dense_index())
                if dry:
                    job.chunks("mtp/experts", iter(()), mtp.expert_bytes)
                else:
                    import multiprocessing
                    workers = max(1, min(getattr(a, "workers", 16), S.MTP_NE))
                    if workers > 1:
                        with multiprocessing.Pool(workers) as pool:
                            job.chunks("mtp/experts", mtp.expert_chunks(pool), mtp.expert_bytes)
                    else:
                        job.chunks("mtp/experts", mtp.expert_chunks(), mtp.expert_bytes)
                if draft_vocab is not None:
                    job.bytes("mtp/draft_vocab", draft_vocab)
            if ck_mtp is not None:
                job.bytes("mtp/dense", b"".join(ck_mtp.dense_chunks()))
                job.bytes("mtp/dense.index", ck_mtp.dense_index())
                if dry:
                    job.chunks("mtp/experts", iter(()), ck_mtp.expert_bytes)
                else:
                    import multiprocessing
                    with multiprocessing.Pool(max(1, min(getattr(a, "workers", 16), ck_mtp.ne))) as pool:
                        job.chunks("mtp/experts", ck_mtp.expert_chunks(pool), ck_mtp.expert_bytes)
            if arch.side_sections:
                job.hc8()
            written = {e[0] for e in w.entries}
            if vision and base is None:
                job.file("vision/mmproj", mmproj)
                for name, data, src, off, size in vision_extra:
                    if name in written or name == "vision/mmproj":
                        print(f"note: vision section {name} already written, skipped")
                        continue
                    if data is not None:
                        job.bytes(name, data)
                    else:
                        job.file(name, src, off, size)
            if dspark is not None:
                job.file("dspark/gguf", dspark)

            sources = [source_record(p) for p in model.paths + ([mmproj] if vision and base is None else []) + ([dspark] if dspark else [])]
            meta = {
                "format": "basalt", "version": 2, "name": a.name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": kv,
                "tensors": {**{n: {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.shape],
                                   "bytes": nb, "offset": tensor_offsets[n]}
                               for n, _, _, nb, t in tensors}, **own_entries},
                "conversions": {"compat_bf16": a.compat_bf16, "tensors": dense.records},
                "license": arch.license(kv),
                **arch.meta_extra(kv, {n: t for n, _, _, _, t in tensors}, own),
                "mtp": base_meta.get("mtp") if base is not None else None if mtp is None else {"source_sha256": mtp.source_sha256(),
                                                  "expert_format": "q2_0", "draft_vocab": draft_vocab is not None,
                                                  "dense": ({"tuning": "self_distilled", "sha256": mtp.tuned_sha256}
                                                            if mtp.tuned else {"tuning": None})},
                "vision": base_meta.get("vision") if base is not None else None if not vision else {"mmproj": "vision/mmproj", "mmproj_bytes": mmproj.stat().st_size,
                                                    "extra": [v[0] for v in vision_extra]},
                **({"dspark": dspark_record(dspark)} if dspark else {}),
                **({"dspark": base_meta["dspark"]} if base is not None and "dspark" in base_meta else {}),
                **({"dfly2": base_meta["dfly2"]} if base is not None and "dfly2" in base_meta else {}),
                **({"dflash2": base_meta["dflash2"]} if base is not None and "dflash2" in base_meta else {}),
            }
            if mtp_lost:
                meta["mtp"] = None   # the MTP layer was left out
            if ck_mtp is not None:
                meta["mtp"] = {"source_sha256": ck_mtp.source_sha256(), "expert_format": "q2_0",
                               "draft_vocab": "mtp/draft_vocab" in copied, "dense": {"tuning": None}, "from": "checkpoint mtp.*",
                               "checkpoint": [source_record(p) for p in sorted({ck_mtp.ck.t[n][0] for n in ck_mtp.ck.t
                                                                                if n.startswith("mtp.")})]}
            if mtp_gguf is not None:
                meta["mtp"] = {"source": "gguf", "layers": mtp_ids, "format": "as stored in the GGUF",
                               "sections": list(MTP_LAYER_SECTIONS),
                               "dense_shapes": {n: [int(d) for d in model.where[n][1].shape] for n in model.where if in_mtp(n)
                                                and not S.is_expert(n)},
                               "experts": {"layers": m_experts.layers, "gate_type_id": m_experts.layout[0][1],
                                           "down_type_id": m_experts.layout[0][2], "bytes": m_experts.total}}
            if hf_dir is not None:
                lic = meta["license"]
                meta.update(hf_meta)
                if "license" in hf_meta:
                    meta["license"] = {**lic, **hf_meta["license"]}
                meta["sources"] += [{"path": f"hf/{n}", "size": (hf_dir / n).stat().st_size,
                                     "sha256": hashlib.sha256((hf_dir / n).read_bytes()).hexdigest()}
                                    for n in ("config.json", "LICENSE")]
            if base is not None:
                meta["sections_from"] = {"path": Path(a.sections_from).name, "size": Path(a.sections_from).stat().st_size,
                                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(Path(a.sections_from)),
                                         "copied": copied, "regenerated": ["vision/text_vocab"]}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        err = str(e)
    finally:
        if not ok and not dry:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    if err is not None:
        model = dense = experts = mtp = job = None
        gc.collect()
        die(err)
    if dry:
        end = w.pos
        print(f"dry run: {'section':<28} {'offset':>16} {'bytes':>16}")
        for name, off, size, _ in w.entries:
            print(f"         {name:<28} {off:>16} {size:>16}")
        print(f"dry run: {len(w.entries)} sections, {end} bytes ({end / (1 << 30):.3f} GiB) -> {out}")
        return
    S.publish_pack(partial, out, a.force)
    total = out.stat().st_size
    print(f"done: {len(job.rows)} sections, {total / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def convert_bf16(a) -> None:
    """--nvfp4: the hy4flash release pack from the BF16 GGUF."""
    import hy4flash_bf16
    hy4flash_bf16.build(a, Job, DryWriter, fingerprint, source_record, source_tensors, export_tokenizer)


def warn_unofficial():
    msg = ("WARNING: packs converted yourself are significantly slower than the official .basalt files. "
           "Download them from https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt")
    if sys.stderr.isatty():
        msg = f"\033[1;31m{msg}\033[0m"
    print(msg, file=sys.stderr, flush=True)


# how the dense projections are quantized, for the packs' metadata
DENSE_METHODS = {"q6_k_method": "least-squares 16-value group scales, 8-bit group scales, fp16 super-scale",
                 "q8_0_method": "ggml reference rounding"}


QWEN4_DRAFT_VOCAB = HERE.parent.parent / "data" / "draft-vocab" / "qwen4-mtp.txt"


def qwen4_draft_vocab(n_vocab: int) -> bytes | None:
    """The shipped MTP draft vocabulary as int32 ids, for a checkpoint whose vocabulary it was made for; None for others."""
    text = QWEN4_DRAFT_VOCAB.read_text()
    m = re.search(r"n_vocab=(\d+)", text)
    if not m or int(m.group(1)) != n_vocab:
        print(f"no draft vocabulary: {QWEN4_DRAFT_VOCAB.name} is for {m.group(1) if m else '?'} tokens, the model has "
              f"{n_vocab}", flush=True)
        return None
    ids = [int(x) for line in text.splitlines() if not line.startswith("#") for x in line.split()]
    if not ids or min(ids) < 0 or max(ids) >= n_vocab:
        die(f"{QWEN4_DRAFT_VOCAB}: an id lies outside the vocabulary")
    return struct.pack(f"<{len(ids)}i", *ids)


def from_checkpoint(a) -> None:
    """The language model straight from an NVFP4 safetensors checkpoint (routed experts moved into Basalt's layout,
    every other tensor converted once from BF16, the n-gram table from FP8 or NVFP4, metadata and tokenizer from the
    checkpoint's files); drafter and vision are copied from BASE byte for byte."""
    import multiprocessing
    import checkpoint as C
    out = Path(a.out)
    src = Path(a.sections_from) if a.sections_from else None
    if src is not None and src.is_file() and json.loads(ModelFile(str(src)).read("meta")).get("arch") == "deepseek41":
        if a.dense_q8_0 or a.mtp_dense:
            die("a deepseek41 BASE takes no --dense-q8-0 or --mtp-dense")
        import checkpoint_deepseek41 as D
        D.build(a, Job, fingerprint, source_record)
        return
    if src is not None and src.is_file() and json.loads(ModelFile(str(src)).read("meta")).get("arch") == "glm5next":
        import checkpoint_glm5next as G
        G.build(a, Job, source_record)
        return
    if a.stream_shards:
        die("--stream-shards takes a deepseek41 BASE")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if src is not None and not src.is_file():
        die(f"missing input: {src}")
    base = ModelFile(str(src)) if src is not None else None
    base_meta = json.loads(base.read("meta")) if base is not None else {}
    q6k = not a.dense_q8_0
    try:
        ck = C.Checkpoint(a.checkpoint)
        is_dense = ck.text.get("model_type") in Q4.DENSE_TYPES      # the dense architecture: a gated MLP, no routed experts
        if is_dense and base is not None:
            die("a dense qwen4 checkpoint takes no BASE: it has no drafter or vision sections to copy")
        experts = None if is_dense else C.CheckpointExperts(ck, a.expert_stats, a.expert_device, a.expert_batch)
        mx8 = None       # --experts-mxfp8: every layer's experts rounded once from BF16 to MXFP8, in place of experts' NVFP4
        if a.experts_mxfp8:
            if experts is None:
                die("--experts-mxfp8 goes with a Qwen4 MoE checkpoint")
            import checkpoint_gemma4 as G4
            mx8 = C.ExpertsMxfp8(ck, G4.parse_layers(a.experts_mxfp8))
        head_i8 = C.HeadInt8(ck) if a.head_i8 else None
        dflash2 = None
        if a.drafter:
            import dflash2_attach as DF
            dsrc, dcfg = Path(a.drafter) / "model.safetensors", Path(a.drafter) / "config.json"
            if not dsrc.is_file() or not dcfg.is_file():
                die(f"{a.drafter}: expected model.safetensors and config.json")
        dense_src = C.CheckpointDense(ck, q6k)
        dense_i8 = C.DenseInt8(dense_src, a.dense_i8_scale) if a.dense_i8 else None
        # --dense-i8 only: the int8 copy is the only one; the projections it stands in for leave gguf
        dropped = set(dense_i8.replaced) if a.dense_i8 == "only" else set()
        # a pack made with a BASE has Flash-Next's n-gram row width; one made from the checkpoint alone has the config's
        # a Qwen4-MoE config may have no per-layer embeddings, or several layers with one n-gram table each
        ple_layers = sorted({int(m.group(1)) for k in ck.t for m in [re.match(r"model\.language_model\.layers\.(\d+)\.ple\.key_proj\.weight$", k)] if m})
        ple_dim = S.PLE_DIM if base is not None else Q4.Spec.from_text_config(ck.text).ple_head_dim
        ples = [C.ple_table(ck, ple_dim, quant=a.ple_q or "q8_0", layer=l if len(ple_layers) > 1 else None) for l in ple_layers]
        if len(ples) > 1 and base is not None:
            die("a BASE has one n-gram table")
        kv = C.model_kv(ck, 18 if q6k else 7, a.name)
        dense = S.Dense(dense_src, False)
    except (S.ConvertError, Q4.SpecError) as e:
        die(str(e))
    if base is not None:
        old = base.read("experts.layout").decode("utf-8").splitlines()
        m = re.search(r"\(n_expert (\d+)", old[0])
        n_layers = sum(1 for x in old if x.strip() and not x.startswith("#"))
        if not m or int(m.group(1)) != experts.n_expert or n_layers != experts.n_layers:
            die(f"{src} has {n_layers} layers of {m.group(1) if m else '?'} experts, the checkpoint {experts.n_layers} "
                f"of {experts.n_expert}")
        if base_meta.get("gguf_kv", {}).get("tokenizer.ggml.tokens") != kv["tokenizer.ggml.tokens"]:
            die(f"{src}'s vocabulary differs from the checkpoint's; its drafter and vision sections would not fit")
    # without a BASE the vision tower comes from the checkpoint, when it has one (--no-vision leaves it out)
    vision = base is None and "model.visual.patch_embed.proj.weight" in ck.t and not a.no_vision
    # and the drafter from its mtp.* tensors (the draft layer's sections at the model's widths)
    ck_mtp = None
    if base is None and not is_dense and any(n.startswith("mtp.") for n in ck.t):
        try:
            ck_mtp = C.CheckpointMtp(ck)
        except S.ConvertError as e:
            die(str(e))
    draft_vocab = qwen4_draft_vocab(len(kv["tokenizer.ggml.tokens"])) if ck_mtp is not None else None
    if vision:
        import checkpoint_qwen35 as Q35
        if not (ck.dir / "preprocessor_config.json").is_file():
            die(f"{ck.dir} has a vision tower and no preprocessor_config.json (its image mean and std); --no-vision leaves the tower out")
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool, contextlib.ExitStack() as stack:
            import tokenizer
            tokenizer.extract_metadata(kv, Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            if mx8 is not None:
                t0 = time.time()
                w.add_parts("experts", list(mx8.parts(pool)), 16)
                if w.entries[-1][2] != mx8.total:
                    die(f"the experts section is {w.entries[-1][2]} bytes, its layout {mx8.total}")
                job._report("experts", w.entries[-1][2], time.time() - t0)
                job.bytes("experts.layout", mx8.layout_text())
            elif experts is not None:
                job.chunks("experts", experts.chunks(pool))
                job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts = []
            for n, info in dense_src.tensors.items():
                if n in dropped:
                    continue
                if info.type_name in ("Q8_0", "Q6_K"):
                    parts.append(Stream(info.expected_bytes(), dense_src.chunks(n, pool)))
                else:
                    parts.append(dense_src.bytes(n).tobytes())
            for ple in ples:
                parts.append(Stream(ple.nbytes, ple.chunks(pool)))
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            if dense_i8 is not None:
                job.chunks(dense_i8.SECTION, dense_i8.chunks(pool), dense_i8.total)
            ple_names = ["per_layer_token_embd.weight"] + [f"per_layer_token_embd.{k}.weight" for k in range(1, len(ples))]
            names = [n for n in dense_src.tensors if n not in dropped] + ple_names[:len(ples)]
            tensor_offsets = dict(zip(names, offs))
            tuned_sha = None
            for name in (base.names() if base is not None else ()):
                if name.startswith(("mtp/", "vision/")):
                    off, size = base.section(name)
                    if name == "mtp/dense" and a.mtp_dense:
                        tuned = Path(a.mtp_dense)
                        if tuned.stat().st_size != size:
                            die(f"{tuned}: {tuned.stat().st_size} bytes, {src}'s mtp/dense is {size}")
                        h = hashlib.sha256()
                        with open(tuned, "rb") as f:
                            for b in iter(lambda: f.read(1 << 24), b""):
                                h.update(b)
                        tuned_sha = h.hexdigest()
                        job.file(name, tuned)
                        continue
                    job.file(name, src, off, size)
            if ck_mtp is not None:
                job.chunks("mtp/dense", ck_mtp.dense_chunks())
                job.bytes("mtp/dense.index", ck_mtp.dense_index())
                job.chunks("mtp/experts", ck_mtp.expert_chunks(pool), ck_mtp.expert_bytes)
                if draft_vocab is not None:
                    job.bytes("mtp/draft_vocab", draft_vocab)
            if vision:   # no BASE: the vision tower from the checkpoint, as the clip GGUF the encoder reads
                mp, tv = Path(tmp) / "mmproj.gguf", Path(tmp) / "text_vocab.gguf"
                Q35.mmproj(ck, mp, a.name or ck.dir.name)
                # (the n-gram hash constants are 64-bit: the vocabulary sidecar has no use for them)
                Q35.text_vocab({k: v for k, v in kv.items() if not k.startswith("qwen4exp.ple.")}, tv)
                job.file("vision/mmproj", mp)
                job.file("vision/text_vocab", tv)
                vision_meta = {"mmproj": "vision/mmproj", "mmproj_bytes": mp.stat().st_size, "extra": ["vision/text_vocab"],
                               "from": "checkpoint model.visual.* (projector qwen3vl_merger)"}
            job.hc8()
            if head_i8 is not None:
                job.chunks(head_i8.SECTION, head_i8.chunks(pool), head_i8.total)
            if a.drafter:
                kvd = kv
                dflash2 = DF.dflash2_record(dsrc, json.loads(dcfg.read_text()), int(kvd["qwen4exp.embedding_length"]),
                                            len(kvd["tokenizer.ggml.tokens"]), int(kvd["qwen4exp.block_count"]))
                dtmp = stack.enter_context(DF.staged_file(out.parent, ".dflash2-"))
                DF.write_section(dsrc, dflash2["tensors"], dtmp)
                dflash2["bytes"] = dtmp.tell()
                dtmp.close()   # the job reads it by name
                job.file("dflash2", Path(dtmp.name), 0, dflash2["bytes"])
            for name, _, _, digest in w.entries:
                if base is not None and name in base.sections and name.startswith(("mtp/", "vision/")) \
                        and not (name == "mtp/dense" and a.mtp_dense) \
                        and digest != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            tens = {n: {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.ne],
                        "bytes": t.expected_bytes(), "offset": tensor_offsets[n]} for n, t in dense_src.tensors.items()
                    if n not in dropped}
            for pn, ple in zip(ple_names, ples):
                tens[pn] = {"type": ple.type_name, "type_id": ple.type_id, "shape": [ple.dim, ple.rows],
                            "bytes": ple.nbytes, "offset": tensor_offsets[pn]}
            ck_files = sorted(set(ck.shards) | {p for ple in ples for p in ple.paths})
            meta = {
                "format": "basalt", "version": 2, "name": a.name or base_meta.get("name") or ck.dir.name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck_files],
                "gguf_kv": kv,
                "tensors": tens,
                "conversions": {"compat_bf16": False,
                                "tensors": [{"name": pn, **ple.conversion} for pn, ple in zip(ple_names, ples)]},
                "license": model_license(kv),
            }
            for k in ("mtp", "vision"):
                meta[k] = base_meta.get(k)
            if dense_i8 is not None:
                meta["dense_i8"] = dense_i8.record(a.dense_i8 == "only")
            if vision:
                meta["vision"] = vision_meta
            if head_i8 is not None:
                meta["head_i8"] = head_i8.record()
            if dflash2 is not None:
                meta["dflash2"] = dflash2
                meta["sources"].append(source_record(dsrc))
            if ck_mtp is not None:
                meta["mtp"] = {"source_sha256": ck_mtp.source_sha256(), "expert_format": "q2_0",
                               "draft_vocab": draft_vocab is not None,
                               "dense": {"tuning": None}, "from": "checkpoint mtp.*"}
            if tuned_sha:
                meta["mtp"] = {**meta["mtp"], "dense": {"tuning": "self_distilled", "sha256": tuned_sha}}
            used = sorted({t.how for t in dense_src.tensors.values()})
            srcs = list(dense_src.sources.values())
            meta["checkpoint"] = {
                "dir": Path(a.checkpoint).name, "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                "experts": None if experts is None else {"format": "mxfp8", "source": "weight (BF16)", "repack": mx8.repack_text()}
                if mx8 is not None else {
                            "format": "nvfp4",
                            "source": {None: "weight (E2M1 pairs), weight_scale (UE4M3 per 16"
                                       + (", stored as CSF stream pairs and decoded bit for bit" if experts.csf else "")
                                       + "), weight_scale_2 (FP32); input_scale unused",
                                       "bf16": "weight (BF16)",
                                       "fp8": "weight (E4M3 codes), weight_scale_inv (one scale per 128 x 128 block, "
                                              "the factor the codes are multiplied by)"}[experts.source_form],
                            "repack": "codes and scales unchanged, nibbles moved into 64-value blocks"
                            if not experts.quantized else experts.repack_text(),
                            "tail": "fp32 {s_gate, s_up, s_down, 0} per expert"},
                "dense": {"projections": "Q6_K where rows are whole 256-value blocks, else Q8_0" if q6k else "Q8_0",
                          **DENSE_METHODS, "from": {f: srcs.count(f) for f in sorted(set(srcs))},
                          "transforms": {k: C.METHODS[k] for k in used}},
                "sections_from": None if base is None else {
                    "path": src.name, "size": src.stat().st_size,
                    "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src),
                    "copied": [n for n in base.names() if n.startswith(("mtp/", "vision/"))]}}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


# BASE's other forms of its own projections, head and hyper-connection matrices (--dense-i8, --head-i8, --hc-fp8): not
# the checkpoint's weights, so not in the pack
EXL3_DROPPED_SECTIONS = ("dense_i8", "head_i8", "hc_fp8")
# BASE's records of how its replaced sections were made (an NVFP4 conversion, an earlier EXL3 one, the Q8_0 -> Q6_K
# requantization of its dense tensors, the pack the sections came from) and of the sections left out; none describes an
# EXL3 pack
EXL3_DROPPED_META = ("checkpoint", "exl3", "sections_from", "dense_requant") + EXL3_DROPPED_SECTIONS


def base_shapes(base: ModelFile, base_meta: dict) -> dict:
    """Each tensor's shape wherever BASE keeps it: meta.tensors, else its dense.index row (a --one-copy pack keeps the
    projections' rows there and their bytes only in dense_i8), else hc_fp8 (where a --one-copy pack keeps the
    hyper-connection matrices). meta.tensors comes first: an index row flattens a shape to [ne0, the rest]."""
    shapes = {n: [int(d) for d in t["shape"]] for n, t in base_meta.get("tensors", {}).items()}
    if "dense.index" in base.sections:
        for n, r in H._dense_rows(base.read("dense.index").decode("utf-8")).items():
            shapes.setdefault(n, [int(r[7]), int(r[8])])
    for n, t in ((base_meta.get("hc_fp8") or {}).get("tensors") or {}).items():
        if not n.startswith("mtp."):
            shapes.setdefault(n, [int(t["cols"]), int(t["rows"])])
    return shapes


def exl3_meta(base_meta: dict) -> dict:
    """BASE's metadata less what no longer describes the pack (the replaced sections' provenance, the records of the
    sections left out)."""
    return {k: v for k, v in base_meta.items() if k not in EXL3_DROPPED_META}


def ngram_parts(ngram, base: ModelFile, base_tensors: dict, src: Path) -> tuple[list, list[str]]:
    """The n-gram table's parts of the gguf section and their tensor names, the head bias first: the checkpoint's (`ngram`),
    else BASE's own table and, when BASE has one, its head bias."""
    import exl3_checkpoint as E
    if ngram is not None:
        return [ngram.bias, ngram.part()], [E.NGRAM_BIAS_NAME, E.NGRAM_NAME]
    names = [n for n in (E.NGRAM_BIAS_NAME, E.NGRAM_NAME) if n in base_tensors]
    gguf = base.section("gguf")[0]
    return [(str(src), gguf + int(base_tensors[n]["offset"]), int(base_tensors[n]["bytes"])) for n in names], names


def ngram_tensors(ngram, base_tensors: dict, offs: dict) -> dict:
    """The tensor entries of the n-gram parts, at the offsets `add_parts` gave them."""
    import exl3_checkpoint as E
    if ngram is None:
        return {n: {**base_tensors[n], "offset": offs[n]} for n in (E.NGRAM_BIAS_NAME, E.NGRAM_NAME) if n in base_tensors}
    return {E.NGRAM_BIAS_NAME: {"type": "F16", "type_id": 1, "shape": ngram.bias_shape, "bytes": len(ngram.bias),
                                "offset": offs[E.NGRAM_BIAS_NAME]},
            E.NGRAM_NAME: {"type": ngram.type_name, "type_id": ngram.type_id,
                           "shape": [base_tensors[E.NGRAM_NAME]["shape"][0], ngram.rows],
                           "bytes": ngram.nbytes, "offset": offs[E.NGRAM_NAME]}}


def from_exl3(a) -> None:
    """The language model from an EXL3 checkpoint: the routed experts in EXL3 form, every other tensor converted once
    to the forms the engine reads, the n-gram table's rows byte for byte when the checkpoint has its file (BASE's
    table otherwise); the GGUF metadata, tokenizer, drafter and vision are copied from BASE, but not BASE's dense_i8,
    head_i8 and hc_fp8, nor an MTP layer that cannot run without hc_fp8."""
    import multiprocessing
    import checkpoint as C
    import exl3_checkpoint as E
    out, src = Path(a.out), Path(a.sections_from)
    partial = Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if src is not None and not src.is_file():
        die(f"missing input: {src}")
    base = ModelFile(str(src)) if src is not None else None
    base_meta = json.loads(base.read("meta")) if base is not None else {}
    q6k = not a.dense_q8_0
    try:
        ck = E.Exl3Checkpoint(a.exl3)
        experts = E.Exl3Experts(ck)
        dense_src = E.Exl3Dense(ck, q6k)
        dense = S.Dense(dense_src, False)
    except S.ConvertError as e:
        die(str(e))
    old = base.read("experts.layout").decode("utf-8").splitlines()
    m = re.search(r"\(n_expert (\d+)", old[0])
    n_layers = sum(1 for x in old if x.strip() and not x.startswith("#"))
    if not m or int(m.group(1)) != experts.n_expert or n_layers != experts.n_layers:
        die(f"{src} has {n_layers} layers of {m.group(1) if m else '?'} experts, the checkpoint {experts.n_layers} "
            f"of {experts.n_expert}")
    kv = dict(base_meta.get("gguf_kv", {}))
    # BASE's tokenizer section carries its chat template; a tuned template of the same model replaces it whole, and the
    # metadata's copy with it (serve reads both, the section first)
    template = None
    if a.chat_template:
        template = Path(a.chat_template).read_text(encoding="utf-8")
        kv["tokenizer.chat_template"] = template
    arch = kv.get("general.architecture", "")
    if (kv.get(arch + ".embedding_length"), kv.get(arch + ".expert_feed_forward_length")) != (experts.h, experts.ff):
        die(f"{src}'s experts are not {experts.h} x {experts.ff}")
    base_tensors = base_meta.get("tensors", {})
    if E.NGRAM_NAME not in base_tensors:
        die(f"{src} has no {E.NGRAM_NAME}")
    try:
        E.check_config(ck, kv)           # BASE's metadata (experts per token, RoPE, ...) is what the pack will run with
        E.check_vocabulary(ck.dir, kv)   # BASE's tokenizer, drafter and vision belong to one model
    except S.ConvertError as e:
        die(f"{src}: {e}")
    # BASE's metadata describes this model only if every tensor agrees in shape
    shapes = base_shapes(base, base_meta)
    for n, t in dense_src.tensors.items():
        bt = shapes.get(n)
        if bt is None or [d for d in bt if d > 1] != [int(d) for d in t.ne if int(d) > 1]:
            die(f"{n}: the checkpoint's is {list(t.ne)}, {src}'s {bt or 'missing'}")
    extra = set(shapes) - set(dense_src.tensors) - {E.NGRAM_NAME, E.NGRAM_BIAS_NAME}
    if extra:
        die(f"{src} has tensors the checkpoint does not: " + ", ".join(sorted(extra)[:8]))
    ngram = None
    if (ck.dir / E.NGRAM_FILE).is_file() and not a.ngram_from_base:
        try:
            ngram = E.NgramTable(ck.dir / E.NGRAM_FILE, kv, int(base_tensors[E.NGRAM_NAME]["shape"][1]))
        except S.ConvertError as e:
            die(str(e))
    print(E.ngram_source(ngram, ck.dir, src.name, base_tensors[E.NGRAM_NAME]["type"], a.ngram_from_base), flush=True)
    mtp_lost = mtp_lost_matrices(base, base_meta)
    if mtp_lost:
        print(mtp_lost_note(src.name), flush=True)
    if partial.exists():
        partial.unlink()
    w = ModelWriter(str(partial))
    job = Job(w)
    replaced = ("experts", "experts.layout", "meta", "dense", "dense.index", "gguf", "hc8") + EXL3_DROPPED_SECTIONS
    if mtp_lost:
        replaced += MTP_LAYER_SECTIONS
    if template is not None:
        replaced += ("tokenizer/chat_template.jinja",)
    copied = [n for n in base.names() if n not in replaced]
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            print("writing sections:", flush=True)
            for name in base.names():
                if name == "experts":
                    job.chunks("experts", experts.chunks(pool))
                    job.bytes("experts.layout", experts.layout_text())
                elif name == "dense":
                    job.chunks("dense", dense.chunks())
                    job.bytes("dense.index", dense.index_text())
                elif name == "gguf":
                    t = time.time()
                    parts, names = [], list(dense_src.tensors)
                    for n, info in dense_src.tensors.items():
                        if info.type_name in ("Q8_0", "Q6_K"):
                            parts.append(Stream(info.expected_bytes(), dense_src.chunks(n, pool)))
                        else:
                            parts.append(dense_src.bytes(n).tobytes())
                    ngram_part, ngram_names = ngram_parts(ngram, base, base_tensors, src)
                    parts += ngram_part
                    names += ngram_names
                    offs = dict(zip(names, w.add_parts("gguf", parts, TENSOR_ALIGN)))
                    job._report("gguf", w.entries[-1][2], time.time() - t)
                elif name == "tokenizer/chat_template.jinja" and template is not None:
                    job.bytes(name, template.encode("utf-8"))
                elif name not in replaced:
                    off, size = base.section(name)
                    job.file(name, src, off, size)
            job.hc8()   # from the dense sections written above, whatever order BASE lists them in
            if w.entries[[e[0] for e in w.entries].index("experts")][2] != experts.total:
                die("the experts section is not the size its layout says")
            for name, _, _, digest in w.entries:
                if name in copied and digest != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            tensors = {n: {"type": i.type_name, "type_id": i.type_id, "shape": [int(d) for d in i.ne],
                           "bytes": i.expected_bytes(), "offset": offs[n]} for n, i in dense_src.tensors.items()}
            tensors.update(ngram_tensors(ngram, base_tensors, offs))
            kv["general.file_type"] = 18 if any(t.type_name == "Q6_K" for t in dense_src.tensors.values()) else 7
            if a.name:
                kv["general.name"] = a.name
            meta = exl3_meta(base_meta)
            if mtp_lost:
                meta["mtp"] = None   # the MTP layer was left out
            model = kv.get("general.name") or base_meta.get("name") or ck.dir.name   # BASE is a pack of the same model
            meta["name"] = a.name or f"{model} EXL3-{ck.quant.get('bits', '?')}bpw"
            meta["sources"] = [{"path": p.name, "size": p.stat().st_size,
                                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                               for p in ck.shards + ([ngram.path] if ngram is not None else [])]
            meta["gguf_kv"] = kv
            if template is not None:
                meta["chat_template"] = {"from": Path(a.chat_template).name,
                                         "sha256": hashlib.sha256(template.encode("utf-8")).hexdigest()}
            meta["tensors"] = tensors
            meta["conversions"] = {"compat_bf16": False, "tensors": []}
            meta["exl3"] = {
                "dir": Path(a.exl3).name,
                "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                "quantization_config": {k: v for k, v in ck.quant.items() if not isinstance(v, (dict, list))},
                "experts": {"format": "exl3 mul1", "source": "trellis (int16 tiles), suh, svh (fp16)",
                            "repack": "trellis words unchanged, tiles reordered output-major; vectors unchanged",
                            "bits_per_weight_gate_up/down": experts.bitrates()},
                "dense": {"from": "the EXL3 weight diag(suh) H inner H diag(svh) in double, stored once",
                          "stored <- source": dense_src.source_types(),
                          "projections": ("Q6_K where rows are whole 256-value blocks and the source has at most 6 bits per "
                                          "weight, else Q8_0") if q6k else "Q8_0",
                          **DENSE_METHODS,
                          "rounded_to_bf16": {"tensors": len(dense_src.rounded), "values": sum(dense_src.rounded.values())},
                          "transforms": {k: C.METHODS[k] for k in sorted({t.how for t in dense_src.tensors.values()})}},
                "n_gram_table": (f"{E.NGRAM_FILE}'s rows byte for byte ({ngram.k} bits per value) and head_bias"
                                 if ngram is not None else f"{src.name}'s {base_tensors[E.NGRAM_NAME]['type']} table"),
                "sections_from": {"path": src.name, "size": src.stat().st_size,
                                  "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src),
                                  "copied": copied + ["gguf_kv"]}}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    os.replace(partial, out)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def requant_dense(a) -> None:
    """BASE with its Q8_0 dense projections written as Q6_K; every other section and tensor is copied byte for byte."""
    import multiprocessing
    out, src = Path(a.out), Path(a.requant_dense_q6k)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if not src.is_file():
        die(f"missing input: {src}")
    if a.checkpoint and not Path(a.checkpoint).is_dir():
        die(f"missing input: {a.checkpoint}")
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    gguf_off, _ = base.section("gguf")
    tensors = meta["tensors"]
    gguf_tensors = {n: info for n, info in tensors.items() if info.get("section", "gguf") == "gguf"}
    try:
        plan = S.DenseQ6K(gguf_tensors, a.checkpoint)
    except S.ConvertError as e:
        die(str(e))
    if not plan.plan:
        die(f"{src} has no Q8_0 dense projection to requantize")
    order = sorted(gguf_tensors, key=lambda n: gguf_tensors[n]["offset"])
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            for name in base.names():
                if name == "meta":
                    continue
                if name != "gguf":
                    off, size = base.section(name)
                    job.file(name, src, off, size)
                    continue
                t = time.time()
                parts, sizes = [], {}
                for n in order:
                    info = tensors[n]
                    if n in plan.plan:
                        sizes[n] = plan.nbytes(info)
                        parts.append(Stream(sizes[n], plan.chunks(n, info, str(src), gguf_off, pool)))
                    else:
                        sizes[n] = info["bytes"]
                        parts.append((str(src), gguf_off + info["offset"], info["bytes"]))
                offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
                job._report("gguf", w.entries[-1][2], time.time() - t)
            new = {n: dict(tensors[n]) for n in tensors}
            for n, o in zip(order, offs):
                new[n]["offset"] = o
                if n in plan.plan:
                    new[n].update({"type": "Q6_K", "type_id": 14, "bytes": sizes[n]})
            meta["tensors"] = new
            meta["converter"] = {"tool": "tools/convert/convert.py"}
            meta["dense_requant"] = {
                "from": {"path": src.name, "size": src.stat().st_size,
                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src)},
                "to": "Q6_K", "source": "checkpoint BF16" if a.checkpoint else "pack Q8_0 values (two roundings)",
                "tensors": sorted(plan.plan), "max_bf16_to_q8_0_steps": plan.worst,
                "method": "least-squares 16-value group scales, 8-bit group scales, fp16 super-scale"}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {len(plan.plan)} tensors to Q6_K, {out.stat().st_size / (1 << 30):.3f} GiB,"
          f" max BF16-to-Q8_0 distance {plan.worst:.3f} steps -> {out}")


def checkpoint_model_type(d: Path) -> str | None:
    """The `model_type` of a checkpoint directory's config.json (None when it has none)."""
    cfg = d / "config.json"
    if not cfg.is_file():
        return None
    return json.loads(cfg.read_text(encoding="utf-8")).get("model_type")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections-from", metavar="PACK.basalt",
                    help="with --checkpoint or --gguf: the drafter and vision projector come from this .basalt; everything "
                         "else from the checkpoint or the GGUF")
    ap.add_argument("--gguf", action="append", metavar="FILE",
                    help="the model's GGUF: shard 1 of a split model (the others are found beside it), or repeat per shard")
    ap.add_argument("--mmproj", help="vision projector GGUF (required unless --no-vision)")
    ap.add_argument("--hf-dir", metavar="DIR", help="hy_v4_flash: the tencent/Hy4-flash directory (LICENSE, config.json)")
    ap.add_argument("--verify", metavar="PACK.basalt", help="read PACK back against its source --gguf and report; writes nothing")
    ap.add_argument("--dspark", metavar="FILE", help="deepseek41: the DSpark drafter GGUF, stored whole as dspark/gguf")
    ap.add_argument("--dfly", metavar="FILE", help="hy4flash: the DFly2 drafter's safetensors (model.dfly_layers.*), stored whole as dfly")
    ap.add_argument("--experts-mxfp8", metavar="LAYERS",
                    help="the layers (e.g. 0,5,10-12) whose routed experts are MXFP8, rounded once from BF16: with a gemma4 "
                         "--checkpoint (the others NVFP4), or with --splice PACK, a qwen4exp BF16 --checkpoint DIR and --out "
                         "(the others keep PACK's experts)")
    ap.add_argument("--nvfp4", action="store_true",
                    help="hy4flash: from the BF16 GGUF, the routed experts as NVFP4, projections Q8_0, the Engram table E4M3 (needs --hf-dir)")
    ap.add_argument("--dense-q6k", action="store_true", help="with --nvfp4: the attention, shared-expert and dense FFN projections as Q6_K")
    ap.add_argument("--into", metavar="PACK.basalt", help="with --dspark, --dfly, --drafter or --dmtp: add it to this pack, whose other sections stay as they are")
    ap.add_argument("--undo-dir", metavar="DIR", help="with --into: a new directory for what --roll-back restores")
    ap.add_argument("--roll-back", action="store_true", help="with --into and --undo-dir: restore the pack as it was")
    ap.add_argument("--out", help="the .basalt file to write")
    ap.add_argument("--mtp-source", metavar="DIR", help="the drafter's BF16 tensors written by tools/convert/mtp_fetch.py fetch")
    ap.add_argument("--mtp-dense", metavar="FILE", help="a tuned (self-distilled) mtp/dense section to embed (needs --mtp-source)")
    ap.add_argument("--mtp-checkpoint", metavar="DIR",
                    help="with --gguf and --sections-from: the draft layer converted from DIR's mtp.* tensors "
                         "(config.json and the shards that hold them) instead of copied from the base pack, which may then "
                         "be --one-copy; the base's mtp/draft_vocab and block drafter are still copied")
    ap.add_argument("--draft-vocab", metavar="FILE", help="int32 token ids the draft head may propose (needs --mtp-source)")
    ap.add_argument("--name")
    ap.add_argument("--compat-bf16", action="store_true",
                    help="convert small projections stored in another form to BF16 (rounds)")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--expert-stats", metavar="STATS.npz",
                    help="round each routed expert to NVFP4 against its inputs' statistics (tools/convert/"
                         "qwen4_expert_stats.py; see checkpoint.expert_stats): mean squares weigh each column's error, "
                         "and second moments, when the file has them, feed each column's error forward (GPTQ); a BF16 or "
                         "FP8 checkpoint")
    ap.add_argument("--expert-device", choices=("cpu", "cuda"), default="cpu",
                    help="where a BF16 or FP8 checkpoint's routed experts are rounded to NVFP4: cpu (the default) or "
                         "cuda (torch on the GPU, a layer at a time, --expert-batch experts at once; the same rule, its "
                         "float sums in another order, so a few near-tied codes may differ)")
    ap.add_argument("--expert-batch", type=int, default=32, metavar="N",
                    help="with --expert-device cuda: experts rounded at once (32 fits a 32 GB card for Qwen4-35B-A3B)")
    ap.add_argument("--dense-i8", choices=("both", "only"),
                    help="qwen4 --checkpoint: the dense projections also as int8 (the dense_i8 section: codes "
                         "[out][in], then one scale per row [out]; the layers' Q6_K/Q8_0 projections, the indexer's q "
                         "and k, the draft layer's Q8_0 projections, the hyper-connections' down and up matrices). "
                         "both: beside their other copies (with --into PACK --undo-dir DIR, added to a qwen4exp pack "
                         "built from the same checkpoint); only: in place of the layers' Q6_K/Q8_0 projections (the "
                         "indexer's BF16 q and k, the draft layer's Q8_0 and the hyper-connections' BF16 copies stay)")
    ap.add_argument("--head-i8", action="store_true",
                    help="with --splice PACK, --checkpoint DIR and --out: PACK plus the head_i8 section (the output head "
                         "as int8 rows, one FP32 scale per row, rounded once from DIR's BF16 lm_head)")
    ap.add_argument("--hc-fp8", action="store_true",
                    help="with --splice PACK, --checkpoint DIR and --out: PACK plus the hc_fp8 section (the "
                         "hyper-connections' down and up matrices as E4M3 codes with one BF16 scale per row, rounded "
                         "once from DIR's BF16 matrices; NInfer's fp8_row rounding)")
    ap.add_argument("--one-copy", action="store_true",
                    help="with --splice PACK and --out: PACK (qwen4exp, with its hc_fp8 section) with every tensor in one "
                         "form: the hyper-connection down and up matrices only as hc_fp8, the draft layer's int8 rows out of "
                         "dense_i8, the dense pool's tensors out of gguf, the head only as head_i8")
    ap.add_argument("--mtp", action="store_true",
                    help="with --splice PACK, --checkpoint DIR and --out: PACK (qwen4exp, --one-copy, or with its draft "
                         "layer only in mtp/* and hc8) with its draft layer converted again from DIR's mtp.* tensors "
                         "(mtp/dense, mtp/experts and the draft layer's hc_fp8 matrices or hc8 copies); DIR holds the same "
                         "tensors at the same shapes, every other section is copied byte for byte")
    ap.add_argument("--splice", metavar="PACK.basalt",
                    help="with --dense-i8 only, --checkpoint DIR and --out: PACK (built from DIR, without an int8 copy) "
                         "with the int8 copy in place of the layers' Q6_K/Q8_0 projections; the rest of gguf keeps its "
                         "tensors' bytes and every other section is copied byte for byte")
    ap.add_argument("--dense-i8-scale", choices=("fp32", "fp16"), default="fp32",
                    help="with --dense-i8: the scales' type (default fp32); the codes are rounded against the stored scale")
    ap.add_argument("--ple-q", choices=("iq4_nl", "q8_0"),
                    help="the PLE n-gram table's rows: iq4_nl (90 B/row, what the engine calls the model's own format "
                         "and 24 GiB smaller) or q8_0 (170 B/row, the default; the FP8 source is re-rounded either way); "
                         "with --splice PACK, --checkpoint DIR and --out: PACK with its table rounded again from DIR")
    ap.add_argument("--requant-dense-q6k", metavar="PACK.basalt",
                    help="copy PACK with its Q8_0 dense projections requantized to Q6_K")
    ap.add_argument("--checkpoint", metavar="DIR",
                    help="an NVFP4, FP4-Local, or ERNIE-5.5 safetensors checkpoint: with --sections-from, the language model is read from it; "
                         "with --requant-dense-q6k, the BF16 projections; alone, a whole qwen35, inkling2, or ernie55 pack")
    ap.add_argument("--dense-q8-0", action="store_true",
                    help="with --sections-from and --checkpoint or --exl3: Q8_0 projections instead of Q6_K")
    ap.add_argument("--stream-shards", action="store_true",
                    help="with --checkpoint and a deepseek41 --sections-from: shards arrive in file order and are deleted once used")
    ap.add_argument("--exl3", metavar="DIR",
                    help="an EXL3 checkpoint: with --sections-from, the language model is read from it")
    ap.add_argument("--chat-template", metavar="FILE",
                    help="with --exl3: FILE becomes the pack's chat template instead of --sections-from's")
    ap.add_argument("--ngram-from-base", action="store_true",
                    help="with --exl3: the n-gram table is BASE's even when DIR holds ngram_embedding.safetensors")
    ap.add_argument("--workers", type=int, default=16, help="with --checkpoint or --exl3: converter processes")
    ap.add_argument("--drafter", metavar="DIR", help="with a qwen35 --checkpoint: a DFlash 2 block drafter (z-lab's "
                    "DFlash2DraftModel safetensors and config.json) added as dflash.* tensors; with a gemma4 "
                    "--checkpoint: Google's assistant drafter added as assistant.* tensors; with --into a qwen4exp pack: "
                    "a DFlash 2 block drafter as the dflash2 section (its projections rounded to Q8_0); with --splice PACK and --out: "
                         "that section in place of PACK's")
    ap.add_argument("--dmtp", metavar="DIR", help="with --into a qwen4exp pack: the DMTP block drafter (a DFlash2DraftModel over hyper-connections with the T1 conditioner: model.safetensors and config.json) stored whole as dmtp; the pack's model must be one a published draft exists for")
    ap.add_argument("--dflash2", metavar="DIR", help="with an inkling2 --checkpoint: a DFlash 2 block drafter "
                    "(DFlash2DraftModel safetensors and config.json) embedded as dflash2.* tensors in place of dspark.*")
    ap.add_argument("--trunk", choices=("q8", "bf16"),
                    help="with an inkling2 --checkpoint: store the fused attention projections (q, k, v, output, gate, "
                         "rel, sink) as BF16 instead of Q8_0, so the pack carries the trunk losslessly; decode then "
                         "reads twice the trunk bytes")
    ap.add_argument("--head", choices=("fp8", "nvfp4"),
                    help="with a qwen35 --checkpoint whose head is BF16: round it to FP8 rows with a scale per row "
                         "(default) or to NVFP4")
    ap.add_argument("--mlp-nvfp4", action="store_true",
                    help="with a gemma4 --checkpoint: the MLP's projections as NVFP4 (the attention's stay FP8)")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --gguf: print every section's offset and size and write nothing")
    a = ap.parse_args()
    if a.mtp_checkpoint and not (a.gguf and a.sections_from) or a.mtp_checkpoint and (a.verify or a.checkpoint or a.exl3 or a.into):
        ap.error("--mtp-checkpoint goes with --gguf and --sections-from")
    if a.mtp_checkpoint and not Path(a.mtp_checkpoint).is_dir():
        ap.error(f"missing input: {a.mtp_checkpoint}")
    if a.ngram_from_base and not a.exl3:
        ap.error("--ngram-from-base needs --exl3")
    if a.exl3 and (a.verify or a.dspark or a.dfly or a.dmtp or a.into or a.undo_dir or a.roll_back or a.requant_dense_q6k
                   or a.experts_mxfp8 or a.mlp_nvfp4 or a.dense_q6k):
        ap.error("--exl3 takes --sections-from, --out, --dense-q8-0, --chat-template, --ngram-from-base, --name, "
                         "--workers and --force, and no other operation")
    if a.chat_template and not a.exl3:
        ap.error("--chat-template goes with --exl3; a --checkpoint pack takes the checkpoint's own chat_template.jinja")
    if a.mlp_nvfp4 and (not a.checkpoint or a.sections_from or a.requant_dense_q6k):
        ap.error("--mlp-nvfp4 goes with a gemma4 --checkpoint")
    if a.experts_mxfp8 and (not a.checkpoint or a.sections_from):
        ap.error("--experts-mxfp8 goes with a --checkpoint (gemma4 or Qwen4 MoE) and no --sections-from, or with --splice and a qwen4exp --checkpoint")
    a.trunk_bf16 = (a.trunk == "bf16")
    if a.mtp:
        if not a.splice or not a.checkpoint or not a.out or a.one_copy or a.ple_q or a.head_i8 or a.hc_fp8 or a.drafter \
                or a.dense_i8 or a.into or a.undo_dir or a.roll_back or a.dspark or a.dfly or a.gguf or a.sections_from:
            ap.error("--mtp takes --splice, --checkpoint and --out")
        splice_mtp(a)
        return
    if a.splice and a.one_copy:
        if a.head_i8 or a.drafter or a.hc_fp8 or a.dense_i8 or a.checkpoint or not a.out or a.into or a.undo_dir \
                or a.roll_back or a.dspark or a.dfly or a.gguf or a.sections_from:
            ap.error("--one-copy takes --splice and --out")
        splice_one_copy(a)
        return
    if a.splice and a.experts_mxfp8:
        if a.head_i8 or a.drafter or a.hc_fp8 or a.dense_i8 or a.one_copy or a.ple_q or not a.out or a.into \
                or a.undo_dir or a.roll_back or a.dspark or a.dfly or a.gguf:
            ap.error("--splice with --experts-mxfp8 takes --checkpoint and --out")
        splice_experts_mxfp8(a)
        return
    if a.splice and a.ple_q:
        if a.head_i8 or a.drafter or a.hc_fp8 or a.dense_i8 or a.one_copy or not a.checkpoint or not a.out or a.into \
                or a.undo_dir or a.roll_back or a.dspark or a.dfly or a.gguf or a.sections_from:
            ap.error("--splice with --ple-q takes --checkpoint and --out")
        splice_ple(a)
        return
    if a.splice and (a.head_i8 or a.drafter or a.hc_fp8):
        if a.dense_i8 or ((a.head_i8 or a.hc_fp8) and not a.checkpoint) or not a.out or a.into or a.undo_dir or a.roll_back \
                or a.dspark or a.dfly or a.gguf or a.sections_from:
            ap.error("--splice with --head-i8 or --hc-fp8 (and --checkpoint) or --drafter takes --out")
        splice_head_i8(a)
        return
    if a.splice:
        if a.dense_i8 != "only" or not a.checkpoint or not a.out or a.into or a.undo_dir or a.roll_back or a.dspark \
                or a.dfly or a.drafter or a.gguf or a.sections_from:
            ap.error("--splice takes --dense-i8 only, --checkpoint and --out")
        splice_dense_i8(a)
        return
    if a.into and a.dense_i8:
        if a.dense_i8 != "both" or not a.undo_dir or not a.checkpoint or a.roll_back or a.dspark or a.dfly \
                or a.drafter or a.out or a.gguf or a.sections_from:
            ap.error("--dense-i8 with --into takes both, --checkpoint and --undo-dir")
        add_dense_i8(a)
        return
    if a.into or a.roll_back or a.undo_dir:
        if not a.into or not a.undo_dir or bool(a.dspark) + bool(a.dfly) + bool(a.drafter) + bool(a.dmtp) + a.roll_back != 1 or a.out or a.gguf or a.sections_from or a.checkpoint or a.requant_dense_q6k or a.dflash2:
            ap.error("--into takes --undo-dir and one of --dspark, --dfly, --drafter, --dmtp or --roll-back, and nothing else")
        if a.drafter:
            from dflash2_attach import add_dflash2
            add_dflash2(a, source_record)
        elif a.dmtp:
            from dmtp_attach import add_dmtp
            add_dmtp(a, source_record)
        elif a.dfly:
            from dfly_attach import add_dfly
            add_dfly(a, source_record)
        else:
            add_dspark(a)
        return
    if a.dmtp:
        ap.error("--dmtp takes --into and --undo-dir")
    if a.dfly and not a.nvfp4:
        ap.error("--dfly takes --into and --undo-dir, or --nvfp4")
    if a.dense_q6k and not a.nvfp4:
        ap.error("--dense-q6k needs --nvfp4")
    if a.verify:
        if not a.gguf or a.out or a.sections_from or a.checkpoint or a.dspark or a.dflash2:
            ap.error("--verify takes --gguf and nothing else")
        import verify_pack
        try:
            ok = verify_pack.verify(a.verify, a.gguf, a.workers)
        except S.ConvertError as e:
            die(str(e))
        sys.exit(0 if ok else 1)
    if not a.out:
        ap.error("--out is required")
    if a.dspark and (a.checkpoint or a.requant_dense_q6k or a.sections_from):
        ap.error("--dspark goes with --gguf")
    if a.requant_dense_q6k:
        if a.sections_from or a.gguf or a.dense_q8_0 or a.dry_run or a.dflash2:
            ap.error("--requant-dense-q6k takes only --checkpoint, --out, --workers and --force")
        requant_dense(a)
        return
    if a.exl3:
        if not a.sections_from or a.checkpoint or a.gguf or a.mmproj or a.mtp_source or a.mtp_dense or a.draft_vocab \
                or a.compat_bf16 or a.no_vision or a.stream_shards or a.drafter or a.head or a.dry_run or a.dflash2 \
                or a.nvfp4 or a.hf_dir:
            ap.error("--exl3 takes --sections-from, --out, --dense-q8-0, --chat-template, --ngram-from-base, "
                     "--name, --workers and --force")
        if not Path(a.exl3).is_dir():
            ap.error(f"missing input: {a.exl3}")
        if a.chat_template and not Path(a.chat_template).is_file():
            ap.error(f"missing input: {a.chat_template}")
        from_exl3(a)
        return
    if a.sections_from and a.checkpoint:
        if a.gguf or a.mmproj or a.mtp_source or a.draft_vocab or a.dry_run or a.dflash2:
            ap.error("--checkpoint with --sections-from takes only --out, --name, --mtp-dense, --dense-q8-0, "
                     "--stream-shards, --workers and --force")
        if not Path(a.checkpoint).is_dir():
            ap.error(f"missing input: {a.checkpoint}")
        if a.mtp_dense and not Path(a.mtp_dense).is_file():
            ap.error(f"missing input: {a.mtp_dense}")
        from_checkpoint(a)
        return
    if a.dense_i8 and not (a.checkpoint and Path(a.checkpoint).is_dir()
                               and (a.sections_from or checkpoint_model_type(Path(a.checkpoint)) in Q4.TEXT_TYPES)):
        ap.error("--dense-i8 goes with a qwen4 --checkpoint")
    if a.checkpoint:
        qwen4 = Path(a.checkpoint).is_dir() and checkpoint_model_type(Path(a.checkpoint)) in Q4.TEXT_TYPES
        if a.gguf or a.mmproj or a.mtp_source or a.mtp_dense or a.draft_vocab or (a.dense_q8_0 and not qwen4) \
                or a.stream_shards or a.dry_run:
            ap.error("--checkpoint without --sections-from takes only --out, --name, --drafter, --dflash2, --head, "
                     "--experts-mxfp8, --mlp-nvfp4, --workers and --force (a Qwen4 checkpoint also --dense-q8-0, "
                     "--ple-q, --head-i8, --expert-stats and the --dense-i8 options)")
        if a.head_i8 and not qwen4:
            ap.error("--head-i8 goes with a Qwen4 --checkpoint")
        if a.drafter and not Path(a.drafter).is_dir():
            ap.error(f"missing input: {a.drafter}")
        if a.dflash2 and not Path(a.dflash2).is_dir():
            ap.error(f"missing input: {a.dflash2}")
        if not Path(a.checkpoint).is_dir():
            ap.error(f"missing input: {a.checkpoint}")
        if a.experts_mxfp8 and not qwen4 and checkpoint_model_type(Path(a.checkpoint)) != "gemma4":
            ap.error("--experts-mxfp8 goes with a gemma4 or Qwen4 MoE checkpoint")
        if a.mlp_nvfp4 and checkpoint_model_type(Path(a.checkpoint)) not in ("gemma4", "gemma4_unified"):
            ap.error("--mlp-nvfp4 goes with a gemma4 --checkpoint")
        if checkpoint_model_type(Path(a.checkpoint)) in ("gemma4", "gemma4_unified"):
            if a.head:
                ap.error("--head goes with a qwen35 checkpoint")
            import checkpoint_gemma4 as G
            G.build(a, Job, fingerprint, die)
            return
        if checkpoint_model_type(Path(a.checkpoint)) == "inkling2_loop":
            if a.drafter or a.head:
                ap.error("--drafter and --head go with a qwen35 checkpoint; Inkling 2 uses --dflash2 or its built-in drafter")
            import checkpoint_inkling2 as I
            I.build(a, Job, fingerprint, die)
            return
        if a.dflash2:
            ap.error("--dflash2 goes with an inkling2 checkpoint; use --drafter for qwen35")
        if a.trunk:
            ap.error("--trunk goes with an inkling2 checkpoint")
        if checkpoint_model_type(Path(a.checkpoint)) == "ernie5_5_moe":
            if a.drafter or a.head:
                ap.error("--drafter and --head go with a qwen35 checkpoint")
            import checkpoint_ernie55 as E
            E.build(a, Job, fingerprint, die)
            return
        if qwen4:
            if a.head:
                ap.error("--head goes with a qwen35 checkpoint")
            from_checkpoint(a)
            return
        if checkpoint_model_type(Path(a.checkpoint)) == "qwen3_5_moe":
            import checkpoint_qwen35moe as M
            M.build(a, Job, fingerprint, die)
            return
        import checkpoint_qwen35 as Q
        Q.build(a, Job, fingerprint, die)
        return
    if a.dflash2:
        ap.error("--dflash2 needs --checkpoint")
    if a.dense_q8_0:
        ap.error("--dense-q8-0 needs --sections-from with --checkpoint or --exl3")
    if a.stream_shards:
        ap.error("--stream-shards needs --checkpoint and --sections-from")
    if not a.gguf:
        ap.error("--gguf is required")
    if not Path(a.gguf[0]).is_file():
        ap.error(f"missing input: {a.gguf[0]}")
    if a.nvfp4:
        if a.sections_from or a.mtp_source or a.mtp_dense or a.draft_vocab or a.dspark:
            ap.error("--nvfp4 takes --gguf, --hf-dir, --mmproj, --dfly, --dense-q6k, --name, --workers, --dry-run, --no-vision and --force")
        if source_architecture(Path(a.gguf[0])) != "hy_v4_flash" or not a.hf_dir:
            ap.error("--nvfp4 takes a hy_v4_flash BF16 GGUF and --hf-dir")
        if not a.mmproj and not a.no_vision:
            ap.error("--mmproj is required unless --no-vision")
        convert_bf16(a)
        return
    src_arch = source_architecture(Path(a.gguf[0]))
    if src_arch in ("inkling2_loop", "inkling2"):
        import inkling2_gguf as IG
        IG.build(a, Job, source_paths, export_tokenizer, fingerprint, die)
        return
    arch = A.for_architecture(src_arch)
    if arch.side_sections:
        a.name = a.name or arch.default_name(a.gguf[0], {}, bool(a.sections_from))
        if not a.no_vision and not a.mmproj and not a.sections_from:
            ap.error("--mmproj is required unless --no-vision")
        warn_unofficial()
    else:
        from gguf_reader import GGUFFile
        a.name = a.name or arch.default_name(a.gguf[0], GGUFFile(Path(a.gguf[0])).metadata)
    convert(a)


if __name__ == "__main__":
    main()
