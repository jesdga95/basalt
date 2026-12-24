"""The splicers: one section of an existing model file replaced or added (dense, head, PLE, experts, MTP, DSpark)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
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
import model_sections as S  # noqa: E402
import qwen4moe_spec as Q4  # noqa: E402
from model_file import (FIRST_SUFFIX, TENSOR_ALIGN, ModelFile, ModelWriter, Stream, append_section,  # noqa: E402
                        glue_names, part_path, plan_parts, split_in_place, stem_of, undo_append)
from convert_job import Job, die, fingerprint, source_record  # noqa: E402
from deepseek41_dspark import check_dspark  # noqa: E402


DSPARK_SECTION = "dspark/gguf"
_FINGERPRINT_KEY = "fingerprint_sha256_first_last_64mib_and_size"


def dspark_splice_options() -> argparse.ArgumentParser:
    """The subset of the converter's options that can accompany a DSpark splice."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--splice", metavar="PACK.basalt",
                    help="copy PACK with selected sections added or replaced, e.g. --dspark FILE for "
                         "DeepSeek or --dense-i8 only --checkpoint DIR for Qwen4")
    ap.add_argument("--dspark", metavar="FILE|DIR",
                    help="deepseek41: DSpark GGUF or (with --gguf) the matching release directory")
    ap.add_argument("--out", help="the .basalt file to write")
    ap.add_argument("--max-part-gb", type=float, default=480, metavar="GB",
                    help="largest file of a pack, in GB of 10^9 bytes (default 480; Hugging Face takes 500): "
                         "a pack over it is cut at section boundaries into NAME-01.basalt, NAME-02.basalt, "
                         "...; one section over it is an error")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    return ap


def parse_dspark_splice(options: argparse.ArgumentParser, ap: argparse.ArgumentParser) -> argparse.Namespace:
    """Reject options outside the splice subset, including explicitly supplied defaults."""
    a = options.parse_args()
    if not a.out:
        ap.error("--splice with --dspark takes a drafter GGUF and --out")
    return a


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
    base = ModelFile(str(src), one_file=True)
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
    base = ModelFile(str(src), one_file=True)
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
    base = ModelFile(str(src), one_file=True)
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
    base = ModelFile(str(src), one_file=True)
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    try:
        layers = G4.parse_layers(a.experts_mxfp8)
        if not layers:
            die("--experts-mxfp8 names no layer")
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


def splice_mtp(a) -> None:
    """--splice BASE --mtp --checkpoint DIR --out PACK: BASE (a qwen4exp --one-copy pack whose draft layer is its
    checkpoint's mtp.* tensors) with that layer converted again from DIR's mtp.* tensors: mtp/dense, mtp/experts and the
    draft layer's matrices in hc_fp8, as a build from DIR followed by --hc-fp8 and --one-copy writes them. DIR holds the
    same tensors at the same shapes (config.json and the shards with mtp.* tensors suffice), so every section keeps its
    place and size. meta.sources follows DIR's shards; every other section, and every other tensor of hc_fp8, is copied
    byte for byte."""
    import multiprocessing
    import checkpoint as C
    src, out = Path(a.splice), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = ModelFile(str(src), one_file=True)
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    rec = meta.get("mtp") or {}
    if rec.get("from") != "checkpoint mtp.*" or (rec.get("dense") or {}).get("tuning"):
        die(f"{src}: its draft layer is not its checkpoint's mtp.* tensors as converted; --mtp converts only those")
    fp8 = (meta.get("hc_fp8") or {}).get("tensors") or {}
    if "hc8" in base.sections or not fp8 or any(n.startswith("mtp.") for n in (meta.get("dense_i8") or {}).get("tensors") or {}):
        die(f"{src} holds draft-layer tensors in more than one form; --mtp takes a --one-copy pack")
    draft_fp8 = {n: e for n, e in fp8.items() if n.startswith("mtp.")}
    try:
        ck = C.Checkpoint(a.checkpoint)
        mtp = C.CheckpointMtp(ck, {n[len("mtp."):] for n in draft_fp8})
        hc = C.HcFp8(ck, draft_only=True)
        dense = b"".join(mtp.dense_chunks())
    except S.ConvertError as e:
        die(str(e))
    index = mtp.dense_index()
    if index != base.read("mtp/dense.index"):
        die(f"{a.checkpoint}: its draft layer's tensors or shapes are not {src}'s (mtp/dense.index would change)")
    if mtp.expert_bytes != base.section("mtp/experts")[1]:
        die(f"{a.checkpoint}: its draft experts take {mtp.expert_bytes} bytes, {src}'s {base.section('mtp/experts')[1]}")
    hc_at = base.section("hc_fp8")[1] - hc.total     # the draft layer's matrices are the section's last
    if {n: {**e, "codes": hc_at + e["codes"], "scales": hc_at + e["scales"]} for n, e in hc.entries.items()} != draft_fp8:
        die(f"{src}: hc_fp8 does not end with the draft layer's matrices at {a.checkpoint}'s shapes")
    sources = {r["path"]: r for r in meta.get("sources") or []}
    for path in sorted({ck.t[n][0] for n in ck.t if n.startswith("mtp.")}):
        if path.name not in sources:
            die(f"{src}: meta.sources has no {path.name}; the pack comes from a checkpoint with other shards")
        sources[path.name].update(source_record(path))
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
                if name == "mtp/dense":
                    job.bytes(name, dense)
                elif name == "mtp/dense.index":
                    job.bytes(name, index)
                elif name == "mtp/experts":
                    job.chunks(name, mtp.expert_chunks(pool))
                elif name == "hc_fp8" and hc.total:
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
    base = ModelFile(str(src), one_file=True)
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


def dspark_record(size: int) -> dict:
    return {"section": DSPARK_SECTION, "bytes": size, "architecture": "dflash"}


def _dspark_pack_meta(pack: ModelFile) -> dict:
    raw = pack.read("meta")
    if hashlib.sha256(raw).digest() != pack.sections["meta"][2]:
        die(f"{pack.path}: section meta does not match its SHA-256")
    meta = json.loads(raw)
    if not isinstance(meta, dict) or meta.get("arch") != "deepseek41":
        die(f"{pack.path} is no deepseek41 pack")
    return meta


def _check_pack_drafter(path: Path, meta: dict) -> None:
    # The engine takes the layer count and embedding width from geometry, and the vocabulary from gguf_kv.
    target = dict(meta.get("gguf_kv") or {})
    if "tokenizer.ggml.tokens" not in target:
        die(f"{path}: DSpark target vocabulary is missing")
    for key in ("block_count", "embedding_length"):
        if key in meta.get("geometry", {}):
            target["deepseek41." + key] = meta["geometry"][key]
    check_dspark(path, target)


def _dspark_source(path: Path, meta: dict) -> tuple[tuple[int, ...], dict]:
    identity = _dspark_stamp(path.stat())
    _check_pack_drafter(path, meta)
    draft = source_record(path)
    if _dspark_stamp(path.stat()) != identity:
        die(f"{path}: DSpark input changed during preflight")
    return identity, draft


def _dspark_digest(path: Path, identity: tuple[int, ...]) -> bytes:
    with path.open("rb") as f:
        if _dspark_stamp(os.fstat(f.fileno())) != identity:
            die(f"{path}: DSpark input changed during preflight")
        digest = hashlib.file_digest(f, "sha256").digest()
        if _dspark_stamp(os.fstat(f.fileno())) != identity:
            die(f"{path}: DSpark input changed during preflight")
    return digest


def _set_dspark_meta(meta: dict, base: ModelFile, draft: dict) -> None:
    """Keep provenance for the rest of the pack when adding or replacing a standalone drafter."""
    sources = meta.get("sources", [])
    if not isinstance(sources, list) or not all(isinstance(s, dict) for s in sources):
        raise ValueError(f"{base.path}: invalid meta.sources")
    if DSPARK_SECTION in base.sections:
        path, off, size = base.at(DSPARK_SECTION)
        if any(s.get("size") == size and _FINGERPRINT_KEY in s for s in sources):
            old = fingerprint(Path(path), off, size)
            sources = [s for s in sources if (s.get("size"), s.get(_FINGERPRINT_KEY)) != (size, old)]
    meta["sources"] = sources if draft in sources else [*sources, draft]
    meta["dspark"] = dspark_record(draft["size"])
    if (origin := meta.get("sections_from")) and DSPARK_SECTION in origin.get("copied", []):
        origin["copied"] = [name for name in origin["copied"] if name != DSPARK_SECTION]
    if (conversions := meta.get("conversions")) and "tensors" in conversions:
        conversions["tensors"] = [record for record in conversions["tensors"]
                                  if not record["name"].startswith("dspark/")]


def _dspark_lstat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _dspark_alias(path: Path, inputs: list[Path]) -> None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return
    if any(os.path.samestat(info, p.stat()) for p in inputs):
        raise ValueError(f"{path}: DSpark splice output aliases an input file")


def _check_dspark_siblings(out: Path, parts: list[Path], inputs: list[Path],
                           installed: dict[Path, os.stat_result]) -> None:
    # Reserve the split namespace even if the new pack fits in one file.
    stems = {out.with_name(stem_of(str(out)) + FIRST_SUFFIX)}
    if re.search(r"-[0-9]{2}\.basalt$", out.name, re.IGNORECASE):
        stems.add(out.with_name(out.name[:-len(FIRST_SUFFIX)] + FIRST_SUFFIX))
    journals = {first.with_name(stem_of(str(first)) + suffix)
                for first in stems for suffix in (".split", ".split.tmp")}
    if out.name.lower().endswith((".split", ".split.tmp")):
        journals.add(out)
    for path in sorted(journals):
        if _dspark_lstat(path) is not None:
            _dspark_alias(path, inputs)
            raise ValueError(f"{path}: existing split journal; choose a fresh --out")
    siblings = (path for path in out.parent.iterdir()
                if re.search(r"-[0-9]{2}\.basalt$", path.name, re.IGNORECASE)
                and path.with_name(path.name[:-len(FIRST_SUFFIX)] + FIRST_SUFFIX) in stems)
    for path in dict.fromkeys([*parts, *sorted(siblings)]):
        if path == out:
            continue
        info = _dspark_lstat(path)
        if path in installed:
            if info is None or not os.path.samestat(info, installed[path]):
                raise ValueError(f"{path}: published part changed during the DSpark splice; choose a fresh --out")
        elif info is not None:
            _dspark_alias(path, inputs)
            raise ValueError(f"{path} exists; choose a fresh --out")


def _dspark_output_plan(out: Path, inputs: list[Path], sizes: dict[str, int], meta: bytes,
                        force: bool) -> tuple[list[str], list[Path], os.stat_result | None]:
    """Plan the sections and final paths, with --force scoped to the explicit output."""
    limit = ModelWriter.section_limit
    plan = plan_parts(list(sizes.items()), limit, glue_names(meta, sizes)) if limit is not None else [list(sizes)]
    parts = [out]
    if len(plan) > 1:
        first = out.with_name(stem_of(str(out)) + FIRST_SUFFIX)
        parts = [Path(part_path(str(first), i)) for i in range(len(plan))]
    _dspark_alias(out, inputs)
    old_out = _dspark_lstat(out)
    _check_dspark_siblings(out, parts, inputs, {})
    if old_out is not None and not force:
        raise ValueError(f"{out} exists (use --force to overwrite)")
    order = [name for part in plan for name in part] if len(parts) > 1 else list(sizes)
    return order, parts, old_out


def _dspark_stamp(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _check_dspark_predecessor(out: Path, inputs: list[Path], old_out: os.stat_result | None,
                              parent: os.stat_result) -> None:
    current_parent = _dspark_lstat(out.parent)
    if current_parent is None or not os.path.samestat(current_parent, parent):
        raise ValueError(f"{out.parent}: DSpark splice output parent changed")
    info = _dspark_lstat(out)
    if info is not None:
        _dspark_alias(out, inputs)
    if (None if info is None else _dspark_stamp(info)) != (None if old_out is None else _dspark_stamp(old_out)):
        raise ValueError(f"{out}: output changed during the DSpark splice; choose a fresh --out")


def _publish_dspark(staged: list[str], parts: list[Path], out: Path, inputs: list[Path],
                    old_out: os.stat_result | None, parent: os.stat_result) -> None:
    """Install complete parts without clobbering later destinations, exposing part 01 last."""
    made = {}
    retiring = False
    try:
        _check_dspark_predecessor(out, inputs, old_out, parent)
        for src, dst in reversed(list(zip(staged, parts, strict=True))):
            if dst == parts[0]:
                _check_dspark_siblings(out, parts, inputs, made)
                _check_dspark_predecessor(out, inputs, old_out, parent)
            made[dst] = os.stat(src)
            try:
                S.publish_pack(Path(src), dst, dst == out and old_out is not None)
            except SystemExit as e:
                if e.__cause__ is None:
                    _dspark_alias(dst, inputs)
                    raise ValueError(f"{dst} exists; choose a fresh --out") from None
                if isinstance(e.__cause__, OSError):
                    raise ValueError(f"cannot publish {dst}: {e.__cause__}") from None
                raise
        if out != parts[0]:
            _check_dspark_siblings(out, parts, inputs, made)
            _check_dspark_predecessor(out, inputs, old_out, parent)
            if old_out is not None:
                retiring = True
                try:
                    out.unlink()
                except OSError as e:
                    raise ValueError(f"cannot retire {out}: {e}") from e
    except BaseException:
        # Inspect the actual names because an interrupt can follow a successful replace or unlink.
        try:
            preserve = False
            if retiring:
                current = _dspark_lstat(out)
                preserve = current is None or not os.path.samestat(current, old_out)
            elif old_out is not None and out in made:
                current = _dspark_lstat(out)
                preserve = current is not None and os.path.samestat(current, made[out])
        except OSError as e:
            print(f"convert: cannot check publication of {out}: {e}; keeping published files", file=sys.stderr)
            preserve = True
        if preserve:
            raise
        for dst, identity in reversed(made.items()):
            try:
                current = _dspark_lstat(dst)
                if current is not None and os.path.samestat(current, identity):
                    dst.unlink(missing_ok=True)
            except OSError as e:
                print(f"convert: cannot remove {dst} after failed DSpark publication: {e}", file=sys.stderr)
        raise


def splice_dspark(a) -> None:
    """Copy a single-file or multipart DeepSeek pack with a standalone DSpark GGUF as its drafter."""
    src, dspark, out = Path(a.splice), Path(a.dspark), Path(a.out)
    if not src.is_file():
        die(f"missing input: {src}")
    operation = f"check DSpark output parent {out.parent}"
    try:
        out = out.parent.resolve() / out.name
        if not out.parent.is_dir():
            die(f"{out.parent}: DSpark splice output parent must be an existing directory")
        parent = out.parent.stat()
        if out.is_dir():
            die(f"{out}: DSpark splice output is a directory")
        if not dspark.is_file():
            die(f"missing input: {dspark}")
        operation = f"read input pack {src}"
        base = ModelFile(str(src))
        meta = _dspark_pack_meta(base)
        operation = f"read drafter {dspark}"
        identity, draft = _dspark_source(dspark, meta)
        _set_dspark_meta(meta, base, draft)
        raw_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        sizes = {name: base.section(name)[1] for name in base.names() if name != "meta"}
        sizes.update({DSPARK_SECTION: draft["size"], "meta": len(raw_meta)})
        inputs = [Path(p) for p in base.parts] + [dspark]
        operation = f"plan DSpark output {out}"
        order, parts, old_out = _dspark_output_plan(out, inputs, sizes, raw_meta, a.force)
        operation = f"hash drafter {dspark}"
        expected_digest = _dspark_digest(dspark, identity)

        operation = f"stage DSpark output {out}"
        with tempfile.TemporaryDirectory(prefix=".dspark-splice-", dir=out.parent, ignore_cleanup_errors=True) as tmp:
            partial = Path(tmp) / out.name
            w = ModelWriter(str(partial), exclusive=True)
            job = Job(w)
            try:
                print("writing sections:", flush=True)
                for name in order:
                    if name == "meta":
                        job.bytes(name, raw_meta)
                    elif name == DSPARK_SECTION:
                        job.file(name, dspark, size=draft["size"])
                        if w.entries[-1][3] != expected_digest:
                            die(f"{dspark}: DSpark input changed during the splice")
                    else:
                        job.file(name, *base.at(name))
                        if w.entries[-1][3] != base.sections[name][2]:
                            die(f"section {name}: the copy's SHA-256 differs from {src}'s")
                w.close()
            finally:
                w.f.close()
            files = [str(partial)]
            if len(parts) > 1:
                files = split_in_place(str(partial), ModelWriter.section_limit)
            staged = ModelFile(files[0])
            if staged.parts != files:
                die(f"{out}: staged pack references different part paths")
            if len(files) != len(parts):
                die(f"{out}: staged pack has {len(staged.parts)} parts, expected {len(parts)}")
            if set(staged.names()) != sizes.keys():
                die(f"{out}: staged pack has different section names")
            for name, _, size, digest in w.entries:
                if staged.sections[name][1:] != (size, digest):
                    die(f"{out}: section {name} has a different size or SHA-256 in the staged pack")
                if not staged.verify(name):
                    die(f"{out}: section {name} did not read back as written")
            path, off, size = staged.at(DSPARK_SECTION)
            if _dspark_stamp(dspark.stat()) != identity or fingerprint(Path(path), off, size) != draft[_FINGERPRINT_KEY]:
                die(f"{dspark}: DSpark input changed during the splice")
            operation = f"publish DSpark output {out}"
            _publish_dspark(files, parts, out, inputs, old_out, parent)
    except (ValueError, KeyError, OSError, struct.error) as e:
        die(f"cannot {operation}: {e}")
    if len(parts) > 1:
        for part, size in zip(parts, staged.part_bytes):
            print(f"part {part}  {size} bytes")
    print(f"done: {len(job.rows)} sections, {staged.total_bytes / (1 << 30):.3f} GiB, "
          f"{time.time() - job.t0:.1f} s -> {parts[0]}")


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
    try:
        m = ModelFile(str(pack), one_file=True)
        meta = _dspark_pack_meta(m)
        if DSPARK_SECTION in m.sections:
            die(f"{pack} already carries a drafter, use --splice to replace it")
        identity, draft = _dspark_source(dspark, meta)
        _set_dspark_meta(meta, m, draft)
        raw_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        append_section(str(pack), DSPARK_SECTION, str(dspark), raw_meta, a.undo_dir,
                       expected_source=(draft["size"], _dspark_digest(dspark, identity)),
                       expected_meta=m.sections["meta"][2])
    except (ValueError, KeyError, OSError, struct.error) as e:
        die(f"cannot add DSpark to {pack}: {e}")
    try:
        m = ModelFile(str(pack))
        if not m.verify(DSPARK_SECTION) or not m.verify("meta"):
            raise ValueError("the new sections do not read back as written")
    except (ValueError, KeyError, OSError, struct.error) as e:
        die(f"{pack}: {e}; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
