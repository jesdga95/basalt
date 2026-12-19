"""A GLM-5.3-Flash NVFP4 pack from NVIDIA Model Optimizer's checkpoint (nvidia/GLM-5.3-Flash-NVFP4),
for `tools/convert/convert.py --sections-from BASE.basalt --checkpoint DIR --out MODEL.basalt`.

  experts / experts.layout  each routed expert's calibrated NVFP4 gate_proj | up_proj | down_proj rows
                            moved bit for bit into Basalt's GGML_TYPE_NVFP4 (type 40) blocks with the
                            FP32 tail {s_gate, s_up, s_down, 0} from weight_scale_2 (`checkpoint._expert_job`).
  everything else           tokenizer/*, dense, dense.index, gguf, mtp/*, and vision/* (if present) are
                            copied byte for byte from BASE.basalt.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_sections as S  # noqa: E402
from checkpoint import _expert_job, bounded_imap  # noqa: E402
from model_file import ModelFile  # noqa: E402

NVFP4 = 40
ROLES = ("gate_proj", "up_proj", "down_proj")
EXPERTS_PER_JOB = 16


def _nvfp4_row_bytes(cols: int) -> int:
    if cols % 64 != 0:
        raise S.ConvertError(f"NVFP4 requires cols divisible by 64, got {cols}")
    return (cols // 64) * 36  # 4 UE4M3 scales + 32 packed E2M1 bytes per 64 values


_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}


def _index_safetensors(ck_dir: pathlib.Path, needed_shards: set[str]) -> dict[str, tuple[pathlib.Path, int, str, tuple[int, ...]]]:
    """Read only the JSON header of each needed safetensors shard -> {name: (path, abs_data_offset, dtype, shape)}."""
    out: dict[str, tuple[pathlib.Path, int, str, tuple[int, ...]]] = {}
    for fname in sorted(needed_shards):
        p = ck_dir / fname
        if not p.is_file():
            raise S.ConvertError(f"missing checkpoint shard: {p}")
        file_size = p.stat().st_size
        if file_size < 8:
            raise S.ConvertError(f"truncated safetensors shard: {p}")
        with open(p, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len > file_size - 8:
                raise S.ConvertError(f"safetensors header exceeds file size: {p}")
            hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            off0, off1 = info["data_offsets"]
            dtype = info["dtype"]
            shape = tuple(info["shape"])
            if off0 < 0 or off1 < off0 or data_base + off1 > file_size:
                raise S.ConvertError(f"{name}: data_offsets [{off0}, {off1}] out of bounds for {p.name} ({file_size} B)")
            esz = _DTYPE_BYTES.get(dtype)
            if esz is None:
                raise S.ConvertError(f"{name} in {p.name} is {dtype}, a type this converter does not know the size of")
            want = math.prod(shape) * esz
            if off1 - off0 != want:
                raise S.ConvertError(f"{name}: extent {off1 - off0} B != expected {want} B for {dtype} {shape}")
            out[name] = (p, data_base + off0, dtype, shape)
    return out


def _layer_entries(
    tmap: dict[str, tuple[pathlib.Path, int, str, tuple[int, ...]]],
    layer: int,
    n_expert: int,
    n_embd: int,
    n_ff: int,
) -> list[list[tuple]]:
    """Build per-expert entries for `_expert_job` for one sparse layer (ModelOpt or compressed-tensors)."""
    entries = []
    shapes = ((n_ff, n_embd), (n_ff, n_embd), (n_embd, n_ff))
    for e in range(n_expert):
        pfx = f"model.language_model.layers.{layer}.mlp.experts.{e}"
        ex = []
        for role, (rows, cols) in zip(ROLES, shapes):
            ct = f"{pfx}.{role}.weight_packed" in tmap
            wk = f"{pfx}.{role}.weight_packed" if ct else f"{pfx}.{role}.weight"
            sk = f"{pfx}.{role}.weight_scale"
            tk = f"{pfx}.{role}.weight_global_scale" if ct else f"{pfx}.{role}.weight_scale_2"
            for k in (wk, sk, tk):
                if k not in tmap:
                    raise S.ConvertError(f"missing checkpoint tensor: {k}")
            wp, wo, wdt, wsh = tmap[wk]
            sp, so, sdt, ssh = tmap[sk]
            tp, to, tdt, tsh = tmap[tk]
            if wdt != "U8" or wsh != (rows, cols // 2):
                raise S.ConvertError(f"{wk}: expected U8 {(rows, cols // 2)}, got {wdt} {wsh}")
            if sdt != "F8_E4M3" or ssh != (rows, cols // 16):
                raise S.ConvertError(f"{sk}: expected F8_E4M3 {(rows, cols // 16)}, got {sdt} {ssh}")
            if tdt != "F32" or tsh not in ((), (1,)):
                raise S.ConvertError(f"{tk}: expected F32 scalar, got {tdt} {tsh}")
            ex.append(((wp, wo, wsh), (sp, so, ssh), (tp, to, ct)))
        entries.append(ex)
    return entries


def build(a, Job, source_record) -> None:
    """--sections-from BASE.basalt --checkpoint DIR, for a glm5next BASE.

    `source_record` is convert.py's own record maker (a file's name, size and fingerprint): every routed expert comes
    from the checkpoint, so its shards join BASE's records in `meta["sources"]`.
    """
    out = pathlib.Path(a.out)
    src = pathlib.Path(a.sections_from)
    ck_dir = pathlib.Path(a.checkpoint)
    if out.exists() and not a.force:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    if not src.is_file():
        raise SystemExit(f"convert: {src} not found")
    idx_path = ck_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise SystemExit(f"convert: {idx_path} not found")

    base = ModelFile(str(src), one_file=True)
    base_meta = json.loads(base.read("meta"))
    if base_meta.get("arch") != "glm5next":
        raise SystemExit(f"convert: {src} has arch {base_meta.get('arch')!r}, expected 'glm5next'")

    geo = base_meta["geometry"]
    n_blocks = int(geo["block_count"])
    n_mtp = int(geo.get("nextn_predict_layers", 0))
    n_dense = int(geo.get("leading_dense_block_count", 0))
    n_expert = int(geo["expert_count"])
    n_embd = int(geo["embedding_length"])
    n_ff = int(geo["expert_feed_forward_length"])
    sparse_layers = list(range(n_dense, n_blocks - n_mtp))

    weight_map = json.loads(idx_path.read_text())["weight_map"]
    needed_shards: set[str] = set()
    for l in sparse_layers:
        pfx = f"model.language_model.layers.{l}.mlp.experts."
        for k, shard in weight_map.items():
            if k.startswith(pfx):
                needed_shards.add(shard)

    print(f"indexing {len(needed_shards)} checkpoint shards for {len(sparse_layers)} sparse layers x {n_expert} experts ...", flush=True)
    tmap = _index_safetensors(ck_dir, needed_shards)

    blob_bytes = 2 * n_ff * _nvfp4_row_bytes(n_embd) + n_embd * _nvfp4_row_bytes(n_ff) + 16
    layer_bytes = n_expert * blob_bytes
    total_bytes = len(sparse_layers) * layer_bytes

    def expert_jobs():
        for l in sparse_layers:
            entries = _layer_entries(tmap, l, n_expert, n_embd, n_ff)
            for s in range(0, n_expert, EXPERTS_PER_JOB):
                chunk = entries[s:s + EXPERTS_PER_JOB]
                yield (chunk, len(chunk))

    workers = a.workers or min(os.cpu_count() or 4, 16)
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        print(f"writing sections ({workers} workers, NVFP4 experts {total_bytes / (1 << 30):.3f} GiB):", flush=True)
        for name in base.names():
            if name in ("experts", "experts.layout", "meta"):
                continue
            job.file(name, str(src), *base.section(name))

        with multiprocessing.Pool(workers) as pool:
            def expert_chunks():
                for res in bounded_imap(pool, _expert_job, expert_jobs(), workers * 2):
                    if isinstance(res, str):
                        raise S.ConvertError(res)
                    yield res
            job.chunks("experts", expert_chunks())

        if w.entries[-1][2] != total_bytes:
            raise S.ConvertError(f"experts: {w.entries[-1][2]} bytes written, {total_bytes} planned")

        layout_lines = [f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {total_bytes})"]
        for i, l in enumerate(sparse_layers):
            layout_lines.append(f"{l} {NVFP4} {NVFP4} {i * layer_bytes} {blob_bytes}")
        job.bytes("experts.layout", ("\n".join(layout_lines) + "\n").encode())

        meta = dict(base_meta)
        if a.name:
            meta["name"] = a.name
        else:
            meta["name"] = "GLM-5.3-Flash NVFP4"
        # BASE's records say where the copied sections came from; the routed experts came from the checkpoint, so its
        # shards are recorded beside them (convert.py's own --checkpoint path appends its records the same way).
        meta["sources"] = list(base_meta.get("sources", [])) + [source_record(ck_dir / n) for n in sorted(needed_shards)]
        job.bytes("meta", json.dumps(meta, indent=2).encode() + b"\n")
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            finally:
                partial.unlink(missing_ok=True)

    S.publish_pack(partial, out, a.force)
    print(f"done: {len(w.entries)} sections, {out.stat().st_size / (1 << 30):.3f} GiB -> {out}", flush=True)


def build_exl3(a, Job, source_record) -> None:
    """--sections-from BASE.basalt --exl3 DIR, for a glm5next BASE.

    Swaps routed experts of sparse layers (leading_dense..n_blocks-n_mtp) from an ExLlamaV3 mul1 EXL3 checkpoint
    onto BASE.basalt, preserving BASE's dense layers, attention, shared experts, drafter (mtp/*), tokenizer, and vision.
    """
    import exl3 as X
    import exl3_checkpoint as E

    out = pathlib.Path(a.out)
    src = pathlib.Path(a.sections_from)
    ck_dir = pathlib.Path(a.exl3)
    if out.exists() and not a.force:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    if not src.is_file():
        raise SystemExit(f"convert: {src} not found")
    idx_path = ck_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise SystemExit(f"convert: {idx_path} not found")

    base = ModelFile(str(src))
    base_meta = json.loads(base.read("meta"))
    if base_meta.get("arch") != "glm5next":
        raise SystemExit(f"convert: {src} has arch {base_meta.get('arch')!r}, expected 'glm5next'")

    geo = base_meta["geometry"]
    n_blocks = int(geo["block_count"])
    n_mtp = int(geo.get("nextn_predict_layers", 0))
    n_dense = int(geo.get("leading_dense_block_count", 0))
    n_expert = int(geo["expert_count"])
    n_embd = int(geo["embedding_length"])
    n_ff = int(geo["expert_feed_forward_length"])
    if n_embd % 128 or n_ff % 128:
        raise SystemExit(f"convert: EXL3 experts require 128-multiple widths, got {n_embd} x {n_ff}")
    sparse_layers = list(range(n_dense, n_blocks - n_mtp))

    weight_map = json.loads(idx_path.read_text())["weight_map"]
    needed_shards: set[str] = set()
    for l in sparse_layers:
        pfx = f"model.language_model.layers.{l}.mlp.experts."
        for k, shard in weight_map.items():
            if k.startswith(pfx):
                needed_shards.add(shard)

    print(f"indexing {len(needed_shards)} EXL3 checkpoint shards for {len(sparse_layers)} sparse layers x {n_expert} experts ...", flush=True)
    tmap = _index_safetensors(ck_dir, needed_shards)

    dims = {"gate_proj": (n_embd, n_ff), "up_proj": (n_embd, n_ff), "down_proj": (n_ff, n_embd)}
    vec_bytes = 6 * (n_embd + n_ff)
    layer_entries, layout, bitrates = [], [], {}
    offset = 0
    for l in sparse_layers:
        entries_l, k2s = [], None
        for e in range(n_expert):
            ex, got = [], []
            for r in ROLES:
                p = f"model.language_model.layers.{l}.mlp.experts.{e}.{r}."
                k, n = dims[r]
                for part in ("trellis", "suh", "svh", "mul1"):
                    if p + part not in tmap:
                        raise S.ConvertError(f"missing checkpoint tensor: {p}{part}")
                tp, to, tdt, tshape = tmap[p + "trellis"]
                if tdt != "I16" or len(tshape) != 3 or tshape[:2] != (k // 16, n // 16):
                    raise S.ConvertError(f"{p}trellis is {tdt} {tshape}, expected I16 {(k // 16, n // 16, '16K')}")
                got.append(X.k2_of_words(tshape[2]))
                vs = []
                for part, n_v in (("suh", k), ("svh", n)):
                    vp, vo, vdt, vshape = tmap[p + part]
                    if vdt != "F16" or vshape != (n_v,):
                        raise S.ConvertError(f"{p}{part} is {vdt} {vshape}, expected F16 {(n_v,)}")
                    vs.append((vp, vo, n_v))
                mp, mo, mdt, mshape = tmap[p + "mul1"]
                if mdt != "I32" or mshape:
                    raise S.ConvertError(f"{p}mul1 is {mdt} {mshape}, expected an I32 scalar")
                with open(mp, "rb") as mf:
                    mf.seek(mo)
                    if int.from_bytes(mf.read(4), "little") != X.MUL1_MULT:
                        raise S.ConvertError(f"{p}mul1 is not the mul1 codebook marker")
                ex.append(((tp, to, tshape), vs[0], vs[1]))
            if got[0] != got[1]:
                raise S.ConvertError(f"layer {l} expert {e}: gate is {got[0] / 2} bpw and up {got[1] / 2}")
            if k2s is None:
                k2s = (got[0], got[2])
            elif k2s != (got[0], got[2]):
                raise S.ConvertError(f"layer {l}: mixed EXL3 bitrates within one layer are not supported")
            entries_l.append(ex)
        blob_bytes = 2 * (n_embd * n_ff * k2s[0] // 16) + n_embd * n_ff * k2s[1] // 16 + vec_bytes
        layout.append((l, E.TYPE_BASE + k2s[0], E.TYPE_BASE + k2s[1], offset, blob_bytes))
        bitrates.setdefault(f"{k2s[0] / 2:g}/{k2s[1] / 2:g}", []).append(l)
        offset += blob_bytes * n_expert
        layer_entries.append(entries_l)
    total_bytes = offset

    def expert_jobs():
        for entries_l in layer_entries:
            for s in range(0, n_expert, EXPERTS_PER_JOB):
                yield entries_l[s:s + EXPERTS_PER_JOB]

    template = pathlib.Path(a.chat_template).read_text(encoding="utf-8") if getattr(a, "chat_template", None) else None
    workers = a.workers or min(os.cpu_count() or 4, 16)
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        print(f"writing sections ({workers} workers, EXL3 experts {total_bytes / (1 << 30):.3f} GiB):", flush=True)
        wrote_tpl = False
        for name in base.names():
            if name in ("experts", "experts.layout", "meta"):
                continue
            if name == "tokenizer/chat_template.jinja" and template is not None:
                job.bytes(name, template.encode("utf-8"))
                wrote_tpl = True
                continue
            job.file(name, str(src), *base.section(name))
        if template is not None and not wrote_tpl:
            job.bytes("tokenizer/chat_template.jinja", template.encode("utf-8"))

        with multiprocessing.Pool(workers) as pool:
            def expert_chunks():
                for res in bounded_imap(pool, E._expert_job, expert_jobs(), workers * 2):
                    if isinstance(res, str):
                        raise S.ConvertError(res)
                    yield res
            job.chunks("experts", expert_chunks())

        if w.entries[-1][2] != total_bytes:
            raise S.ConvertError(f"experts: {w.entries[-1][2]} bytes written, {total_bytes} planned")

        layout_lines = [
            f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {total_bytes}); "
            f"EXL3 mul1 experts, type 160 + 2 K, a blob ends in fp16 suh_g svh_g suh_u svh_u suh_d svh_d"
        ]
        for row in layout:
            layout_lines.append("%d %d %d %d %d" % row)
        job.bytes("experts.layout", ("\n".join(layout_lines) + "\n").encode())

        meta = dict(base_meta)
        meta["name"] = a.name or f"GLM-5.3-Flash EXL3"
        meta["sources"] = list(base_meta.get("sources", [])) + [source_record(ck_dir / n) for n in sorted(needed_shards)]
        meta["exl3_experts"] = {"dir": ck_dir.name, "bits_per_weight_gate_up/down": bitrates}
        if template is not None:
            kv = dict(base_meta.get("gguf_kv", {}))
            kv["tokenizer.chat_template"] = template
            meta["gguf_kv"] = kv
            meta["chat_template"] = {
                "from": pathlib.Path(a.chat_template).name,
                "sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
            }
        job.bytes("meta", json.dumps(meta, indent=2).encode() + b"\n")
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            finally:
                partial.unlink(missing_ok=True)

    S.publish_pack(partial, out, a.force)
    print(f"done: {len(w.entries)} sections, {out.stat().st_size / (1 << 30):.3f} GiB -> {out}", flush=True)
