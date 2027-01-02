#!/usr/bin/env python3
"""Graft GGUF routed experts (e.g. Unsloth UD / ISTA-DASLab GSQ-RCO) into a Mistral-5-Nano .basalt pack (reusing dense/vision/MTP/tokenizer 1:1)."""
from __future__ import annotations

import pathlib
import struct
import sys
import time

BASALT_TOOLS = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASALT_TOOLS))
from model_file import COPY_CHUNK, ModelFile, ModelWriter  # noqa: E402

# (block_size, block_bytes) for GGML quant types used by GGUF quants & MXFP4
GGML_BLOCK = {
    2: (32, 18),     # Q4_0
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    29: (256, 56),   # IQ1_M
    39: (32, 17),    # MXFP4
}


def row_bytes(ttype: int, ncols: int) -> int:
    bs, bb = GGML_BLOCK[ttype]
    assert ncols % bs == 0, f"ncols {ncols} not divisible by block size {bs} for type {ttype}"
    return (ncols // bs) * bb


def read_gguf_index(path: pathlib.Path) -> tuple[int, dict[str, tuple[tuple[int, ...], int, int]]]:
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"not a GGUF file: {magic!r}"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))

        def rstr() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8")

        def skip_val(t: int) -> None:
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t in sizes:
                f.seek(sizes[t], 1)
            elif t == 8:
                ln = struct.unpack("<Q", f.read(8))[0]
                f.seek(ln, 1)
            elif t == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                if et in sizes:
                    f.seek(sizes[et] * ln, 1)
                else:
                    for _ in range(ln):
                        skip_val(et)
            else:
                raise ValueError(f"unsupported GGUF KV type {t}")

        alignment = 32
        for _ in range(nkv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(vt)

        tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(nt):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, off)

        pos = f.tell()
        data_start = (pos + alignment - 1) // alignment * alignment
        return data_start, tensors


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(f"Usage: {sys.argv[0]} <quant.gguf> <base_mistral5_mxfp4.basalt> <out.basalt>")
    gguf_path = pathlib.Path(sys.argv[1])
    base_path = pathlib.Path(sys.argv[2])
    out_path = pathlib.Path(sys.argv[3])

    t0 = time.monotonic()
    print(f"[1/3] Reading GGUF index: {gguf_path.name} ...", flush=True)
    data_start, g_tensors = read_gguf_index(gguf_path)

    # Collect sorted MoE block numbers that have ffn_up_exps and ffn_down_exps
    blk_ids = sorted(
        int(k.split(".")[1])
        for k in g_tensors
        if k.startswith("blk.") and k.endswith(".ffn_up_exps.weight")
    )
    print(f"  Found {len(blk_ids)} MoE expert layers in GGUF: {blk_ids[:5]} ... {blk_ids[-3:]}", flush=True)
    assert len(blk_ids) == 28, f"expected 28 routed layers, got {len(blk_ids)}"

    mf = ModelFile(str(base_path))
    base_layout_lines = [
        ln.strip()
        for ln in mf.read("experts.layout").decode("utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(base_layout_lines) == 29, f"expected 29 base expert layers (28+MTP), got {len(base_layout_lines)}"
    # Layer 28 is MTP (kept from base MXFP4 pack)
    mtp_parts = base_layout_lines[28].split()
    mtp_gu, mtp_dt, mtp_off, mtp_blob = int(mtp_parts[1]), int(mtp_parts[2]), int(mtp_parts[3]), int(mtp_parts[4])
    base_exp_off, base_exp_sz, _ = mf.sections["experts"]

    # Precompute new experts.layout
    layout_rows = []
    cur_off = 0
    layer_specs = []
    for ml, bid in enumerate(blk_ids):
        up_name = f"blk.{bid}.ffn_up_exps.weight"
        dn_name = f"blk.{bid}.ffn_down_exps.weight"
        up_dims, up_type, up_off = g_tensors[up_name]
        dn_dims, dn_type, dn_off = g_tensors[dn_name]
        lt, ff, ne = up_dims[0], up_dims[1], up_dims[2]
        assert dn_dims[0] == ff and dn_dims[1] == lt and dn_dims[2] == ne, (up_dims, dn_dims)
        assert ne == 512 and lt == 768 and ff == 4096, (up_dims, dn_dims)
        up_bytes = ff * row_bytes(up_type, lt)
        dn_bytes = lt * row_bytes(dn_type, ff)
        blob_bytes = up_bytes + dn_bytes
        layout_rows.append((ml, up_type, dn_type, cur_off, blob_bytes))
        layer_specs.append((ml, up_off, up_bytes, dn_off, dn_bytes, ne))
        cur_off += blob_bytes * ne

    # Append MTP layer 28 (exact MXFP4 bytes copied from base pack)
    layout_rows.append((28, mtp_gu, mtp_dt, cur_off, mtp_blob))
    total_exp_bytes = cur_off + mtp_blob * 512
    print(f"  New experts section size: {total_exp_bytes / (1<<30):.2f} GiB (base was {base_exp_sz / (1<<30):.2f} GiB)", flush=True)

    layout_text = [
        f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert 512, total {total_exp_bytes}; blob [up | down], no gate)"
    ]
    for ml, gu, dt, off, bb in layout_rows:
        layout_text.append(f"{ml} {gu} {dt} {off} {bb}")
    layout_bytes = ("\n".join(layout_text) + "\n").encode("utf-8")

    print(f"[2/3] Writing new pack: {out_path} ...", flush=True)
    tmp_path = out_path.with_suffix(".basalt.tmp")
    base_order = [n for n, _ in sorted(mf.sections.items(), key=lambda x: x[1][0])]
    w = ModelWriter(str(tmp_path))
    for sec_name in base_order:
        if sec_name == "experts":
            print(f"  pack section experts                  ({total_exp_bytes/1e9:7.2f} GB)", flush=True)
            def gen_experts():
                with open(gguf_path, "rb") as gf, open(base_path, "rb") as bf:
                    for ml, up_off, up_bytes, dn_off, dn_bytes, ne in layer_specs:
                        gf.seek(data_start + up_off)
                        up_all = gf.read(up_bytes * ne)
                        assert len(up_all) == up_bytes * ne, f"short read up layer {ml}"
                        gf.seek(data_start + dn_off)
                        dn_all = gf.read(dn_bytes * ne)
                        assert len(dn_all) == dn_bytes * ne, f"short read down layer {ml}"
                        mv_up = memoryview(up_all)
                        mv_dn = memoryview(dn_all)
                        buf = bytearray((up_bytes + dn_bytes) * ne)
                        pos = 0
                        for e in range(ne):
                            buf[pos : pos + up_bytes] = mv_up[e * up_bytes : (e + 1) * up_bytes]
                            pos += up_bytes
                            buf[pos : pos + dn_bytes] = mv_dn[e * dn_bytes : (e + 1) * dn_bytes]
                            pos += dn_bytes
                        if (ml + 1) % 7 == 0 or ml == 0:
                            print(f"    packed layer {ml:2d}/27 ({time.monotonic()-t0:.1f}s)", flush=True)
                        yield bytes(buf)
                    bf.seek(base_exp_off + mtp_off)
                    left = mtp_blob * 512
                    while left > 0:
                        chunk = bf.read(min(COPY_CHUNK, left))
                        if not chunk:
                            raise RuntimeError("short read copying MTP experts")
                        left -= len(chunk)
                        yield chunk
            w.add_chunks("experts", gen_experts())
        elif sec_name == "experts.layout":
            w.add_bytes("experts.layout", layout_bytes)
        else:
            sec_off, sec_sz, _ = mf.sections[sec_name]
            print(f"  copy section {sec_name:24s} ({sec_sz/1e6:7.1f} MB)", flush=True)
            def copy_gen(off=sec_off, sz=sec_sz, nm=sec_name):
                with open(base_path, "rb") as bf:
                    bf.seek(off)
                    left = sz
                    while left > 0:
                        chunk = bf.read(min(COPY_CHUNK, left))
                        if not chunk:
                            raise RuntimeError(f"short read copying {nm}")
                        left -= len(chunk)
                        yield chunk
            w.add_chunks(sec_name, copy_gen())

    w.close()
    tmp_path.replace(out_path)
    print(f"[3/3] DONE in {time.monotonic()-t0:.1f}s -> {out_path} ({out_path.stat().st_size / (1<<30):.2f} GiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
