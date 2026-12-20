#!/usr/bin/env python3
"""Splice EXL3 mul1 routed experts from a safetensors checkpoint into a base Mistral 5 .basalt pack.

Preserves the base pack's `gguf` section (zero-copy streamed, SHA-256 asserted identical to base),
`tokenizer/*`, and any other extra sections. Replaces `experts` and `experts.layout` with gateless
EXL3 mul1 blobs:
    [up_om | down_om | suh_up | svh_up | zeros(2*(ne+nf)) | suh_down | svh_down]
and verifies all 28 trunk MoE layers' (+ MTP when converted) `router_biases` match the base pack.

Usage:
    python3 tools/convert/splice_mistral5_exl3.py \
        --base /path/to/Mistral-5-Nano-Preview-MXFP4.basalt \
        --exl3 /path/to/turboderp-sc360 \
        --out  /path/to/Mistral-5-Nano-Preview-EXL3-sc360.basalt \
        [--keep-base-mtp] [--workers 6] [--name "..."] [--force]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import pathlib
import struct
import sys
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import model_file  # noqa: E402
from model_sections import publish_pack, stage_pack  # noqa: E402

EXL3_TYPE_BASE = 160
SUPPORTED_K2 = frozenset({2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16})
EXL3_MUL1_CODEBOOK = 0x83DCD12D
MXFP4_TYPE = 39
ROUTER_BIAS_ATOL = 2e-2
ROUTER_BIAS_RTOL = 2e-2
EXPERT_BATCH = 32


class SpliceError(RuntimeError):
    """Hard validation error while splicing EXL3 experts into a Mistral 5 pack."""


def parse_layer_pattern(pattern: str) -> list[tuple[int, int]]:
    """Return [(megatron_moe_idx, hf_moe_idx), ...] derived from `mistral5.layer_pattern`."""
    mixer_idx = -1
    pairs: list[tuple[int, int]] = []
    for i, c in enumerate(pattern):
        if c in ("M", "*"):
            mixer_idx += 1
        elif c == "E":
            if mixer_idx < 0:
                raise SpliceError(f"layer_pattern has 'E' before any mixer at index {i}: {pattern}")
            pairs.append((i - 1, mixer_idx))
        elif c != "-":
            raise SpliceError(f"layer_pattern has unexpected char {c!r} at index {i}: {pattern}")
    if not pairs:
        raise SpliceError(f"layer_pattern has no MoE layers: {pattern}")
    return pairs


def load_safetensors_index(exl3_dir: pathlib.Path) -> tuple[dict[str, tuple[pathlib.Path, int, dict[str, Any]]], dict[str, int]]:
    """Return (tensor_map, file_sizes) where tensor_map[key] = (path, data_base_off, info)."""
    index_path = exl3_dir / "model.safetensors.index.json"
    if index_path.is_file():
        wmap = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(wmap.values()))
    else:
        single = sorted(p.name for p in exl3_dir.glob("*.safetensors"))
        if len(single) != 1:
            raise SpliceError(f"{exl3_dir}: expected model.safetensors.index.json or one .safetensors file")
        wmap = None
        shard_names = single

    tensor_map: dict[str, tuple[pathlib.Path, int, dict[str, Any]]] = {}
    file_sizes: dict[str, int] = {}
    for name in shard_names:
        path = exl3_dir / name
        if not path.is_file():
            raise SpliceError(f"missing safetensors shard: {path}")
        fsize = path.stat().st_size
        file_sizes[name] = fsize
        if fsize < 8:
            raise SpliceError(f"truncated safetensors shard: {path}")
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if 8 + hdr_len > fsize:
                raise SpliceError(f"invalid safetensors header length in {path}")
            hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
        for key, info in hdr.items():
            if key == "__metadata__":
                continue
            o0, o1 = info["data_offsets"]
            if o0 < 0 or o1 < o0 or data_base + o1 > fsize:
                raise SpliceError(f"{path}:{key}: out-of-bounds data_offsets [{o0}, {o1}] (file size {fsize})")
            if wmap is not None and wmap.get(key) not in (None, name):
                raise SpliceError(f"{key}: index points to {wmap[key]}, found in {name}")
            if key in tensor_map:
                raise SpliceError(f"duplicate tensor key across shards: {key}")
            tensor_map[key] = (path, data_base, info)
    if wmap is not None:
        missing = [k for k in wmap if k not in tensor_map]
        if missing:
            raise SpliceError(f"missing {len(missing)} keys listed in index.json (first: {missing[0]})")
    return tensor_map, file_sizes


def read_st_bytes(entry: tuple[pathlib.Path, int, dict[str, Any]]) -> bytes:
    path, base, info = entry
    o0, o1 = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + o0)
        buf = f.read(o1 - o0)
    if len(buf) != o1 - o0:
        raise SpliceError(f"short read on {path} at {base + o0}")
    return buf


def decode_float_vec(raw: bytes, dtype: str, name: str) -> np.ndarray:
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4")
    elif dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    else:
        raise SpliceError(f"{name}: unsupported router_biases dtype {dtype!r}")
    if not np.isfinite(arr).all():
        raise SpliceError(f"{name}: router_biases contains non-finite values")
    return arr


_WORKER_TMAP: dict[str, tuple[pathlib.Path, int, dict[str, Any]]] | None = None


def _pack_expert_batch(args: tuple[int, int, int, int, list[tuple[str, str]]]) -> bytes:
    ne, nf, ku, kd, prefixes = args
    tmap = _WORKER_TMAP
    assert tmap is not None
    up_words = ku * 8
    dn_words = kd * 8
    up_bytes = ne * nf * ku // 16
    dn_bytes = nf * ne * kd // 16
    zero_vec = bytes(2 * (ne + nf))
    out = bytearray()
    fh_cache: dict[pathlib.Path, Any] = {}

    def get(key: str) -> tuple[bytes, dict[str, Any]]:
        if key not in tmap:
            raise SpliceError(f"missing EXL3 tensor: {key}")
        path, base, info = tmap[key]
        fh = fh_cache.get(path)
        if fh is None:
            fh = open(path, "rb")
            fh_cache[path] = fh
        o0, o1 = info["data_offsets"]
        fh.seek(base + o0)
        buf = fh.read(o1 - o0)
        if len(buf) != o1 - o0:
            raise SpliceError(f"short read on {key} ({path})")
        return buf, info

    try:
        for p1, p2 in prefixes:
            # mul1 codebook check
            for p in (p1, p2):
                mb, mi = get(p + "mul1")
                if mi["dtype"] != "I32" or mi["shape"] not in ([], [1]) or len(mb) != 4:
                    raise SpliceError(f"{p}mul1: expected I32 scalar, got {mi['dtype']} {mi['shape']}")
                val = struct.unpack("<I", mb)[0]
                if val != EXL3_MUL1_CODEBOOK:
                    raise SpliceError(f"{p}mul1: codebook {val:#x} != expected mul1 {EXL3_MUL1_CODEBOOK:#x}")

            t1, t1i = get(p1 + "trellis")
            s1, s1i = get(p1 + "suh")
            v1, v1i = get(p1 + "svh")
            t2, t2i = get(p2 + "trellis")
            s2, s2i = get(p2 + "suh")
            v2, v2i = get(p2 + "svh")

            if t1i["dtype"] != "I16" or t1i["shape"] != [ne // 16, nf // 16, up_words] or len(t1) != up_bytes:
                raise SpliceError(f"{p1}trellis: bad {t1i['dtype']} {t1i['shape']} (expected I16 [{ne//16}, {nf//16}, {up_words}])")
            if t2i["dtype"] != "I16" or t2i["shape"] != [nf // 16, ne // 16, dn_words] or len(t2) != dn_bytes:
                raise SpliceError(f"{p2}trellis: bad {t2i['dtype']} {t2i['shape']} (expected I16 [{nf//16}, {ne//16}, {dn_words}])")

            for name, raw, info, expect_len in (
                (p1 + "suh", s1, s1i, ne),
                (p1 + "svh", v1, v1i, nf),
                (p2 + "suh", s2, s2i, nf),
                (p2 + "svh", v2, v2i, ne),
            ):
                if info["dtype"] != "F16" or info["shape"] != [expect_len] or len(raw) != expect_len * 2:
                    raise SpliceError(f"{name}: expected F16 [{expect_len}], got {info['dtype']} {info['shape']}")
                if not np.isfinite(np.frombuffer(raw, dtype="<f2")).all():
                    raise SpliceError(f"{name}: contains non-finite F16 values")

            a1 = np.frombuffer(t1, dtype="<u2").reshape(ne // 16, nf // 16, up_words)
            a2 = np.frombuffer(t2, dtype="<u2").reshape(nf // 16, ne // 16, dn_words)
            out.extend(np.ascontiguousarray(a1.transpose(1, 0, 2)).tobytes())
            out.extend(np.ascontiguousarray(a2.transpose(1, 0, 2)).tobytes())
            out.extend(s1)
            out.extend(v1)
            out.extend(zero_vec)
            out.extend(s2)
            out.extend(v2)
    finally:
        for fh in fh_cache.values():
            fh.close()
    return bytes(out)


def check_base_layout(mf: model_file.ModelFile, n_layers: int) -> list[tuple[int, int, int, int, int]]:
    rows = []
    for line in mf.read("experts.layout").decode("utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 5:
            raise SpliceError(f"base experts.layout: bad line {line!r}")
        rows.append(tuple(int(x) for x in parts))
    if len(rows) != n_layers:
        raise SpliceError(f"base experts.layout: {len(rows)} layers, expected {n_layers}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="Base Mistral 5 .basalt pack (e.g. MXFP4)")
    ap.add_argument("--exl3", required=True, help="Directory with ExLlamaV3 mul1 safetensors checkpoint")
    ap.add_argument("--out", required=True, help="Output .basalt pack path")
    ap.add_argument("--keep-base-mtp", action="store_true", help="Keep base pack's MTP experts untouched (e.g. MXFP4)")
    ap.add_argument("--workers", type=int, default=6, help="Worker processes for packing experts (default: 6)")
    ap.add_argument("--name", default=None, help="Override meta['name']")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output pack")
    args = ap.parse_args()

    t0 = time.time()
    base_path = pathlib.Path(args.base).resolve()
    exl3_dir = pathlib.Path(args.exl3).resolve()
    out_path = pathlib.Path(args.out).resolve()
    if out_path.exists() and not args.force:
        raise SpliceError(f"{out_path} exists (use --force to overwrite)")
    if out_path == base_path:
        raise SpliceError("--out must differ from --base")
    if args.workers < 1:
        raise SpliceError("--workers must be >= 1")

    # Optional config.json check
    qcfg = None
    cfg_path = exl3_dir / "config.json"
    if cfg_path.is_file():
        qcfg = json.loads(cfg_path.read_text(encoding="utf-8")).get("quantization_config") or {}
        if qcfg.get("quant_method") != "exl3" or qcfg.get("codebook", "mul1") != "mul1":
            raise SpliceError(f"{cfg_path}: not an EXL3 mul1 checkpoint ({qcfg})")

    mf = model_file.ModelFile(str(base_path))
    meta = json.loads(mf.read("meta"))
    if meta.get("arch") != "mistral5":
        raise SpliceError(f"{base_path}: arch is {meta.get('arch')!r}, expected 'mistral5'")
    kv = meta["gguf_kv"]
    ne = int(kv["mistral5.expert_latent_length"])
    nf = int(kv["mistral5.expert_feed_forward_length"])
    n_expert = int(kv["mistral5.expert_count"])
    has_mtp = int(kv.get("mistral5.nextn_predict_layers", 0)) > 0
    layer_pairs = parse_layer_pattern(kv["mistral5.layer_pattern"])
    n_moe = len(layer_pairs)
    total_layers = n_moe + (1 if has_mtp else 0)
    if ne % 128 or nf % 128:
        raise SpliceError(f"expert shape {ne}x{nf} must be multiples of 128")

    base_layout = check_base_layout(mf, total_layers)
    print(f"Base pack: {base_path.name} ({meta.get('name')}), {n_moe} trunk MoE + {'1 MTP' if has_mtp else '0 MTP'}, "
          f"{n_expert} experts x ({ne} -> {nf})", flush=True)

    tmap, _ = load_safetensors_index(exl3_dir)
    print(f"EXL3 index: {len(tmap)} tensors from {exl3_dir.name} ({time.time() - t0:.1f}s)", flush=True)

    # Mandatory router_biases cross-check across all 28 trunk MoE layers (+ MTP unless --keep-base-mtp).
    gf, goff, gsize = mf.at("gguf")
    base_gguf_sha = None
    for n, pt, off, sz, dig in getattr(mf, "table", []):
        if n == "gguf":
            base_gguf_sha = dig
            break
    # Fallback: read from mf.entries/header directly
    if base_gguf_sha is None:
        with open(base_path, "rb") as fb:
            head = fb.read(model_file.HEADER_BYTES)
        _, _, nsec, _, _, _, _, _ = model_file.HEADER.unpack_from(head, 0)
        for i in range(nsec):
            nm, off, sz, dig, pt, _ = model_file.ENTRY.unpack_from(head, model_file.HEADER.size + i * model_file.ENTRY.size)
            if nm.rstrip(b"\0").decode() == "gguf":
                base_gguf_sha = dig
                break
    assert base_gguf_sha is not None, "could not locate base gguf SHA-256"

    max_rb_diff = 0.0
    rb_diffs: list[dict[str, Any]] = []
    check_list = [(li, f"blk.{meg_i}.moe_router_bias", f"model.language_model.layers.{hf_i}.ffn.router_biases")
                  for li, (meg_i, hf_i) in enumerate(layer_pairs)]
    if has_mtp and not args.keep_base_mtp:
        check_list.append((n_moe, "mtp.moe_router_bias", "mtp.layers.0.ffn.router_biases"))

    with open(gf, "rb") as fg:
        for li, bkey, skey in check_list:
            if bkey not in meta["tensors"]:
                raise SpliceError(f"base meta lacks tensor {bkey}")
            if skey not in tmap:
                raise SpliceError(f"EXL3 checkpoint lacks tensor {skey}")
            ti = meta["tensors"][bkey]
            if ti["bytes"] != n_expert * 4:
                raise SpliceError(f"{bkey}: expected {n_expert * 4} bytes (F32[{n_expert}]), got {ti['bytes']}")
            fg.seek(goff + ti["offset"])
            bv = np.frombuffer(fg.read(ti["bytes"]), dtype="<f4")
            raw = read_st_bytes(tmap[skey])
            sv = decode_float_vec(raw, tmap[skey][2]["dtype"], skey)
            if bv.shape != sv.shape:
                raise SpliceError(f"layer {li}: router_biases shape mismatch {bv.shape} vs {sv.shape}")
            diff = float(np.max(np.abs(bv - sv)))
            max_rb_diff = max(max_rb_diff, diff)
            rb_diffs.append({"layer": li, "max_abs_diff": diff})
            if not np.allclose(bv, sv, atol=ROUTER_BIAS_ATOL, rtol=ROUTER_BIAS_RTOL):
                raise SpliceError(
                    f"layer {li} router_biases MISMATCH ({bkey} vs {skey}): max_abs_diff={diff:.6g} "
                    f"(atol={ROUTER_BIAS_ATOL}, rtol={ROUTER_BIAS_RTOL})"
                )
    print(f"router_biases cross-check PASSED across {len(check_list)} layers (max_abs_diff={max_rb_diff:.3e})", flush=True)

    # Probe uniform (ku, kd) per layer and validate all expert keys exist.
    vec_bytes = 6 * (ne + nf)
    layer_specs: list[dict[str, Any]] = []
    cur_off = 0
    for li, (meg_i, hf_i) in enumerate(layer_pairs):
        ku = kd = None
        ex_prefixes: list[tuple[str, str]] = []
        for e in range(n_expert):
            p1 = f"model.language_model.layers.{hf_i}.ffn.experts.{e}.w1."
            p2 = f"model.language_model.layers.{hf_i}.ffn.experts.{e}.w2."
            for p, role, kin, kout in ((p1, "w1", ne, nf), (p2, "w2", nf, ne)):
                tk = p + "trellis"
                if tk not in tmap:
                    raise SpliceError(f"missing {tk}")
                info = tmap[tk][2]
                sh = info["shape"]
                if info["dtype"] != "I16" or len(sh) != 3 or sh[:2] != [kin // 16, kout // 16] or sh[2] % 8 != 0:
                    raise SpliceError(f"{tk}: bad {info['dtype']} {sh}")
                k2 = sh[2] // 8
                if k2 not in SUPPORTED_K2:
                    raise SpliceError(f"{tk}: unsupported EXL3 k2={k2} ({k2/2} bpw)")
                if role == "w1":
                    if ku is None:
                        ku = k2
                    elif ku != k2:
                        raise SpliceError(f"layer {li}: non-uniform w1 k2 ({ku} vs {k2}) at expert {e}")
                else:
                    if kd is None:
                        kd = k2
                    elif kd != k2:
                        raise SpliceError(f"layer {li}: non-uniform w2 k2 ({kd} vs {k2}) at expert {e}")
            ex_prefixes.append((p1, p2))
        assert ku is not None and kd is not None
        blob_bytes = ne * nf * ku // 16 + nf * ne * kd // 16 + vec_bytes
        layer_specs.append({
            "layer": li, "mode": "exl3", "gu_type": EXL3_TYPE_BASE + ku, "d_type": EXL3_TYPE_BASE + kd,
            "ku": ku, "kd": kd, "offset": cur_off, "blob_bytes": blob_bytes, "prefixes": ex_prefixes,
        })
        cur_off += blob_bytes * n_expert

    if has_mtp:
        if args.keep_base_mtp:
            _, b_gu, b_dt, b_off, b_bytes = base_layout[n_moe]
            if b_gu != MXFP4_TYPE or b_dt != MXFP4_TYPE:
                raise SpliceError(f"--keep-base-mtp expects MXFP4 base MTP, got {b_gu}/{b_dt}")
            layer_specs.append({
                "layer": n_moe, "mode": "base", "gu_type": b_gu, "d_type": b_dt,
                "offset": cur_off, "blob_bytes": b_bytes, "base_offset": b_off,
            })
            cur_off += b_bytes * n_expert
        else:
            ku = kd = None
            ex_prefixes = []
            for e in range(n_expert):
                p1 = f"mtp.layers.0.ffn.experts.{e}.w1."
                p2 = f"mtp.layers.0.ffn.experts.{e}.w2."
                for p, role, kin, kout in ((p1, "w1", ne, nf), (p2, "w2", nf, ne)):
                    tk = p + "trellis"
                    if tk not in tmap:
                        raise SpliceError(f"missing {tk}")
                    info = tmap[tk][2]
                    sh = info["shape"]
                    if info["dtype"] != "I16" or len(sh) != 3 or sh[:2] != [kin // 16, kout // 16] or sh[2] % 8 != 0:
                        raise SpliceError(f"{tk}: bad {info['dtype']} {sh}")
                    k2 = sh[2] // 8
                    if k2 not in SUPPORTED_K2:
                        raise SpliceError(f"{tk}: unsupported MTP EXL3 k2={k2}")
                    if role == "w1":
                        ku = k2 if ku is None else ku
                        if ku != k2:
                            raise SpliceError(f"MTP: non-uniform w1 k2 ({ku} vs {k2})")
                    else:
                        kd = k2 if kd is None else kd
                        if kd != k2:
                            raise SpliceError(f"MTP: non-uniform w2 k2 ({kd} vs {k2})")
                ex_prefixes.append((p1, p2))
            assert ku is not None and kd is not None
            blob_bytes = ne * nf * ku // 16 + nf * ne * kd // 16 + vec_bytes
            layer_specs.append({
                "layer": n_moe, "mode": "exl3", "gu_type": EXL3_TYPE_BASE + ku, "d_type": EXL3_TYPE_BASE + kd,
                "ku": ku, "kd": kd, "offset": cur_off, "blob_bytes": blob_bytes, "prefixes": ex_prefixes,
            })
            cur_off += blob_bytes * n_expert

    total_experts_bytes = cur_off
    layout_lines = [
        f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {total_experts_bytes}; "
        f"EXL3 blob [up | down | suh_up svh_up 0 0 suh_down svh_down], no gate)\n"
    ]
    for sp in layer_specs:
        layout_lines.append(f"{sp['layer']} {sp['gu_type']} {sp['d_type']} {sp['offset']} {sp['blob_bytes']}\n")
    layout_bytes = "".join(layout_lines).encode("utf-8")

    # Summary of layer rates
    trunk_rates = sorted({(sp["gu_type"], sp["d_type"]) for sp in layer_specs[:n_moe]})
    mtp_desc = (f"MTP={layer_specs[n_moe]['gu_type']}/{layer_specs[n_moe]['d_type']}({layer_specs[n_moe]['mode']})"
                if has_mtp else "no MTP")
    print(f"Plan: trunk types={trunk_rates}, {mtp_desc}, total experts={total_experts_bytes / (1<<30):.2f} GiB", flush=True)

    # Set up worker pool with fork-inherited read-only tmap.
    global _WORKER_TMAP
    _WORKER_TMAP = tmap
    ef_base, eoff_base, _ = mf.at("experts")

    def stream_experts():
        ctx = multiprocessing.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            for sp in layer_specs:
                lt0 = time.time()
                if sp["mode"] == "base":
                    need = sp["blob_bytes"] * n_expert
                    with open(ef_base, "rb") as fe:
                        fe.seek(eoff_base + sp["base_offset"])
                        left = need
                        while left > 0:
                            chunk = fe.read(min(left, 64 << 20))
                            if not chunk:
                                raise SpliceError("short read copying base MTP experts")
                            left -= len(chunk)
                            yield chunk
                    print(f"  layer {sp['layer']:2d}: copied base MXFP4 ({need / (1<<20):.1f} MiB, {time.time() - lt0:.1f}s)", flush=True)
                    continue
                prefixes = sp["prefixes"]
                batches = [(ne, nf, sp["ku"], sp["kd"], prefixes[i:i + EXPERT_BATCH])
                           for i in range(0, n_expert, EXPERT_BATCH)]
                for bbytes in pool.map(_pack_expert_batch, batches):
                    yield bbytes
                print(f"  layer {sp['layer']:2d}: EXL3 gu={sp['gu_type']} d={sp['d_type']} "
                      f"({sp['ku']/2:.1f}/{sp['kd']/2:.1f} bpw, {sp['blob_bytes'] * n_expert / (1<<20):.1f} MiB, "
                      f"{time.time() - lt0:.1f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial, w = stage_pack(out_path)
    try:
        # Copy all non-replaced sections (tokenizer/* and any extra sections).
        replaced = {"experts", "experts.layout", "gguf", "meta"}
        for sec in mf.names():
            if sec in replaced:
                continue
            sf, soff, ssize = mf.at(sec)
            w.add_file(sec, sf, offset=soff, size=ssize)

        # Write spliced experts and layout.
        written = w.add_chunks("experts", stream_experts())
        if written != total_experts_bytes:
            raise SpliceError(f"experts bytes written {written} != expected {total_experts_bytes}")
        w.add_bytes("experts.layout", layout_bytes)

        # Zero-copy stream gguf section and assert SHA-256 matches base.
        print(f"Copying gguf section ({gsize / (1<<30):.2f} GiB)...", flush=True)
        gt0 = time.time()
        w.add_file("gguf", gf, offset=goff, size=gsize)
        gguf_entry = next(e for e in w.entries if e[0] == "gguf")
        if gguf_entry[3] != base_gguf_sha:
            raise SpliceError(f"gguf SHA-256 mismatch! base={base_gguf_sha.hex()} out={gguf_entry[3].hex()}")
        print(f"gguf copied & SHA-256 verified identical ({time.time() - gt0:.1f}s)", flush=True)

        # Update meta JSON.
        new_meta = dict(meta)
        base_name = str(meta.get("name", "Mistral-5-Nano-Preview"))
        if args.name:
            new_meta["name"] = args.name
        else:
            stem = base_name.replace(" MXFP4", "")
            new_meta["name"] = f"{stem} EXL3-{exl3_dir.name}"
        new_meta["exl3_splice"] = {
            "tool": "tools/convert/splice_mistral5_exl3.py",
            "base_pack": str(base_path),
            "exl3_dir": str(exl3_dir),
            "keep_base_mtp": bool(args.keep_base_mtp),
            "router_biases_max_abs_diff": max_rb_diff,
            "layers": [
                {"layer": sp["layer"], "mode": sp["mode"], "gu_type": sp["gu_type"], "d_type": sp["d_type"], "blob_bytes": sp["blob_bytes"]}
                for sp in layer_specs
            ],
            "quantization_config": qcfg,
        }
        w.add_bytes("meta", json.dumps(new_meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        publish_pack(partial, out_path, args.force)
    except BaseException:
        try:
            w.f.close()
        except Exception:
            pass
        if partial.exists():
            os.unlink(partial)
        raise

    print(f"Done in {time.time() - t0:.1f}s: {out_path} ({out_path.stat().st_size / (1<<30):.2f} GiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
