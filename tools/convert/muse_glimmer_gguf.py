from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import time

import numpy as np

import hy4flash_bf16 as H
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import tokenizer as tok_mod  # noqa: E402
from gguf_reader import GGUFFile, TensorInfo  # noqa: E402
from model_file import Stream, TENSOR_ALIGN  # noqa: E402

ARCH = "muse_glimmer"
TYPE_ID = {"F32": 0, "Q8_0": 8, "BF16": 30, "NVFP4": 40, "F8_E4M3": 44, "NVFP4_PLANES": 45}
ROW_CHUNK = 1024


def _f32_to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    lsb = (u >> 16) & 1
    rounded = u + np.uint32(0x7FFF) + lsb
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = (rounded >> 16).astype("<u2")
    if is_nan.any():
        out = np.where(is_nan, ((u >> 16) | np.uint32(0x0040)).astype("<u2"), out)
    return out


def q8_0_to_bf16(raw: bytes | memoryview) -> bytes:
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size % 34 != 0:
        raise S.ConvertError(f"Q8_0 byte count {arr.size} is not a multiple of 34")
    blocks = arr.reshape(-1, 34)
    scales = blocks[:, :2].copy().view("<f2").astype(np.float32)
    quants = blocks[:, 2:].view(np.int8).astype(np.float32)
    return _f32_to_bf16(quants * scales).tobytes()


def nvfp4_blocks_to_planes(raw: bytes | memoryview, src_rows: int, pad_rows: int, src_k: int,
                           col_offset: int = 0, dst_k: int | None = None) -> bytes:
    if dst_k is None:
        dst_k = src_k
    if src_k % 64 or dst_k % 64 or col_offset % 64 or pad_rows % 128 or pad_rows < src_rows:
        raise S.ConvertError(f"bad NVFP4_PLANES geometry: src=({src_rows},{src_k}) pad={pad_rows} slice=({col_offset},{dst_k})")
    src_nb = src_k // 64
    dst_nb = dst_k // 64
    b0 = col_offset // 64
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(src_rows, src_nb, 36)[:, b0:b0 + dst_nb, :]
    sc = blk[:, :, :4].reshape(src_rows, dst_k // 16)
    qs = blk[:, :, 4:].reshape(src_rows, dst_nb, 4, 8)
    even = qs[:, :, :, 0::2]
    odd = qs[:, :, :, 1::2]
    lo = (even & np.uint8(0x0F)) | ((odd & np.uint8(0x0F)) << np.uint8(4))
    hi = (even >> np.uint8(4)) | (odd & np.uint8(0xF0))
    codes = np.concatenate((lo, hi), axis=-1).reshape(src_rows, dst_k // 2)
    if pad_rows > src_rows:
        pad_c = np.zeros((pad_rows, dst_k // 2), dtype=np.uint8)
        pad_c[:src_rows] = codes
        codes = pad_c
        pad_s = np.zeros((pad_rows, dst_k // 16), dtype=np.uint8)
        pad_s[:src_rows] = sc
        sc = pad_s
    tiled = sc.reshape(pad_rows // 128, 4, 32, dst_nb, 4).transpose(0, 3, 2, 1, 4)
    return np.ascontiguousarray(codes).tobytes() + np.ascontiguousarray(tiled).tobytes()


def _stream_q8_to_bf16(path: str, offset: int, rows: int, cols: int) -> Stream:
    row_src = (cols // 32) * 34
    total = rows * cols * 2
    def gen():
        for r0 in range(0, rows, ROW_CHUNK):
            nr = min(ROW_CHUNK, rows - r0)
            raw = H.pread(path, offset + r0 * row_src, nr * row_src)
            yield q8_0_to_bf16(raw)
    return Stream(total, gen())


def _stream_nvfp4_planes(path: str, offset: int, src_rows: int, pad_rows: int, src_k: int,
                         col_offset: int, dst_k: int) -> Stream:
    total = (pad_rows * dst_k // 64) * 36
    def gen():
        raw = H.pread(path, offset, src_rows * (src_k // 64) * 36)
        yield nvfp4_blocks_to_planes(raw, src_rows, pad_rows, src_k, col_offset, dst_k)
    return Stream(total, gen())


def _stream_raw(path: str, offset: int, nbytes: int) -> Stream:
    def gen():
        step = 64 << 20
        for o in range(0, nbytes, step):
            yield bytes(H.pread(path, offset + o, min(step, nbytes - o)))
    return Stream(nbytes, gen())


def _stream_slice_rows(path: str, offset: int, rows: int, row_bytes: int, col_off: int, slice_bytes: int) -> Stream:
    def gen():
        chunk_rows = max(1, (16 << 20) // max(row_bytes, 1))
        for r0 in range(0, rows, chunk_rows):
            nr = min(chunk_rows, rows - r0)
            raw = H.pread(path, offset + r0 * row_bytes, nr * row_bytes)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(nr, row_bytes)
            yield np.ascontiguousarray(arr[:, col_off:col_off + slice_bytes]).tobytes()
    return Stream(rows * slice_bytes, gen())


def _map_kv(main_kv: dict, dflash_kv: dict | None, name: str) -> dict:
    kv: dict = {}
    for k, v in main_kv.items():
        if k.startswith("general.tensor_extra"):
            continue
        if k == "general.architecture":
            kv[k] = ARCH
            continue
        if k.startswith("muse-glimmer."):
            kv[f"{ARCH}.{k[len('muse-glimmer.'):]}"] = v
            continue
        kv[k] = v
    kv["general.name"] = name
    if dflash_kv is not None:
        raw_targets = dflash_kv.get("dflash.target_layers")
        if not isinstance(raw_targets, list) or not raw_targets:
            raise S.ConvertError("dflash GGUF missing dflash.target_layers")
        kv[f"{ARCH}.dflash.target_layers"] = [int(x) - 1 for x in raw_targets]
        mapping = {
            "block_count": "dflash.block_count",
            "block_size": "dflash.block_size",
            "mask_token_id": "tokenizer.ggml.mask_token_id",
            "conv_kernel": "dflash.conv_kernel_size",
            "conv_group": "dflash.conv_group_size",
            "selector_rank": "dflash.selector_rank",
            "selector_top_k": "dflash.selector_top_k",
            "sliding_window": "dflash.attention.sliding_window",
            "attention.head_count": "dflash.attention.head_count",
            "attention.head_count_kv": "dflash.attention.head_count_kv",
            "attention.key_length": "dflash.attention.key_length",
            "feed_forward_length": "dflash.feed_forward_length",
            "rope.freq_base": "dflash.rope.freq_base",
            "attention.layer_norm_rms_epsilon": "dflash.attention.layer_norm_rms_epsilon",
        }
        for dst, src in mapping.items():
            if src not in dflash_kv:
                raise S.ConvertError(f"dflash GGUF missing {src}")
            kv[f"{ARCH}.dflash.{dst}"] = dflash_kv[src]
    return kv


def _dflash_dst_name(name: str) -> str:
    dst = f"dflash.{name}"
    dst = dst.replace(".ffn_norm.weight", ".post_attention_norm.weight", 1)
    dst = dst.replace(".attn_conv_base", ".attn_conv.base", 1)
    dst = dst.replace(".ffn_conv_base", ".ffn_conv.base", 1)
    dst = dst.replace(".attn_conv_proj.weight", ".attn_conv.weight", 1)
    dst = dst.replace(".ffn_conv_proj.weight", ".ffn_conv.weight", 1)
    return dst


def build(a, Job, source_paths, export_tokenizer, fingerprint, die) -> None:
    del export_tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        paths = source_paths(a.gguf)
    except S.ConvertError as e:
        die(str(e))
    shards = [GGUFFile(p) for p in paths]
    main_kv = shards[0].metadata
    src_arch = main_kv.get("general.architecture", "")
    if src_arch not in ("muse-glimmer", "muse_glimmer"):
        die(f"{paths[0].name}: expected muse-glimmer architecture, got {src_arch!r}")

    dflash_path = pathlib.Path(a.drafter) if getattr(a, "drafter", None) else None
    if dflash_path is not None and not dflash_path.is_file():
        die(f"missing --drafter: {dflash_path}")
    dflash = GGUFFile(dflash_path) if dflash_path is not None else None

    name = a.name or main_kv.get("general.name") or paths[0].stem
    try:
        kv = _map_kv(main_kv, dflash.metadata if dflash else None, name)
    except S.ConvertError as e:
        die(str(e))

    hidden = int(kv[f"{ARCH}.embedding_length"])
    entries: list[tuple[str, str, int, list[int], int, Stream | bytes]] = []

    for sh in shards:
        pstr = str(sh.path)
        for ti in sh.tensors:
            if ti.name.endswith(".input_scale"):
                continue
            foff = sh.data_start + ti.offset
            shape = [int(d) for d in ti.shape]
            while len(shape) > 1 and shape[-1] == 1:
                shape.pop()
            if ti.name == "token_embd.weight":
                if ti.type_name == "Q8_0":
                    cols, rows = shape[0], shape[1]
                    entries.append((ti.name, "BF16", TYPE_ID["BF16"], shape, rows * cols * 2,
                                    _stream_q8_to_bf16(pstr, foff, rows, cols)))
                elif ti.type_name == "BF16":
                    nb = ti.expected_bytes()
                    entries.append((ti.name, "BF16", TYPE_ID["BF16"], shape, nb, _stream_raw(pstr, foff, nb)))
                else:
                    die(f"token_embd.weight has unsupported type {ti.type_name}")
            elif ti.type_name == "NVFP4":
                k, rows = shape[0], shape[1]
                pad_rows = (rows + 127) // 128 * 128 if ti.name == "output.weight" else rows
                if pad_rows % 128:
                    die(f"{ti.name}: NVFP4 rows {rows} must be a multiple of 128")
                nb = (pad_rows * k // 64) * 36
                entries.append((ti.name, "NVFP4_PLANES", TYPE_ID["NVFP4_PLANES"], [k, pad_rows], nb,
                                _stream_nvfp4_planes(pstr, foff, rows, pad_rows, k, 0, k)))
            else:
                nb = ti.expected_bytes()
                entries.append((ti.name, ti.type_name, ti.type_id, shape, nb, _stream_raw(pstr, foff, nb)))

    if dflash is not None:
        dpstr = str(dflash.path)
        by_name: dict[str, TensorInfo] = {t.name: t for t in dflash.tensors}
        targets = kv[f"{ARCH}.dflash.target_layers"]
        fc_scale_ti = by_name.get("fc.scale")
        fc_scale_bytes = (bytes(H.pread(dpstr, dflash.data_start + fc_scale_ti.offset, fc_scale_ti.expected_bytes()))
                          if fc_scale_ti is not None else None)
        fixed = {
            "enc.output_norm.weight": "dflash.hidden_norm.weight",
            "output_norm.weight": "dflash.norm.weight",
            "selector_hidden.weight": "dflash.selector.hidden.weight",
            "selector_predecessor.weight": "dflash.selector.pred",
            "selector_successor.weight": "dflash.selector.succ",
        }
        for ti in dflash.tensors:
            foff = dflash.data_start + ti.offset
            shape = [int(d) for d in ti.shape]
            while len(shape) > 1 and shape[-1] == 1:
                shape.pop()
            if ti.name == "fc.weight":
                src_k, rows = shape[0], shape[1]
                n_taps = len(targets)
                if src_k != hidden * n_taps or rows != hidden:
                    die(f"unexpected dflash fc.weight shape {shape}, expected [{hidden * n_taps}, {hidden}]")
                if ti.type_name == "NVFP4":
                    if fc_scale_bytes is None:
                        die("dflash NVFP4 fc.weight requires fc.scale")
                    nb = (rows * hidden // 64) * 36
                    for j in range(n_taps):
                        entries.append((f"dflash.fc.{j}.weight", "NVFP4_PLANES", TYPE_ID["NVFP4_PLANES"], [hidden, hidden], nb,
                                        _stream_nvfp4_planes(dpstr, foff, rows, rows, src_k, j * hidden, hidden)))
                        entries.append((f"dflash.fc.{j}.scale", "F32", TYPE_ID["F32"], [1], 4, fc_scale_bytes))
                elif ti.type_name == "Q8_0":
                    if hidden % 32 != 0:
                        die(f"dflash Q8_0 fc.weight requires hidden ({hidden}) divisible by 32")
                    row_b = (src_k // 32) * 34
                    slice_b = (hidden // 32) * 34
                    for j in range(n_taps):
                        entries.append((f"dflash.fc.{j}.weight", "Q8_0", TYPE_ID["Q8_0"], [hidden, hidden], rows * slice_b,
                                        _stream_slice_rows(dpstr, foff, rows, row_b, j * slice_b, slice_b)))
                elif ti.type_name == "BF16":
                    row_b = src_k * 2
                    slice_b = hidden * 2
                    for j in range(n_taps):
                        entries.append((f"dflash.fc.{j}.weight", "BF16", TYPE_ID["BF16"], [hidden, hidden], rows * slice_b,
                                        _stream_slice_rows(dpstr, foff, rows, row_b, j * slice_b, slice_b)))
                elif ti.type_name == "F8_E4M3":
                    if fc_scale_bytes is None:
                        die("dflash F8_E4M3 fc.weight requires fc.scale")
                    for j in range(n_taps):
                        entries.append((f"dflash.fc.{j}.weight", "F8_E4M3", TYPE_ID["F8_E4M3"], [hidden, hidden], rows * hidden,
                                        _stream_slice_rows(dpstr, foff, rows, src_k, j * hidden, hidden)))
                        entries.append((f"dflash.fc.{j}.scale", "F32", TYPE_ID["F32"], [1], 4, fc_scale_bytes))
                else:
                    die(f"dflash fc.weight has unsupported type {ti.type_name} (expected NVFP4, Q8_0, BF16 or F8_E4M3)")
            elif ti.name == "fc.scale":
                continue
            elif ti.name in fixed:
                nb = ti.expected_bytes()
                entries.append((fixed[ti.name], ti.type_name, ti.type_id, shape, nb, _stream_raw(dpstr, foff, nb)))
            else:
                dst = _dflash_dst_name(ti.name)
                if ti.type_name == "NVFP4":
                    k, rows = shape[0], shape[1]
                    nb = (rows * k // 64) * 36
                    entries.append((dst, "NVFP4_PLANES", TYPE_ID["NVFP4_PLANES"], [k, rows], nb,
                                    _stream_nvfp4_planes(dpstr, foff, rows, rows, k, 0, k)))
                else:
                    nb = ti.expected_bytes()
                    entries.append((dst, ti.type_name, ti.type_id, shape, nb, _stream_raw(dpstr, foff, nb)))

    t0 = time.monotonic()
    partial, mw = S.stage_pack(out)
    try:
        job = Job(mw)
        with tempfile.TemporaryDirectory(prefix="basalt_mg_gguf_") as tmp:
            tmp_dir = pathlib.Path(tmp)
            tok_mod.extract_metadata(kv, tmp_dir)
            for p in sorted(q for q in (tmp_dir / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
        parts = [e[5] for e in entries]
        offs = mw.add_parts("gguf", parts, TENSOR_ALIGN)
        meta_tensors = {}
        for (tname, ttype, tid, shape, nb, _), off in zip(entries, offs):
            meta_tensors[tname] = {"type": ttype, "type_id": tid, "shape": shape, "bytes": nb, "offset": off}
        srcs = list(paths) + ([dflash_path] if dflash_path is not None else [])
        meta = {
            "format": "basalt",
            "version": 2,
            "name": name,
            "arch": ARCH,
            "converter": {"tool": "tools/convert/convert.py"},
            "sources": [fingerprint(p) for p in srcs],
            "gguf_kv": kv,
            "tensors": meta_tensors,
        }
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        mw.close()
    except BaseException:
        try:
            mw.f.close()
        finally:
            partial.unlink(missing_ok=True)
        raise
    S.publish_pack(partial, out, a.force)
    print(f"done: {out} ({out.stat().st_size / (1 << 30):.2f} GiB) in {time.monotonic() - t0:.1f} s")
