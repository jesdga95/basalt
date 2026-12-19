#!/usr/bin/env python3
"""Convert a Qwen4 DFlash2 GGUF (e.g. unsloth/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf)
into a DF2P v1 runtime pack for basalt-tp2, quantizing the 2D dense trunk matrices to Q4_0 and
storing the candidate selector codebooks as Q8_0 (or Q4_0 with --q4-selector).
"""
from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import numpy as np


def read_str(buf: memoryview, off: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<Q", buf, off)
    off += 8
    return bytes(buf[off : off + n]).decode("utf-8", "replace"), off + n


def read_val(buf: memoryview, off: int, t: int):
    if t == 0:
        return struct.unpack_from("<B", buf, off)[0], off + 1
    if t == 1:
        return struct.unpack_from("<b", buf, off)[0], off + 1
    if t == 2:
        return struct.unpack_from("<H", buf, off)[0], off + 2
    if t == 3:
        return struct.unpack_from("<h", buf, off)[0], off + 2
    if t == 4:
        return struct.unpack_from("<I", buf, off)[0], off + 4
    if t == 5:
        return struct.unpack_from("<i", buf, off)[0], off + 4
    if t == 6:
        return struct.unpack_from("<f", buf, off)[0], off + 4
    if t == 7:
        return bool(struct.unpack_from("<B", buf, off)[0]), off + 1
    if t == 8:
        return read_str(buf, off)
    if t == 9:
        et, cnt = struct.unpack_from("<IQ", buf, off)
        off += 12
        out = []
        for _ in range(cnt):
            v, off = read_val(buf, off, et)
            out.append(v)
        return out, off
    if t == 10:
        return struct.unpack_from("<Q", buf, off)[0], off + 8
    if t == 11:
        return struct.unpack_from("<q", buf, off)[0], off + 8
    if t == 12:
        return struct.unpack_from("<d", buf, off)[0], off + 8
    raise ValueError(f"unsupported GGUF KV type {t}")


def dequant_q8_0(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    assert cols % 32 == 0
    blk = raw.reshape(rows, cols // 32, 34)
    d = blk[:, :, :2].view(np.float16).astype(np.float32)
    q = blk[:, :, 2:].view(np.int8).astype(np.float32)
    return (d * q).reshape(rows, cols)


def quant_q4_0(w: np.ndarray) -> bytes:
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32).astype(np.float32)
    idx = np.abs(b).argmax(axis=-1)
    mx = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
    d = mx / np.float32(-8.0)
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    q = np.minimum(15, (b * inv[..., None] + np.float32(8.5)).astype(np.int32)).astype(np.uint8)
    out = np.empty((rows, cols // 32, 18), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.tobytes()


def map_tensor_name(gguf_name: str) -> str | None:
    if gguf_name == "enc.output_norm.weight":
        return "hidden_norm.weight"
    if gguf_name == "fc.weight":
        return "fc.weight"
    if gguf_name == "output_norm.weight":
        return "norm.weight"
    if gguf_name == "selector_hidden.weight":
        return "candidate_selector.hidden_projection.weight"
    if gguf_name == "selector_predecessor.weight":
        return "candidate_selector.predecessor_codebook"
    if gguf_name == "selector_successor.weight":
        return "candidate_selector.successor_codebook"
    if gguf_name.startswith("blk."):
        parts = gguf_name.split(".", 2)
        lid = parts[1]
        sub = parts[2]
        table = {
            "attn_norm.weight": "input_layernorm.weight",
            "ffn_norm.weight": "post_attention_layernorm.weight",
            "attn_q.weight": "self_attn.q_proj.weight",
            "attn_k.weight": "self_attn.k_proj.weight",
            "attn_v.weight": "self_attn.v_proj.weight",
            "attn_output.weight": "self_attn.o_proj.weight",
            "attn_q_norm.weight": "self_attn.q_norm.weight",
            "attn_k_norm.weight": "self_attn.k_norm.weight",
            "ffn_gate.weight": "mlp.gate_proj.weight",
            "ffn_up.weight": "mlp.up_proj.weight",
            "ffn_down.weight": "mlp.down_proj.weight",
            "attn_conv_base": "attention_conv.base_kernel",
            "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
            "ffn_conv_base": "mlp_conv.base_kernel",
            "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
        }
        if sub in table:
            return f"layers.{lid}.{table[sub]}"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--q4-selector", action="store_true", help="quantize selector codebooks to Q4_0 instead of keeping Q8_0")
    ap.add_argument("--q8", action="store_true", help="keep 2D trunk matrices as Q8_0 instead of Q4_0")
    args = ap.parse_args()

    mm = np.memmap(args.gguf, dtype=np.uint8, mode="r")
    buf = memoryview(mm)
    magic, ver, n_t, n_kv = struct.unpack_from("<4sIQQ", buf, 0)
    if magic != b"GGUF" or ver < 2:
        raise SystemExit(f"not a GGUF file: {args.gguf}")
    off = 24
    kv = {}
    for _ in range(n_kv):
        k, off = read_str(buf, off)
        t, = struct.unpack_from("<I", buf, off)
        off += 4
        if k.startswith("tokenizer.") and k not in ("tokenizer.ggml.mask_token_id",):
            # skip large tokenizer arrays quickly
            if t == 9:
                et, cnt = struct.unpack_from("<IQ", buf, off)
                off += 12
                if et in (0, 1, 7):
                    off += cnt
                elif et in (2, 3):
                    off += 2 * cnt
                elif et in (4, 5, 6):
                    off += 4 * cnt
                elif et in (10, 11, 12):
                    off += 8 * cnt
                else:
                    for _ in range(cnt):
                        _, off = read_val(buf, off, et)
            else:
                _, off = read_val(buf, off, t)
        else:
            kv[k], off = read_val(buf, off, t)

    tensors_in = []
    for _ in range(n_t):
        nm, off = read_str(buf, off)
        (nd,) = struct.unpack_from("<I", buf, off)
        off += 4
        dims = struct.unpack_from(f"<{nd}Q", buf, off)
        off += 8 * nd
        tt, toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensors_in.append((nm, dims, tt, toff))
    data_off = (off + 31) & ~31

    out_tensors = []
    blobs = []
    for nm, dims, tt, toff in tensors_in:
        dst_name = map_tensor_name(nm)
        if dst_name is None:
            raise SystemExit(f"unmapped tensor in GGUF: {nm}")
        # GGUF dims are innermost-first: cols = dims[0], rows = prod(dims[1:])
        cols = int(dims[0])
        rows = int(math.prod(dims[1:])) if len(dims) > 1 else 1
        if tt == 0:  # F32
            nbytes = rows * cols * 4
            blob = bytes(buf[data_off + toff : data_off + toff + nbytes])
            out_tensors.append({"name": dst_name, "dtype": "f32", "rows": rows, "cols": cols, "bytes": nbytes})
            blobs.append(blob)
        elif tt == 8:  # Q8_0
            assert cols % 32 == 0
            nbytes = rows * (cols // 32) * 34
            raw = np.asarray(mm[data_off + toff : data_off + toff + nbytes])
            is_sel = "codebook" in dst_name
            if (is_sel and args.q4_selector) or (not is_sel and not args.q8):
                w = dequant_q8_0(raw, rows, cols)
                q4b = quant_q4_0(w)
                out_tensors.append({"name": dst_name, "dtype": "q4_0", "rows": rows, "cols": cols, "bytes": len(q4b)})
                blobs.append(q4b)
            else:
                out_tensors.append({"name": dst_name, "dtype": "q8_0", "rows": rows, "cols": cols, "bytes": nbytes})
                blobs.append(raw.tobytes())
        else:
            raise SystemExit(f"unsupported tensor type {tt} for {nm}")

    off_rel = 0
    for t in out_tensors:
        off_rel = (off_rel + 255) & ~255
        t["offset"] = off_rel
        off_rel += t["bytes"]

    vocab_sz = next(t["rows"] for t in out_tensors if t["name"] == "candidate_selector.predecessor_codebook")
    taps = kv["dflash.target_layers"]
    meta = [
        f"cfg hidden {kv['dflash.embedding_length']}",
        f"cfg layers {kv['dflash.block_count']}",
        f"cfg heads {kv['dflash.attention.head_count']}",
        f"cfg kv_heads {kv['dflash.attention.head_count_kv']}",
        f"cfg head_dim {kv['dflash.attention.key_length']}",
        f"cfg inter {kv['dflash.feed_forward_length']}",
        f"cfg window {kv['dflash.attention.sliding_window']}",
        f"cfg causal {1 if kv.get('dflash.attention.causal', False) else 0}",
        f"cfg rope_theta {kv['dflash.rope.freq_base']}",
        f"cfg eps {kv['dflash.attention.layer_norm_rms_epsilon']}",
        f"cfg block {kv['dflash.block_size']}",
        f"cfg conv_group {kv['dflash.conv_group_size']}",
        f"cfg conv_kernel {kv['dflash.conv_kernel_size']}",
        f"cfg mask_token {kv['tokenizer.ggml.mask_token_id']}",
        f"cfg rank {kv['dflash.selector_rank']}",
        f"cfg top_k {kv['dflash.selector_top_k']}",
        f"cfg taps {','.join(str(x) for x in taps)}",
        f"cfg vocab {vocab_sz}",
        f"cfg source {args.gguf.name}",
    ]
    for t in out_tensors:
        meta.append(f"t {t['name']} {t['dtype']} {t['rows']} {t['cols']} {t['offset']} {t['bytes']}")
    meta.append("end")
    js = ("\n".join(meta) + "\n").encode("utf-8")
    js += b" " * ((-(len(js) + 12)) % 4096)

    with open(args.out, "wb") as out:
        out.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = out.tell()
        for t, b in zip(out_tensors, blobs):
            out.seek(base + t["offset"])
            out.write(b)
    print(f"wrote {args.out}: {len(out_tensors)} tensors, {(base + off_rel) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
