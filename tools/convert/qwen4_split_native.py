"""tools/convert/qwen4_split_native.py - Build a single-file native GGUF for the TP2 split engine (q4_lite, LR=288).

Usage:
  python3 tools/convert/qwen4_split_native.py \
      --gguf /path/to/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
      --ple-gguf /path/to/Qwen4-35B-A3B-PLE-Q8_0.gguf \
      --out /path/to/split-native-iq4nl-q8ple.gguf

What it does:
  1. Drops blk.40.* (MTP) and split.* keys, sets block_count=40 and hyper_connection.low_rank=288.
  2. Splits merged tensors (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject) using qwen4_split_gguf.
  3. Zero-pads all hyper-connection down/up matrices from 256 to LR=288 and stores them as Q8_0.
  4. Ensures dense projections (attn_*, ssm_*, *_shexp, ple_key/value, output.weight, token_embd.weight) are Q8_0
     (leaving indexer.q_proj/k_proj as BF16 and norms/biases/routers as F32).
  5. Requantizes blk.*.ffn_down_exps.weight to Q4_0 (leaving gate_exps / up_exps in their source type, e.g. IQ4_NL).
  6. Appends per_layer_token_embd.weight from --ple-gguf (or shard 2 if --ple-gguf is omitted).
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import gguf_lib  # noqa: E402
import qwen4_split_gguf as QSplit  # noqa: E402

gguf = gguf_lib()
Q = gguf.GGMLQuantizationType

LR_TARGET = 288

# Dense matrices expected in Q8_0 by strata-split-2 (suffix match)
Q8_SUFFIXES = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "attn_qkv.weight", "attn_gate.weight",
    "ssm_out.weight", "ssm_alpha.weight", "ssm_beta.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
    "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
    "ple_key.weight", "ple_value.weight",
)
Q8_EXACT = {
    "token_embd.weight", "output.weight",
    "output_hc_down.weight", "output_hc_up.weight",
}


def dequant_2d(data: np.ndarray, ttype: Q, shape) -> np.ndarray:
    ne0, ne1 = int(shape[0]), int(shape[1])
    if ttype == Q.F32:
        return np.asarray(data, dtype=np.float32).reshape(ne1, ne0)
    if ttype == Q.F16:
        return np.asarray(data).view(np.float16).astype(np.float32).reshape(ne1, ne0)
    if ttype == Q.BF16:
        u16 = np.asarray(data).view(np.uint16).reshape(ne1, ne0)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    return gguf.quants.dequantize(np.asarray(data).reshape(-1), ttype).astype(np.float32).reshape(ne1, ne0)


def quant_2d(arr: np.ndarray, target: Q) -> np.ndarray:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if target == Q.Q8_0:
        return gguf.quants.quantize(arr, Q.Q8_0)
    if target == Q.Q4_0:
        return gguf.quants.quantize(arr, Q.Q4_0)
    raise ValueError(f"unsupported quant target: {target}")


def pad_hc(name: str, mat: np.ndarray, lr: int) -> np.ndarray:
    rows, cols = mat.shape
    if name.endswith(("hc_attn_down.weight", "hc_ffn_down.weight", "output_hc_down.weight")):
        if rows < lr:
            out = np.zeros((lr, cols), dtype=np.float32)
            out[:rows, :] = mat
            return out
    elif name.endswith(("hc_attn_up.weight", "hc_ffn_up.weight", "output_hc_up.weight")):
        if cols < lr:
            out = np.zeros((rows, lr), dtype=np.float32)
            out[:, :cols] = mat
            return out
    return mat


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="shard 1 of source qwen4exp GGUF")
    ap.add_argument("--ple-gguf", default=None, help="optional GGUF holding per_layer_token_embd.weight (e.g. Q8_0 PLE)")
    ap.add_argument("--out", required=True, help="output split-native single-file GGUF")
    ap.add_argument("--lr", type=int, default=LR_TARGET, help="padded HC low_rank (default 288)")
    ap.add_argument("--down-type", choices=("q4_0", "keep"), default="q4_0",
                    help="requantize blk.*.ffn_down_exps.weight to Q4_0 (default) or keep source")
    a = ap.parse_args()

    r = gguf.GGUFReader(a.gguf)
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    if meta.get("general.architecture") != "qwen4exp":
        raise SystemExit(f"expected qwen4exp, got {meta.get('general.architecture')!r}")

    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    splits = QSplit.merged_splits(meta)
    drop_prefix = f"blk.{trunk}."

    w = gguf.GGUFWriter(a.out, arch="qwen4exp")
    w.data_alignment = r.alignment
    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = f.contents()
        if key == p + "block_count":
            val = trunk
        elif key == p + "nextn_predict_layers":
            continue
        elif key == p + "hyper_connection.low_rank":
            val = a.lr
        elif key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
            val = list(val)[:trunk]
        w.add_key_value(key, val, vtype, subtype)

    def add_one(name: str, data: np.ndarray, ttype: Q, shape) -> None:
        if name.endswith(("hc_attn_down.weight", "hc_ffn_down.weight", "output_hc_down.weight",
                          "hc_attn_up.weight", "hc_ffn_up.weight", "output_hc_up.weight")):
            mat = pad_hc(name, dequant_2d(data, ttype, shape), a.lr)
            w.add_tensor(name, quant_2d(mat, Q.Q8_0), raw_dtype=Q.Q8_0)
            return

        if a.down_type == "q4_0" and name.endswith("ffn_down_exps.weight") and ttype != Q.Q4_0:
            ne0, ne1, ne2 = int(shape[0]), int(shape[1]), int(shape[2])
            flat = gguf.quants.dequantize(np.asarray(data).reshape(-1), ttype).astype(np.float32)
            q4 = gguf.quants.quantize(np.ascontiguousarray(flat.reshape(ne2 * ne1, ne0)), Q.Q4_0)
            row_b = (ne0 // 32) * 18
            w.add_tensor(name, np.asarray(q4).reshape(ne2, ne1, row_b), raw_dtype=Q.Q4_0)
            return

        want_q8 = (name in Q8_EXACT or name.endswith(Q8_SUFFIXES)) and ttype != Q.Q8_0
        if want_q8:
            mat = dequant_2d(data, ttype, shape)
            w.add_tensor(name, quant_2d(mat, Q.Q8_0), raw_dtype=Q.Q8_0)
            return

        w.add_tensor(name, data, raw_dtype=ttype)

    ple_tensor = None
    for idx, t in enumerate(r.tensors):
        if t.name.startswith(drop_prefix):
            continue
        if t.name == "per_layer_token_embd.weight":
            ple_tensor = t
            continue
        if t.name in splits:
            rows = int(t.shape[1]) if len(t.shape) > 1 else 1
            cols = int(t.shape[0])
            row_bytes = t.data.nbytes // rows
            flat = t.data.reshape(-1).view(np.uint8)
            for sname, r0, r1 in splits[t.name]:
                part = np.ascontiguousarray(flat[r0 * row_bytes:r1 * row_bytes]).reshape(r1 - r0, row_bytes)
                add_one(sname, part, t.tensor_type, (cols, r1 - r0))
        else:
            add_one(t.name, t.data, t.tensor_type, t.shape)
        if (idx + 1) % 64 == 0:
            print(f"processed {idx + 1}/{len(r.tensors)} tensors...", flush=True)

    ple_reader = None
    if a.ple_gguf:
        ple_reader = gguf.GGUFReader(a.ple_gguf)
        matches = [t for t in ple_reader.tensors if t.name == "per_layer_token_embd.weight"]
        if not matches:
            raise SystemExit(f"per_layer_token_embd.weight not found in {a.ple_gguf}")
        ple_tensor = matches[0]
    if ple_tensor is None:
        raise SystemExit("per_layer_token_embd.weight not found in --gguf; pass --ple-gguf")
    if ple_tensor.tensor_type != Q.Q8_0:
        print(f"WARNING: per_layer_token_embd.weight is {ple_tensor.tensor_type.name} (recommended Q8_0)", file=sys.stderr)
    w.add_tensor("per_layer_token_embd.weight", ple_tensor.data, raw_dtype=ple_tensor.tensor_type)

    print("writing GGUF to disk...", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"done: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
