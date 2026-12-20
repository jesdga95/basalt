"""Tests for tools/convert/verify_museglimmer_stq.py: a synthetic dense-STQ Muse Glimmer pack is built
directly with ModelWriter, verified in stage 1 (structure/SHA), stage 2 (dequant against a synthetic
BF16 master) and checked for refusals (byte flip, bad attn_qgkv invariant, experts.layout present).
"""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import stq  # noqa: E402
import verify_museglimmer_stq as V  # noqa: E402
from model_file import ModelWriter  # noqa: E402

ROWS, K, N = 6656, 4096, 24
LAYER = 0


def write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header, body = {}, bytearray()
    for name, (dt, shape, raw) in tensors.items():
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [len(body), len(body) + len(raw)]}
        body.extend(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))


def make_pack(path: pathlib.Path, *, rows: int = ROWS, K: int = K, n: int = N,
              extra_section: str | None = None) -> dict:
    rng = np.random.default_rng(11)
    trellis = rng.integers(0, 65536, size=(rows // 32, K // 16, 2, n), dtype=np.uint16)
    suh = rng.uniform(0.1, 1.0, size=(K,)).astype(np.float16)
    svh = rng.uniform(0.1, 1.0, size=(rows,)).astype(np.float16)
    trellis_raw = np.ascontiguousarray(trellis, dtype="<u2").tobytes()
    suh_raw = np.ascontiguousarray(suh, dtype="<f2").tobytes()
    svh_raw = np.ascontiguousarray(svh, dtype="<f2").tobytes()
    blob = trellis_raw + suh_raw + svh_raw
    tb, vb, bb = len(trellis_raw), len(suh_raw) + len(svh_raw), len(blob)
    tid = V.pair1_type_id(n)
    name = f"blk.{LAYER}.attn_output.weight"
    w = ModelWriter(str(path))
    w.add_parts("gguf", [b"\x01" * 64], 4096)
    offs = w.add_parts("stq", [blob], 256)
    off = offs[0]
    layout = (
        f"# {V.STQ_FORMAT}\n"
        f"# codebook={V.STQ_CODEBOOK} tile_order=pair_major hadamard={V.STQ_HAD} digest={V.STQ_DIGEST}\n"
        "# name type_id rows K rate_n trellis_bytes vec_bytes blob_bytes offset\n"
        f"{name} {tid} {rows} {K} {n} {tb} {vb} {bb} {off}\n"
    )
    w.add_bytes("stq.layout", layout.encode())
    if extra_section:
        w.add_bytes(extra_section, b"# experts v8: (n_expert 1, total 0)\n")
    meta = {
        "format": "basalt",
        "version": 2,
        "arch": "museglimmer",
        "gguf_kv": {
            "museglimmer.block_count": 52,
            "museglimmer.embedding_length": 6656,
            "museglimmer.feed_forward_length": 19968,
            "museglimmer.attention.head_count": 32,
            "museglimmer.attention.head_count_kv": 2,
            "museglimmer.attention.key_length": 128,
            "museglimmer.attention.sliding_window": 2048,
            "museglimmer.vocab_size": 202048,
        },
        "tensors": {
            name: {
                "type": "STQ_PAIR1", "type_id": tid, "shape": [K, rows], "bytes": bb,
                "offset": off, "section": "stq", "how": "stq_pair1", "rate_n": n,
            }
        },
        "stq": {
            "format": V.STQ_FORMAT,
            "codebook": V.STQ_CODEBOOK,
            "codebook_digest": V.STQ_DIGEST,
            "tile_order": "pair_major",
            "hadamard": V.STQ_HAD,
            "tensors": {name: {"blob_sha256": __import__("hashlib").sha256(blob).hexdigest()}},
        },
    }
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode())
    w.close()
    return {"blob": blob, "trellis": trellis, "suh": suh, "svh": svh}


class VerifyMuseglimmerStqTest(unittest.TestCase):
    def test_stage1_passes(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "p.basalt"
            make_pack(p)
            rep = V.verify(p)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["stq_tensors"], 1)
            self.assertIsNone(rep["dequant"])

    def test_attn_qgkv_invariant(self):
        V._check_attn_qgkv_invariant("blk.0.attn_qgkv.weight", 8704, 6656, 40)
        with self.assertRaises(V.VerifyError):
            V._check_attn_qgkv_invariant("blk.0.attn_qgkv.weight", 8705, 6656, 40)
        with self.assertRaises(V.VerifyError):
            V._check_attn_qgkv_invariant("blk.0.attn_qgkv.weight", 8704, 6656, 41)

    def test_byte_flip_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "p.basalt"
            info = make_pack(p)
            from model_file import ModelFile
            mf = ModelFile(str(p))
            stq_off, stq_size, _ = mf.sections["stq"]
            raw = bytearray(p.read_bytes())
            # flip a byte inside the stq section's trellis
            raw[stq_off + 10] ^= 0xFF
            p.write_bytes(raw)
            with self.assertRaises(V.VerifyError):
                V.verify(p)

    def test_experts_layout_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "p.basalt"
            make_pack(p, extra_section="experts.layout")
            with self.assertRaises(V.VerifyError):
                V.verify(p)

    def test_stage2_dequant_against_bf16(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            p = d / "p.basalt"
            make_pack(p)
            ck = d / "bf16"
            ck.mkdir()
            rng = np.random.default_rng(3)
            ref = rng.standard_normal((ROWS, K)).astype(np.float32)
            # BF16 bits (truncate mantissa)
            bf16 = (ref.view(np.uint32) >> 16).astype("<u2")
            write_safetensors(
                ck / "model.safetensors",
                {"model.language_model.layers.0.self_attn.o_proj.weight": ("BF16", [ROWS, K], bf16.tobytes())},
            )
            rep = V.verify(p, checkpoint=ck)
            self.assertEqual(len(rep["dequant"]), 1)
            m = rep["dequant"][0]
            self.assertTrue(np.isfinite(m["nmse"]) and np.isfinite(m["cos"]) and np.isfinite(m["norm_ratio"]))
            self.assertGreater(m["nmse"], 0.0)


if __name__ == "__main__":
    unittest.main()
