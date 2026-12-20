"""Unit tests for tools/convert/splice_mistral5_exl3.py."""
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

import splice_mistral5_exl3 as sp  # noqa: E402


def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header = {}
    chunks = []
    off = 0
    for name, (dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hb = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(chunks))


class SpliceMistral5Exl3Test(unittest.TestCase):
    def test_parse_layer_pattern_maps_hf_to_megatron(self) -> None:
        # "M-*EM-E" -> M(0), -(1), *(2), E(3->meg 2, hf 1), M(4), -(5), E(6->meg 5, hf 2)
        self.assertEqual(sp.parse_layer_pattern("M-*EM-E"), [(2, 1), (5, 2)])

    def test_parse_layer_pattern_rejects_invalid(self) -> None:
        with self.assertRaises(sp.SpliceError):
            sp.parse_layer_pattern("MM*")
        with self.assertRaises(sp.SpliceError):
            sp.parse_layer_pattern("EM")
        with self.assertRaises(sp.SpliceError):
            sp.parse_layer_pattern("M?E")

    def test_decode_float_vec_bf16_and_f32(self) -> None:
        vals = np.array([0.0, 1.5, -2.25, 3.0], dtype=np.float32)
        bf16 = (vals.view(np.uint32) >> 16).astype("<u2")
        np.testing.assert_allclose(sp.decode_float_vec(bf16.tobytes(), "BF16", "bias"), vals, atol=1e-3)
        np.testing.assert_array_equal(sp.decode_float_vec(vals.astype("<f4").tobytes(), "F32", "bias"), vals)
        with self.assertRaises(sp.SpliceError):
            sp.decode_float_vec(b"\x00\x00", "I8", "bad")

    def test_load_safetensors_index_and_read_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            arr = np.arange(8, dtype="<u2")
            _write_safetensors(d / "model-00001-of-00001.safetensors", {"t.weight": ("U16", arr)})
            idx, sizes = sp.load_safetensors_index(d)
            self.assertIn("t.weight", idx)
            self.assertIn("model-00001-of-00001.safetensors", sizes)
            raw = sp.read_st_bytes(idx["t.weight"])
            np.testing.assert_array_equal(np.frombuffer(raw, dtype="<u2"), arr)

    def test_load_safetensors_index_rejects_missing_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(sp.SpliceError):
                sp.load_safetensors_index(pathlib.Path(td) / "nope")


if __name__ == "__main__":
    unittest.main()
