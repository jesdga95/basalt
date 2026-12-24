"""CPU unit tests for the NVFP4 base pack loader (training/loop_glimmer/base.py).

Run from the repo root:
    /home/robert/venvs/muse-glimmer/bin/python -m unittest training.loop_glimmer.test_base -v

A tiny synthetic NVFP4 plane tensor is round-tripped against the layout written out in
include/basalt/kernels/nvfp4_planes.hpp (the tests compute scale_index themselves, from the header's
description, instead of calling base.scale_index).  The real pack is only read for its `meta` (tensor
table) and two tiny vectors: its 14.59 GiB of text weights are never loaded here.
"""

from __future__ import annotations

if __package__ in (None, ""):  # `unittest discover -s training/loop_glimmer`
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "training.loop_glimmer"

import json
import math
import os
import tempfile
import unittest

import numpy as np
import torch

from . import base as B

# src/kernels/cuda/nvfp4_planes.cu to_bf16_kernel: kE2m1[8]
K_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def tile_index(row: int, group: int, K: int) -> int:
    """The header's scale_index, written out from nvfp4_planes.hpp: 512-byte tiles of 128 rows x 4 groups,
    tiles row-block major, within a tile (r % 32) * 16 + ((r % 128) / 32) * 4 + g % 4."""
    return ((row // 128) * (K // 64) + group // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + (group % 4)


def ue4m3_byte(seed: int) -> int:
    """A deterministic non-NaN UE4M3 byte (e == 15, m == 7 is NaN)."""
    b = seed % 128  # non-negative: sign bit clear
    return 0x7E if b == 0x7F else b


def make_planes(rows: int, K: int, seed: int = 0):
    """A synthetic plane buffer and its expected [rows, K] float32 values (code * UE4M3 scale)."""
    codes = np.empty((rows, K // 2), dtype=np.uint8)
    for r in range(rows):
        for b in range(K // 2):
            lo = (seed + r * 3 + b * 5) % 16
            hi = (seed + r * 7 + b * 11 + 1) % 16
            codes[r, b] = lo | (hi << 4)
    scales = np.zeros(rows * K // 16, dtype=np.uint8)
    scale_val = np.zeros((rows, K // 16), dtype=np.float32)
    for r in range(rows):
        for g in range(K // 16):
            byte = ue4m3_byte(seed * 31 + r * 13 + g * 7)
            scales[tile_index(r, g, K)] = byte
            e = (byte >> 3) & 0xF
            m = byte & 0x7
            scale_val[r, g] = (m * 2.0 ** -9) if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 7)
    raw = codes.tobytes() + scales.tobytes()
    table = np.array(K_E2M1 + tuple(-v for v in K_E2M1), dtype=np.float32)
    vals = np.empty((rows, K), dtype=np.float32)
    for r in range(rows):
        for b in range(K // 2):
            byte = int(codes[r, b])
            vals[r, 2 * b] = table[byte & 0xF] * scale_val[r, (2 * b) // 16]
            vals[r, 2 * b + 1] = table[byte >> 4] * scale_val[r, (2 * b + 1) // 16]
    return raw, vals


class TableTests(unittest.TestCase):
    def test_e2m1_values_match_the_kernel(self):
        self.assertEqual(tuple(B.E2M1_VALUES[:8].tolist()), K_E2M1)
        self.assertEqual(tuple((-B.E2M1_VALUES[8:]).tolist()), K_E2M1)
        self.assertEqual(len(B.E2M1_VALUES), 16)

    def test_ue4m3_table(self):
        t = B.UE4M3_VALUES
        self.assertEqual(t.shape, (256,))
        self.assertEqual(t[0x00], 0.0)  # +0
        self.assertEqual(t[0x38], 1.0)  # e = 7, m = 0
        self.assertEqual(t[0x3C], 1.5)  # e = 7, m = 4
        self.assertEqual(t[0x08], 2.0 ** -6)  # smallest normal: e = 1, m = 0
        self.assertEqual(t[0x01], 2.0 ** -9)  # subnormal: m = 1, e = 0
        self.assertEqual(t[0x7E], 448.0)  # largest finite: e = 15, m = 6
        self.assertTrue(math.isnan(t[0x7F]))  # e = 15, m = 7 is NaN
        self.assertTrue(math.isnan(t[0xFF]))  # NaN with the sign bit
        self.assertEqual(t[0x80], 0.0)  # -0
        # every byte, against the E4M3FN bit description
        for b in range(256):
            sign = -1.0 if (b & 0x80) else 1.0
            e, m = (b >> 3) & 0xF, b & 0x7
            if e == 15 and m == 7:
                self.assertTrue(math.isnan(t[b]))
            elif e == 0:
                self.assertEqual(t[b], sign * m * 2.0 ** -9)
            else:
                self.assertEqual(t[b], sign * (1.0 + m / 8.0) * 2.0 ** (e - 7))

    def test_fits_and_sizes(self):
        self.assertTrue(B.fits(128, 64))
        self.assertFalse(B.fits(129, 64))
        self.assertFalse(B.fits(128, 32))
        self.assertFalse(B.fits(0, 64))
        self.assertEqual(B.scale_offset(128, 64), 128 * 32)
        self.assertEqual(B.planes_bytes(128, 64), 128 * 64 // 64 * 36)
        # the real pack's blk.0.attn_qgkv.weight meta: 8704 x 6656, 32,587,776 bytes
        self.assertEqual(B.planes_bytes(8704, 6656), 32587776)


class SyntheticDequantTests(unittest.TestCase):
    def test_scale_plane_round_trip(self):
        rows, K = 256, 128
        ng = K // 16
        plane = np.zeros(rows * ng, dtype=np.uint8)
        want = np.zeros((rows, ng), dtype=np.float32)
        for r in range(rows):
            for g in range(ng):
                byte = ue4m3_byte(r * 17 + g * 5 + 3)
                plane[tile_index(r, g, K)] = byte
                want[r, g] = B.UE4M3_VALUES[byte]
        got = B.decode_scales(plane, rows, K)
        np.testing.assert_array_equal(got, want)

    def test_scale_index_matches_the_tile_description(self):
        K = 256
        seen = set()
        for r in (0, 1, 31, 32, 63, 64, 127, 128, 255):
            for g in (0, 1, 2, 3, 4, 7, 15):
                i = B.scale_index(r, g, K)
                self.assertEqual(i, tile_index(r, g, K))
                seen.add(i)
        # the index is a bijection of the 256 x 16 groups onto 0..rows*K/16-1
        allidx = sorted(B.scale_index(r, g, K) for r in range(256) for g in range(16))
        self.assertEqual(allidx, list(range(256 * 16)))
        self.assertEqual(len(seen), 9 * 7)

    def test_dequant_round_trip(self):
        rows, K = 128, 64
        raw, want = make_planes(rows, K)
        self.assertEqual(len(raw), B.planes_bytes(rows, K))
        got = B.dequant_planes(raw, rows, K)
        self.assertEqual(got.shape, (rows, K))
        np.testing.assert_array_equal(got, want)

    def test_to_bf16_is_the_same_values_losslessly(self):
        rows, K = 256, 128
        raw, want = make_planes(rows, K, seed=5)
        t = B.to_bf16(raw, rows, K)
        self.assertEqual(t.dtype, torch.bfloat16)
        self.assertEqual(tuple(t.shape), (rows, K))
        # every code * UE4M3 scale is exact in bf16: the cast changes no value
        self.assertTrue(torch.equal(t.float(), torch.from_numpy(want)))
        self.assertTrue(torch.equal(t, torch.from_numpy(want).to(torch.bfloat16)))

    def test_codes_and_signs(self):
        rows, K = 128, 64
        # one group: scale 1.0 (byte 0x38), codes 0..15 in the low nibbles of row 0, high nibbles zero
        codes = np.zeros((rows, K // 2), dtype=np.uint8)
        for b in range(8):
            codes[0, b] = b  # 16 nibbles: low = b, high = 0
        scales = np.zeros(rows * K // 16, dtype=np.uint8)
        for r in range(rows):
            for g in range(K // 16):
                scales[tile_index(r, g, K)] = 0x38 if (r == 0 and g == 0) else 0x00
        raw = codes.tobytes() + scales.tobytes()
        vals = B.dequant_planes(raw, rows, K)
        # low nibbles of bytes 0..7 are codes 0..7 at k = 0,2,...,14; the high nibbles are 0 and every other
        # k is code 0
        for b in range(8):
            self.assertEqual(vals[0, 2 * b], K_E2M1[b])
            self.assertEqual(vals[0, 2 * b + 1], 0.0)
        # a row with scale 0 is all zeros whatever the codes (byte 0 of another row has codes too)
        self.assertTrue(np.all(vals[1] == 0.0))
        # negative codes (bit 3 set) give negatives: code 8 is -0, 9 is -0.5, 15 is -6
        codes[0, :] = 0
        codes[0, 0] = 0x08 | (0x0F << 4)
        scales[tile_index(0, 0, K)] = 0x38
        raw = codes.tobytes() + scales.tobytes()
        vals = B.dequant_planes(raw, rows, K)
        self.assertEqual(vals[0, 0], 0.0)
        self.assertEqual(vals[0, 1], -6.0)

    def test_dequant_rejects_bad_input(self):
        raw, _ = make_planes(128, 64)
        with self.assertRaises(ValueError):
            B.dequant_planes(raw[:-1], 128, 64)
        with self.assertRaises(ValueError):
            B.dequant_planes(raw, 129, 64)
        with self.assertRaises(ValueError):
            B.decode_scales(np.zeros(10, dtype=np.uint8), 128, 64)


class SyntheticPackTests(unittest.TestCase):
    """BasePack against a tiny synthetic .basalt pack: gguf section + meta tensor table, one layer."""

    @classmethod
    def setUpClass(cls):
        from tools.model_file import ModelWriter

        cls.tmp = tempfile.TemporaryDirectory()
        cls.rows, cls.K = 128, 64
        raw, cls.vals = make_planes(cls.rows, cls.K, seed=2)
        norm = torch.tensor([0.25, -0.5, 1.0, 2.0] * 16, dtype=torch.bfloat16)
        norm_bytes = norm.contiguous().view(torch.uint16).numpy().tobytes()
        cls.scale2 = 0.375
        gguf = raw + np.float32(cls.scale2).tobytes() + norm_bytes
        qgkv = "blk.0.attn_qgkv.weight"
        scale = "blk.0.attn_qgkv.scale"
        anorm = "blk.0.attn_norm.weight"
        meta = {"tensors": {
            qgkv: {"type": "NVFP4_PLANES", "type_id": 45, "shape": [cls.K, cls.rows], "bytes": len(raw), "offset": 0},
            scale: {"type": "F32", "type_id": 0, "shape": [1], "bytes": 4, "offset": len(raw)},
            anorm: {"type": "BF16", "type_id": 30, "shape": [cls.K], "bytes": len(norm_bytes), "offset": len(raw) + 4},
        }}
        cls.path = os.path.join(cls.tmp.name, "tiny.basalt")
        w = ModelWriter(cls.path)
        w.add_bytes("gguf", gguf)
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_meta_and_table(self):
        p = B.BasePack(self.path)
        self.assertEqual(p.n_layers, 1)
        self.assertEqual(p.rows_k("blk.0.attn_qgkv.weight"), (self.rows, self.K))
        self.assertEqual(p.entry("blk.0.attn_qgkv.weight")["type"], B.NVFP4_PLANES)
        self.assertEqual(p.entry("blk.0.attn_norm.weight")["type"], "BF16")
        self.assertEqual(B.scale_name("blk.0.attn_qgkv.weight"), "blk.0.attn_qgkv.scale")
        with self.assertRaises(ValueError):
            B.scale_name("blk.0.attn_qgkv.scale")

    def test_nvfp4_weight_round_trip(self):
        p = B.BasePack(self.path)
        w = p.nvfp4("blk.0.attn_qgkv.weight")
        self.assertEqual(w.values.dtype, torch.bfloat16)
        self.assertEqual(tuple(w.values.shape), (self.rows, self.K))
        self.assertTrue(torch.equal(w.values.float(), torch.from_numpy(self.vals)))
        self.assertEqual(w.scale, self.scale2)
        self.assertEqual(p.read_f32("blk.0.attn_qgkv.scale"), self.scale2)

    def test_norm_vector(self):
        p = B.BasePack(self.path)
        v = p.read_bf16_vector("blk.0.attn_norm.weight")
        self.assertEqual(v.dtype, torch.bfloat16)
        self.assertEqual(tuple(v.shape), (self.K,))
        want = torch.tensor([0.25, -0.5, 1.0, 2.0] * 16, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(v, want))

    def test_refusals(self):
        p = B.BasePack(self.path)
        with self.assertRaises(KeyError):
            p.entry("blk.1.attn_norm.weight")
        with self.assertRaises(ValueError):
            p.nvfp4("blk.0.attn_norm.weight")
        with self.assertRaises(ValueError):
            p.read_f32("blk.0.attn_norm.weight")
        with self.assertRaises(ValueError):
            p.read_bf16_vector("blk.0.attn_qgkv.weight")
        with self.assertRaises(IndexError):
            p.layer(1)


@unittest.skipUnless(os.path.exists(B.DEFAULT_PACK), "real pack not present")
class RealPackMetaTests(unittest.TestCase):
    """The real Amuse-Glummer 30B pack, meta only (the 14.59 GiB of text weights are not read)."""

    @classmethod
    def setUpClass(cls):
        cls.p = B.BasePack()
        cls.t = cls.p.tensors

    def test_layers_and_count(self):
        self.assertEqual(self.p.n_layers, 52)
        self.assertGreater(len(self.t), 1000)
        for i in (0, 1, 51):
            for key, tmpl in B.LAYER_TENSORS.items():
                self.assertIn(tmpl.format(i=i), self.t, f"layer {i} {key}")
        for tmpl in B.TOP_TENSORS.values():
            self.assertIn(tmpl, self.t)

    def test_weight_shapes_and_types(self):
        want = {
            "blk.0.attn_qgkv.weight": (8704, 6656),
            "blk.0.attn_output.weight": (6656, 4096),
            "blk.0.ffn_gate.weight": (19968, 6656),
            "blk.0.ffn_up.weight": (19968, 6656),
            "blk.0.ffn_down.weight": (6656, 19968),
            "blk.51.attn_qgkv.weight": (8704, 6656),
            "token_embd.weight": (202112, 6656),
            "output.weight": (202112, 6656),
        }
        for name, shape in want.items():
            e = self.p.entry(name)
            self.assertEqual(e["type"], B.NVFP4_PLANES, name)
            self.assertEqual(self.p.rows_k(name), shape, name)
            self.assertEqual(e["bytes"], B.planes_bytes(*shape), name)
            self.assertIn(B.scale_name(name), self.t, name)

    def test_norms_and_scales(self):
        e = self.p.entry("blk.0.attn_norm.weight")
        self.assertEqual(e["type"], "BF16")
        self.assertEqual(e["shape"], [6656])
        self.assertEqual(e["bytes"], 13312)
        e = self.p.entry("blk.0.attn_qgkv.scale")
        self.assertEqual((e["type"], e["shape"], e["bytes"]), ("F32", [1], 4))
        # tiny reads: one 4-byte scale and one 13 KiB norm vector
        s = self.p.read_f32("blk.0.attn_qgkv.scale")
        self.assertTrue(math.isfinite(s) and s > 0)
        v = self.p.read_bf16_vector("output_norm.weight")
        self.assertEqual((v.dtype, tuple(v.shape)), (torch.bfloat16, (6656,)))
        self.assertTrue(bool(torch.isfinite(v.float()).all()))


if __name__ == "__main__":
    unittest.main()
