"""MXFP8 dense and PLE NVFP4 checkpoint conversion tests (split from test_checkpoint.py)."""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
from test_checkpoint import E2M1, bf16, small_checkpoint, ue4m3, write_safetensors  # noqa: E402


def e4m3(code: int) -> float:
    """An E4M3 byte's value by the format's definition (bias 7, no infinities); the two NaN codes are NaN."""
    sign, e, m = -1.0 if code >> 7 else 1.0, (code >> 3) & 15, code & 7
    if e == 15 and m == 7:
        return float("nan")
    return sign * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))



def mxfp8(rng, rows, cols):
    """Random MXFP8 rows (no NaN code) and the float32 values they hold, decoded by the format's definition."""
    codes = rng.integers(0, 256, size=(rows, cols), dtype=np.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x38
    scales = rng.integers(118, 124, size=(rows, cols // 32), dtype=np.uint8)
    table = np.array([e4m3(c) for c in range(256)])
    return codes, scales, (table[codes] * np.exp2(scales - 127.0).repeat(32, axis=1)).astype(np.float32)


class Mxfp8DenseTest(unittest.TestCase):
    """CheckpointDenseTest's layer with MXFP8 projections and an F32 norm, as the FP4-Local layout stores them."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d, self.L, H = Path(tmp.name), "model.language_model.layers.0.", 256
        rng = np.random.default_rng(5)
        self.v, tens = {}, {}
        for name, shape in {"linear_attn.in_proj_a.weight": (48, H), "linear_attn.in_proj_z.weight": (48 * 128, H),
                            "linear_attn.out_proj.weight": (H, 48 * 128), "mlp.shared_expert.down_proj.weight": (H, 640),
                            "self_attn.indexer.index_qk_proj.weight": (640, H)}.items():
            codes, scales, self.v[name] = mxfp8(rng, *shape)
            tens[self.L + name] = ("F8_E4M3", codes.shape, codes.tobytes())
            tens[self.L + name + "_scale"] = ("U8", scales.shape, scales.tobytes())
        self.v["norm"] = (rng.integers(-64, 64, size=(H,)) / 64).astype(np.float32)
        tens[self.L + "attn_hyper_connection.hc_norm.weight"] = ("F32", (H,), self.v["norm"].tobytes())
        self.tens = tens
        small_checkpoint(self.d, tens)

    def dense(self):
        return C.CheckpointDense(C.Checkpoint(self.d), q6k=True, require_complete=False)

    def test_values_widen_exactly(self):
        dn, v = self.dense(), self.v
        self.assertEqual(dn.bytes("blk.0.ssm_alpha.weight").tobytes(),
                         bf16(v["linear_attn.in_proj_a.weight"][S.gdn_block_source()]).tobytes())
        self.assertEqual(dn.bytes("blk.0.indexer.k_proj.weight").tobytes(),
                         bf16(v["self_attn.indexer.index_qk_proj.weight"][512:]).tobytes())
        np.testing.assert_array_equal(dn.bytes("blk.0.hc_attn_norm.weight").view("<f4"), v["norm"] + 1)

    def test_quantized_streams(self):
        import multiprocessing
        dn, v = self.dense(), self.v
        with multiprocessing.Pool(2) as pool:
            z = b"".join(dn.chunks("blk.0.attn_gate.weight", pool))
            o = b"".join(dn.chunks("blk.0.ssm_out.weight", pool))
            dw = b"".join(dn.chunks("blk.0.ffn_down_shexp.weight", pool))
        self.assertEqual(z, S.q6_k(v["linear_attn.in_proj_z.weight"][S.gdn_index(6144, 0)].reshape(-1)))
        o_want = v["linear_attn.out_proj.weight"][:, S.gdn_index(6144, 0)]     # scales apply before the columns move
        self.assertEqual(o, S.q6_k(np.ascontiguousarray(o_want).reshape(-1)))
        self.assertEqual(dw, S.q8_0(v["mlp.shared_expert.down_proj.weight"].reshape(-1)))

    def test_nan_scale_is_refused(self):
        for name in ("linear_attn.in_proj_a.weight_scale", "linear_attn.in_proj_z.weight_scale"):
            dt, shape, raw = self.tens[self.L + name]
            self.tens[self.L + name] = (dt, shape, b"\xff" + raw[1:])
        small_checkpoint(self.d, self.tens)
        dn = self.dense()
        with self.assertRaisesRegex(S.ConvertError, "non-finite"):
            dn.bytes("blk.0.ssm_alpha.weight")
        self.assertIn("a non-finite value", [C._mat_job(j) for j in dn.jobs("blk.0.attn_gate.weight")])

    def test_missing_scale_and_f32_projection_are_refused(self):
        del self.tens[self.L + "linear_attn.out_proj.weight_scale"]
        small_checkpoint(self.d, self.tens)
        with self.assertRaisesRegex(S.ConvertError, "out_proj\\.weight is F8_E4M3 and has no weight_scale"):
            self.dense()
        self.tens[self.L + "linear_attn.out_proj.weight"] = ("F32", (2, 32), bytes(256))
        small_checkpoint(self.d, self.tens)
        with self.assertRaisesRegex(S.ConvertError, "out_proj\\.weight is F32"):
            self.dense()

    def fp8_alpha(self, code, scale_bits):
        codes = np.full((48, 256), code, dtype=np.uint8)
        scales = np.full((48, 1), scale_bits, dtype="<u4").view("<f4")
        self.tens[self.L + "linear_attn.in_proj_a.weight"] = ("F8_E4M3", codes.shape, codes.tobytes())
        self.tens[self.L + "linear_attn.in_proj_a.weight_scale"] = ("F32", scales.shape, scales.tobytes())
        small_checkpoint(self.d, self.tens)
        return self.dense().bytes("blk.0.ssm_alpha.weight").view("<u2")

    def test_fp8_per_channel_bf16_tensor_rounds_to_nearest_even(self):
        # E4M3 +1 times two halfway scales (tie down, tie up) and the last scale below overflow.
        for scale, want in ((0x3f808000, 0x3f80), (0x3f818000, 0x3f82), (0x7f7f7fff, 0x7f7f)):
            with self.subTest(scale=hex(scale)):
                np.testing.assert_array_equal(self.fp8_alpha(0x38, scale), np.full(48 * 256, want, dtype="<u2"))

    def test_fp8_per_channel_bf16_overflow_is_refused(self):
        for code in (0x38, 0xb8):  # E4M3 +1 and -1
            with self.subTest(code=hex(code)), self.assertRaisesRegex(S.ConvertError, "ssm_alpha.*BF16"):
                self.fp8_alpha(code, 0x7f7f8000)

    def test_model_q_model_shards_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "config.json").write_text("{}")
            write_safetensors(d / "model-q-model-00001-of-00002.safetensors",
                              {"a": ("BF16", (2, 2), bytes(8))})
            write_safetensors(d / "model-q-model-00002-of-00002.safetensors",
                              {"b": ("BF16", (2, 2), bytes(8))})
            ck = C.Checkpoint(d)
            self.assertEqual([p.name for p in ck.shards],
                             ["model-q-model-00001-of-00002.safetensors", "model-q-model-00002-of-00002.safetensors"])
            self.assertEqual(ck.order, ["a", "b"])


class PleNvfp4Test(unittest.TestCase):
    """The NVFP4 n-gram table as Q8_0 rows, its two shards in two files."""
    STEM = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        rng = np.random.default_rng(6)
        self.codes = [rng.integers(0, 256, size=(r, S.PLE_DIM // 2), dtype=np.uint8) for r in (3, 5)]
        self.scales = [rng.integers(0x20, 0x50, size=(r, S.PLE_DIM // 16), dtype=np.uint8) for r in (3, 5)]
        self.s2 = np.float32(0.0123)
        files = [{}, {}]
        for i in range(2):
            files[i][f"{self.STEM}shard_{i}.weight"] = ("U8", self.codes[i].shape, self.codes[i].tobytes())
            files[i][f"{self.STEM}shard_{i}.weight_scale"] = ("F8_E4M3", self.scales[i].shape, self.scales[i].tobytes())
        files[1][self.STEM + "weight_scale_2"] = ("F32", (1,), self.s2.tobytes())
        for i, t in enumerate(files):
            write_safetensors(self.d / f"model-0000{i + 1}-of-00002.safetensors", t)
        (self.d / "config.json").write_text("{}")

    def test_rows_from_both_files(self):
        ple = C.ple_table(C.Checkpoint(self.d), S.PLE_DIM)
        self.assertIsInstance(ple, C.PleNvfp4)
        self.assertEqual((ple.rows, ple.nbytes), (8, 8 * 170))
        self.assertEqual([p.name for p in ple.paths], ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
        want = []
        for codes, scales in zip(self.codes, self.scales):
            nib = np.empty((codes.shape[0], S.PLE_DIM), np.uint8)
            nib[:, 0::2], nib[:, 1::2] = codes & 15, codes >> 4
            mag = np.array(E2M1, np.float32)[nib & 7] * np.where(nib & 8, -1, 1).astype(np.float32)
            sc = np.vectorize(ue4m3)(scales).astype(np.float32)
            want.append(S.q8_0(mag * np.repeat(sc, 16, axis=1) * self.s2))
        ple.chunk_rows = 2
        self.assertEqual(b"".join(C._ple_nvfp4_job(j) for j in ple.jobs()), b"".join(want))

    def test_sign_bit_scale_is_refused(self):
        p = self.d / "model-00002-of-00002.safetensors"
        head, base = S.read_safetensors_header(p)
        raw = bytearray(p.read_bytes())
        raw[base + head[self.STEM + "shard_1.weight_scale"]["data_offsets"][0]] |= 0x80
        p.write_bytes(bytes(raw))
        ple = C.ple_table(C.Checkpoint(self.d), S.PLE_DIM)
        with self.assertRaisesRegex(S.ConvertError, "sign bit"):
            for j in ple.jobs():
                C._ple_nvfp4_job(j)

    def test_fp8_table_keeps_its_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            small_checkpoint(d, {self.STEM + "weight_scale": ("BF16", (1,), np.array([0x3C23], "<u2").tobytes()),
                                 self.STEM + "shard_0.weight": ("F8_E4M3", (2, S.PLE_DIM), bytes(2 * S.PLE_DIM))})
            ple = C.ple_table(C.Checkpoint(d), S.PLE_DIM)
            self.assertIsInstance(ple, S.PleFp8)
            self.assertEqual(ple.paths, [d / "model-00001-of-00001.safetensors"])
            self.assertEqual(ple.conversion["src_type"], "F8_E4M3")

    def test_fp8_table_scale_may_be_a_scalar(self):
        """One scale value as shape [1] or as a 0-d scalar []; more than one value is refused."""
        for shape, ok in (((), True), ((2,), False)):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                n = int(np.prod(shape))
                small_checkpoint(d, {self.STEM + "weight_scale": ("F32", shape, np.full(n, 0.005126953125, np.float32).tobytes()),
                                     self.STEM + "shard_0.weight": ("F8_E4M3", (2, S.PLE_DIM), bytes(2 * S.PLE_DIM))})
                if ok:
                    self.assertIsInstance(C.ple_table(C.Checkpoint(d), S.PLE_DIM), S.PleFp8)
                else:
                    with self.assertRaisesRegex(S.ConvertError, "not one BF16 or F32 value"):
                        C.ple_table(C.Checkpoint(d), S.PLE_DIM)


if __name__ == "__main__":
    unittest.main()

