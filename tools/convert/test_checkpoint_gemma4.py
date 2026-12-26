"""Tests for checkpoint_gemma4.py: the vision tower (vision/mmproj), routed experts (NVFP4 and MXFP8), and --mlp-nvfp4
planes on tiny synthetic checkpoints.

    python3 tools/convert/test_checkpoint_gemma4.py
    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_gemma4.py'"""
import concurrent.futures
import json
import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_gemma4 as G  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
import fp4q_cuda  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

VH, VHEADS, VHD, VFF, PATCH, POOL, TABLE, TEXT_H = 8, 2, 4, 12, 2, 3, 5, 16
rng = np.random.default_rng(5)


def bf16_values(shape) -> np.ndarray:
    x = rng.standard_normal(shape).astype(np.float32)
    return (x.view(np.uint32) & 0xFFFF0000).view(np.float32)


class Fixture:
    def __init__(self, d: Path, extra: dict | None = None, vision_cfg: dict | None = None):
        self.v = {}
        V, B = G.VISION, G.VISION + "encoder.layers.0."
        shapes = {V + "patch_embedder.input_proj.weight": (VH, 3 * PATCH * PATCH),
                  V + "patch_embedder.position_embedding_table": (2, TABLE, VH),
                  V + "std_bias": (VH,), V + "std_scale": (VH,),
                  "model.embed_vision.embedding_projection.weight": (TEXT_H, VH),
                  B + "input_layernorm.weight": (VH,), B + "post_attention_layernorm.weight": (VH,),
                  B + "pre_feedforward_layernorm.weight": (VH,), B + "post_feedforward_layernorm.weight": (VH,),
                  B + "self_attn.q_norm.weight": (VHD,), B + "self_attn.k_norm.weight": (VHD,),
                  B + "self_attn.q_proj.linear.weight": (VH, VH), B + "self_attn.k_proj.linear.weight": (VH, VH),
                  B + "self_attn.v_proj.linear.weight": (VH, VH), B + "self_attn.o_proj.linear.weight": (VH, VH),
                  B + "mlp.gate_proj.linear.weight": (VFF, VH), B + "mlp.up_proj.linear.weight": (VFF, VH),
                  B + "mlp.down_proj.linear.weight": (VH, VFF),
                  "model.language_model.norm.weight": (TEXT_H,)}
        shapes.update(extra or {})
        tens = {}
        for k, sh in shapes.items():
            self.v[k] = bf16_values(sh)
            tens[k] = ("BF16", sh, (self.v[k].view(np.uint32) >> 16).astype("<u2").tobytes())
        write_safetensors(d / "model-00001-of-00001.safetensors", tens)
        vc = {"model_type": "gemma4_vision", "hidden_activation": "gelu_pytorch_tanh", "attention_bias": False,
              "use_clipped_linears": False, "standardize": True, "hidden_size": VH, "patch_size": PATCH,
              "pooling_kernel_size": POOL, "num_attention_heads": VHEADS, "head_dim": VHD, "intermediate_size": VFF,
              "num_hidden_layers": 1, "rms_norm_eps": 1e-6, "position_embedding_size": TABLE, "default_output_length": 280,
              "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}}
        vc.update(vision_cfg or {})
        (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "vision_config": vc,
                                                   "text_config": {"model_type": "gemma4_text", "hidden_size": TEXT_H}}))
        (d / "processor_config.json").write_text(json.dumps({"image_processor": {
            "patch_size": PATCH, "pooling_kernel_size": POOL, "do_normalize": False, "image_mean": [0.0] * 3,
            "image_std": [1.0] * 3, "max_soft_tokens": 280}}))


def build(fx_args=None) -> tuple[Fixture, GGUFFile, bytes]:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fx = Fixture(d, **(fx_args or {}))
        ck = C.Checkpoint(d)
        out = d / "mmproj.gguf"
        G.mmproj(ck, out, "Tiny")
        return fx, GGUFFile(out), out.read_bytes()


class VisionTower(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx, cls.g, cls.raw = build()
        cls.t = {x.name: x for x in cls.g.tensors}

    def values(self, name):
        x = self.t[name]
        at = self.g.data_start + x.offset
        if x.type_name == "F32":
            return np.frombuffer(self.raw[at:at + 4 * x.elements], "<f4")
        return (np.frombuffer(self.raw[at:at + 2 * x.elements], "<u2").astype(np.uint32) << 16).view(np.float32)

    def test_the_metadata_is_llama_cpps_gemma4v(self):
        md = self.g.metadata
        self.assertEqual((md["general.architecture"], md["clip.vision.projector_type"]), ("clip", "gemma4v"))
        self.assertEqual([md["clip.vision." + k] for k in ("patch_size", "embedding_length", "feed_forward_length", "block_count",
                                                           "attention.head_count", "projector.scale_factor", "projection_dim")],
                         [PATCH, VH, VFF, 1, VHEADS, POOL, TEXT_H])
        self.assertEqual(md["clip.vision.rope.freq_base"], 100.0)
        self.assertEqual((md["clip.vision.image_mean"], md["clip.vision.image_std"]), ([0.0] * 3, [1.0] * 3))
        self.assertEqual(len(self.t), 1 + 4 + 13)   # the patch embedding, the globals, one block

    def test_the_patch_embedding_is_a_convolution(self):
        # [out][(row, column, channel)] as llama.cpp's convolution [out][channel][row][column]
        pw = self.fx.v[G.VISION + "patch_embedder.input_proj.weight"].reshape(VH, PATCH, PATCH, 3).transpose(0, 3, 1, 2)
        self.assertEqual((self.t["v.patch_embd.weight"].type_name, self.t["v.patch_embd.weight"].shape), ("F32", [PATCH, PATCH, 3, VH]))
        np.testing.assert_array_equal(self.values("v.patch_embd.weight"), pw.reshape(-1))

    def test_the_tensors_move_as_stored(self):
        V, B = G.VISION, G.VISION + "encoder.layers.0."
        self.assertEqual(self.t["v.position_embd.weight"].shape, [VH, TABLE, 2])
        for name, src in (("v.position_embd.weight", V + "patch_embedder.position_embedding_table"), ("v.std_bias", V + "std_bias"),
                          ("v.std_scale", V + "std_scale"), ("mm.input_projection.weight", "model.embed_vision.embedding_projection.weight"),
                          ("v.blk.0.ln1.weight", B + "input_layernorm.weight"),
                          ("v.blk.0.attn_post_norm.weight", B + "post_attention_layernorm.weight"),
                          ("v.blk.0.ln2.weight", B + "pre_feedforward_layernorm.weight"),
                          ("v.blk.0.ffn_post_norm.weight", B + "post_feedforward_layernorm.weight"),
                          ("v.blk.0.attn_q_norm.weight", B + "self_attn.q_norm.weight"),
                          ("v.blk.0.attn_q.weight", B + "self_attn.q_proj.linear.weight"),
                          ("v.blk.0.attn_out.weight", B + "self_attn.o_proj.linear.weight"),
                          ("v.blk.0.ffn_gate.weight", B + "mlp.gate_proj.linear.weight"),
                          ("v.blk.0.ffn_down.weight", B + "mlp.down_proj.linear.weight")):
            np.testing.assert_array_equal(self.values(name), self.fx.v[src].reshape(-1), err_msg=name)
        for name in ("v.blk.0.ln1.weight", "v.std_bias", "v.position_embd.weight"):
            self.assertEqual(self.t[name].type_name, "F32")
        for name in ("v.blk.0.attn_q.weight", "v.blk.0.ffn_up.weight", "mm.input_projection.weight"):
            self.assertEqual(self.t[name].type_name, "BF16")

    def test_an_unknown_vision_tensor_is_refused(self):
        with self.assertRaisesRegex(S.ConvertError, "no pack counterpart"):
            build({"extra": {G.VISION + "encoder.layers.0.layer_scalar": (1,)}})

    def test_clipped_linears_without_clamps_are_refused(self):
        with self.assertRaisesRegex(S.ConvertError, "use_clipped_linears"):
            build({"vision_cfg": {"use_clipped_linears": True}})


def _ref_f8_job(op: str, u16: np.ndarray, K: int, row0: int, rows: int, sc):
    """Direct float64 reference matching the baseline _job semantics."""
    src_rows, src_cols = u16.shape
    x = np.zeros((rows, K), np.float64)
    have = max(0, min(rows, src_rows - row0))
    if have:
        v = S._bf16_to_f32(np.ascontiguousarray(u16[row0:row0 + have]))
        if not np.isfinite(v).all():
            return "a non-finite value"
        x[:have, :src_cols] = v
    with np.errstate(divide="ignore", invalid="ignore"):
        if op == "f8rows":
            x /= np.asarray(sc, np.float64)[:, None]
        else:
            x /= np.float64(sc)
        return Q.e4m3_round(x).tobytes()


class F8LutAndAmax(unittest.TestCase):
    def _write_u16(self, d: Path, name: str, arr: np.ndarray) -> tuple[str, int]:
        p = d / name
        raw = np.ascontiguousarray(arr, dtype="<u2")
        pad = 64
        p.write_bytes(b"\xAA" * pad + raw.tobytes())
        return str(p), pad

    def test_exhaustive_65536_bf16_parity(self):
        all_u16 = np.arange(65536, dtype=np.uint16)
        nonfinite = (all_u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)
        finite_u16 = all_u16[~nonfinite]
        finite_f64 = S._bf16_to_f32(finite_u16).astype(np.float64)
        self.assertEqual(int(nonfinite.sum()), 256)

        # Reshape all 65,280 finite BF16 patterns into a 256-column matrix so both f8 and f8rows run on every finite value.
        cols = 256
        rows = len(finite_u16) // cols
        self.assertEqual(rows * cols, len(finite_u16))
        mat = finite_u16.reshape(rows, cols)

        scales = [
            1.0,
            G._f8_scale(1.0),
            G._f8_scale(float(2.0 ** -133)),
            G._f8_scale(float(S._bf16_to_f32(np.array([0x7F7F], dtype=np.uint16))[0])),
            0.0012345,
            0.3333333,
            1e-38,
            1e38,
            -0.5,
            0.0,
            -0.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ]
        with tempfile.TemporaryDirectory() as td:
            path, off = self._write_u16(Path(td), "all_finite.bin", mat)
            for sc in scales:
                lut = G._f8_lut(sc)
                self.assertTrue((lut[nonfinite] == 0x7F).all(), f"sentinel missing for sc={sc!r}")
                self.assertFalse((lut[~nonfinite] == 0x7F).any(), f"finite collided with sentinel for sc={sc!r}")
                with np.errstate(divide="ignore", invalid="ignore"):
                    ref_lut = Q.e4m3_round(finite_f64 / np.float64(sc))
                np.testing.assert_array_equal(lut[~nonfinite], ref_lut, err_msg=f"LUT mismatch for sc={sc!r}")

                got_f8 = G._job(("f8", path, off, cols, cols, 0, rows, rows, sc))
                ref_f8 = _ref_f8_job("f8", mat, cols, 0, rows, sc)
                self.assertEqual(got_f8, ref_f8, f"_job('f8') mismatch for sc={sc!r}")

            # Verify f8rows matches direct float64 reference across all finite BF16 patterns and varied row scales.
            row_sc = np.array([scales[i % len(scales)] for i in range(rows)], dtype=np.float64)
            got_rows_edge = G._job(("f8rows", path, off, cols, cols, 0, rows, rows, row_sc))
            ref_rows_edge = _ref_f8_job("f8rows", mat, cols, 0, rows, row_sc)
            self.assertEqual(got_rows_edge, ref_rows_edge)

            # Fast path (all finite nonzero row scales) across all 65,280 finite BF16 patterns.
            finite_scales = [1.0, G._f8_scale(1.0), G._f8_scale(float(2.0 ** -133)), 0.0012345, 0.3333333, 1e-38, 1e38, -0.5]
            row_sc_fast = np.array([finite_scales[i % len(finite_scales)] for i in range(rows)], dtype=np.float64)
            got_rows_fast = G._job(("f8rows", path, off, cols, cols, 0, rows, rows, row_sc_fast))
            ref_rows_fast = _ref_f8_job("f8rows", mat, cols, 0, rows, row_sc_fast)
            self.assertEqual(got_rows_fast, ref_rows_fast)

    def test_e4m3_round_f64_midpoints_and_boundaries(self):
        ue = Q.UE4M3.astype(np.float64)
        mids = 0.5 * (ue[:-1] + ue[1:])
        pts = [0.0, -0.0, 2.0 ** -1074, -(2.0 ** -1074), 2.0 ** -1022, 2.0 ** -10,
               448.0, -448.0, 449.0, -449.0, 1e300, -1e300, float("inf"), float("-inf")]
        for v in np.concatenate([ue, mids]):
            p1 = float(np.nextafter(v, np.inf))
            p2 = float(np.nextafter(p1, np.inf))
            m1 = float(np.nextafter(v, -np.inf))
            m2 = float(np.nextafter(m1, -np.inf))
            pts.extend([v, -v, p1, -p1, p2, -p2, m1, -m1, m2, -m2])
        x = np.array(pts, dtype=np.float64)
        ref = Q.e4m3_round(x)
        xc = x.copy()
        out = np.empty(x.shape, dtype=np.uint8)
        G._e4m3_round_f64_inplace(
            xc, xc.view(np.uint64), np.empty(x.shape, dtype=np.uint64),
            np.empty(x.shape, dtype=np.bool_), np.empty(x.shape, dtype=np.bool_),
            np.empty(x.shape, dtype=np.uint8), out,
        )
        np.testing.assert_array_equal(out, ref)

    def test_f8_job_unpadded_padded_zero_and_threads(self):
        local_rng = np.random.default_rng(17)
        vals = local_rng.standard_normal((130, 96)).astype(np.float32) * 3.0
        u16 = (vals.view(np.uint32) >> 16).astype("<u2")
        sc = G._f8_scale(float(np.abs(S._bf16_to_f32(u16)).max()))

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            path, off = self._write_u16(d, "w.bin", u16)
            cases = [
                (96, 0, 130),    # unpadded full
                (96, 16, 64),    # unpadded slice
                (96, 100, 64),   # row-padded tail
                (96, 130, 32),   # pure padding chunk (have == 0)
                (128, 0, 130),   # col-padded
                (128, 96, 64),   # row- and col-padded
            ]
            for K, row0, rows in cases:
                got = G._job(("f8", path, off, 96, K, row0, rows, 130, sc))
                ref = _ref_f8_job("f8", u16, K, row0, rows, sc)
                self.assertEqual(got, ref, (K, row0, rows))

            # Pure padding chunk and padded matrix under degenerate sc=0.0 preserve exact parity.
            for K, row0, rows in ((128, 96, 64), (128, 130, 16)):
                self.assertEqual(
                    G._job(("f8", path, off, 96, K, row0, rows, 130, 0.0)),
                    _ref_f8_job("f8", u16, K, row0, rows, 0.0),
                )

            # All-zero tensor (mixing +0.0 and -0.0) -> _f8_scale(0.0) == 1.0 and all 0x00 codes.
            zeros = np.where(local_rng.random((40, 64)) < 0.5, np.uint16(0x0000), np.uint16(0x8000))
            zpath, zoff = self._write_u16(d, "zeros.bin", zeros)
            self.assertEqual(G._f8_scale(0.0), 1.0)
            got_z = G._job(("f8", zpath, zoff, 64, 128, 0, 64, 40, G._f8_scale(0.0)))
            self.assertEqual(got_z, bytes(64 * 128))

            # Thread-local LUT cache safety across concurrent workers with distinct scales.
            scales = [sc * (0.25 * (i + 1)) for i in range(8)]
            expected = [_ref_f8_job("f8", u16, 96, 0, 130, s) for s in scales]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                got_all = list(ex.map(lambda s: G._job(("f8", path, off, 96, 96, 0, 130, 130, s)), scales * 3))
            self.assertEqual(got_all, expected * 3)

    def test_f8_and_f8rows_reject_nonfinite(self):
        bad_patterns = [0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81, 0x7FFF, 0xFFFF]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for idx, pat in enumerate(bad_patterns):
                u16 = np.full((300, 64), 0x3F80, dtype="<u2")
                # Place the non-finite entry in the tail past the first 256-row sub-chunk too.
                r_pos = 0 if idx % 3 == 0 else (270 if idx % 3 == 1 else 299)
                c_pos = 0 if idx % 2 == 0 else 63
                u16[r_pos, c_pos] = np.uint16(pat)
                path, off = self._write_u16(d, f"bad_{idx}.bin", u16)
                for K, rows in ((64, 300), (128, 320)):
                    self.assertEqual(G._job(("f8", path, off, 64, K, 0, rows, 300, 0.25)), "a non-finite value")
                    self.assertEqual(G._job(("f8", path, off, 64, K, 0, rows, 300, float("inf"))), "a non-finite value")
                    rsc = np.full(rows, 0.25, dtype=np.float32)
                    self.assertEqual(G._job(("f8rows", path, off, 64, K, 0, rows, 300, rsc)), "a non-finite value")

    def test_f8rows_subchunking_and_padding(self):
        local_rng = np.random.default_rng(29)
        src_rows, src_cols = 600, 192
        vals = local_rng.standard_normal((src_rows, src_cols)).astype(np.float32) * 2.5
        vals[17] = 0.0                                     # all-zero row
        vals[256] = np.float32(2.0 ** -133)                # tiny subnormal row
        u16 = (vals.view(np.uint32) >> 16).astype("<u2")
        u16[17, 1::2] = np.uint16(0x8000)                  # mix -0.0 in zero row
        ramax = np.abs(S._bf16_to_f32(u16)).max(-1)
        rsc = Q.f8q_row_scales(ramax)

        with tempfile.TemporaryDirectory() as td:
            path, off = self._write_u16(Path(td), "rows.bin", u16)
            for K, row0, rows in (
                (192, 0, 600),     # unpadded across multiple sub-chunks
                (192, 111, 333),   # unpadded slice across sub-chunk boundaries
                (256, 0, 600),     # col-padded
                (256, 400, 256),   # row- and col-padded
                (256, 600, 32),    # pure padding rows (have == 0)
            ):
                sc_slice = np.ones(rows, dtype=np.float32)
                have = max(0, min(rows, src_rows - row0))
                if have:
                    sc_slice[:have] = rsc[row0:row0 + have]
                got = G._job(("f8rows", path, off, src_cols, K, row0, rows, src_rows, sc_slice))
                ref = _ref_f8_job("f8rows", u16, K, row0, rows, sc_slice)
                self.assertEqual(got, ref, (K, row0, rows))

            # Fallback path with degenerate zero/NaN scales on padded geometry.
            deg_sc = np.full(256, 0.5, dtype=np.float64)
            deg_sc[0] = 0.0
            deg_sc[210] = float("nan")
            deg_sc[240] = float("inf")
            self.assertEqual(
                G._job(("f8rows", path, off, src_cols, 256, 400, 256, src_rows, deg_sc)),
                _ref_f8_job("f8rows", u16, 256, 400, 256, deg_sc),
            )

    def test_row_amax_and_amax_special_values_and_chunking(self):
        special = np.array([
            [0x0000, 0x0000, 0x0000, 0x0000],  # +0.0
            [0x8000, 0x8000, 0x8000, 0x8000],  # all -0.0 -> +0.0
            [0x0000, 0x8000, 0x0000, 0x8000],  # mixed +/-0.0
            [0x0001, 0x8002, 0x0003, 0x8001],  # subnormals
            [0x007F, 0x8080, 0x0001, 0x807F],  # subnormal vs min normal
            [0x3F80, 0xBF80, 0x4000, 0xC040],  # normal signed values
            [0x7F7F, 0xFF7E, 0x3F80, 0xBF80],  # +max finite
            [0x7F7E, 0xFF7F, 0x3F80, 0xBF80],  # -max finite
            [0x7F7F, 0x7F80, 0x0000, 0x3F80],  # +inf
            [0x7F7F, 0xFF80, 0x0000, 0x3F80],  # -inf
            [0x7F80, 0x7F81, 0x0000, 0x3F80],  # +inf + sNaN -> NaN
            [0xFF80, 0xFF81, 0x0000, 0x3F80],  # -inf + -sNaN -> NaN
            [0x3F80, 0x7FC0, 0x0000, 0xBF80],  # finite + qNaN -> NaN
            [0x7F81, 0xFFFF, 0x7FC0, 0xFF81],  # all NaNs -> NaN
        ], dtype="<u2")
        local_rng = np.random.default_rng(31)
        # Multi-chunk matrix (> _AMAX_CHUNK_ELEMS = 131072 elements) to exercise chunk loop and tail.
        big = (local_rng.standard_normal((600, 256)).astype(np.float32).view(np.uint32) >> 16).astype("<u2")
        empty = np.empty((0, 8), dtype="<u2")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_safetensors(d / "model-00001-of-00001.safetensors", {
                "special": ("BF16", list(special.shape), special.tobytes()),
                "finite_only": ("BF16", list(special[:8].shape), special[:8].tobytes()),
                "with_inf": ("BF16", list(special[:10].shape), special[:10].tobytes()),
                "big": ("BF16", list(big.shape), big.tobytes()),
                "empty": ("BF16", list(empty.shape), empty.tobytes()),
            })
            (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}))
            ck = C.Checkpoint(d)

            got = G._row_amax(ck, "special")
            ref = np.abs(S._bf16_to_f32(special)).max(-1)
            self.assertEqual(got.dtype, np.float32)
            np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
            fin = ~np.isnan(ref)
            np.testing.assert_array_equal(got[fin].view(np.uint32), ref[fin].view(np.uint32))
            self.assertEqual(int(got[1].view(np.uint32)), 0)     # -0.0 becomes +0.0
            self.assertTrue(np.isnan(G._amax(ck, "special")))

            ref_fin = np.abs(S._bf16_to_f32(special[:8])).max(-1)
            self.assertEqual(G._amax(ck, "finite_only"), float(ref_fin.max()))
            self.assertEqual(G._amax(ck, "with_inf"), float("inf"))

            got_big = G._row_amax(ck, "big")
            ref_big = np.abs(S._bf16_to_f32(big)).max(-1)
            np.testing.assert_array_equal(got_big.view(np.uint32), ref_big.view(np.uint32))
            self.assertEqual(G._amax(ck, "big"), float(ref_big.max()))

            got_empty = G._row_amax(ck, "empty")
            self.assertEqual((got_empty.shape, got_empty.dtype), ((0,), np.float32))
            # Clear temporary test keys from module-level caches.
            for k in ("special", "finite_only", "with_inf", "big", "empty"):
                G._ROW_AMAX.pop((str(ck.dir), k), None)
                G._AMAX.pop((str(ck.dir), k), None)


class TextNvfp4AndMxfp8(unittest.TestCase):
    def _write_moe_checkpoint(self, d: Path):
        h, ff, moe_ff, n_exp = 128, 128, 64, 3
        vals, tens = {}, {}

        def add(name, sh, positive=False):
            v = bf16_values(sh)
            if positive:
                v = ((np.abs(v) + np.float32(0.25)).view(np.uint32) & 0xFFFF0000).view(np.float32)
            vals[name] = v
            tens[name] = ("BF16", sh, (v.view(np.uint32) >> 16).astype("<u2").tobytes())

        P = G.TEXT
        for l in range(2):
            L = f"{P}layers.{l}."
            add(L + "experts.gate_up_proj", (n_exp, 2 * moe_ff, h))
            add(L + "experts.down_proj", (n_exp, h, moe_ff))
            add(L + "router.per_expert_scale", (n_exp,), positive=True)
        write_safetensors(d / "model-00001-of-00001.safetensors", tens)
        tc = {"model_type": "gemma4_text", "num_hidden_layers": 2, "num_experts": n_exp,
              "hidden_size": h, "intermediate_size": ff, "moe_intermediate_size": moe_ff}
        (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": tc}))
        return vals, h, moe_ff, n_exp

    def test_layer_lists(self):
        self.assertEqual(G.parse_layers("0, 5,10-12"), [0, 5, 10, 11, 12])
        self.assertEqual(G.parse_layers(None), [])
        for text in ("12-10", "1-", "-1", "1-2-3", "all"):
            with self.subTest(text=text), self.assertRaisesRegex(S.ConvertError, "neither a layer N nor a range"):
                G.parse_layers("0," + text)

    def test_experts_nvfp4_and_mxfp8_match_cpu_reference_and_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            vals, h, moe_ff, n_exp = self._write_moe_checkpoint(d)
            ck = C.Checkpoint(d)
            exp = G.Experts(ck, frozenset({1}))
            with multiprocessing.Pool(1) as pool:
                got = b"".join(exp.chunks(pool))
            with mock.patch.object(fp4q_cuda, "rows_bf16", new=lambda *_: None):
                cpu_fallback = b"".join(G._job(j) for j in exp.jobs())
            self.assertEqual(got, cpu_fallback)
            self.assertEqual(len(got), exp.total)

            # Check layer 0's NVFP4 blobs directly against checkpoint_qwen35.fp4q_rows.
            L0 = f"{G.TEXT}layers.0."
            gu = vals[L0 + "experts.gate_up_proj"]
            dn = vals[L0 + "experts.down_proj"]
            pes = vals[L0 + "router.per_expert_scale"]
            want_l0 = []
            for e in range(n_exp):
                parts, scales = [], []
                for mat in (gu[e, :moe_ff], gu[e, moe_ff:], dn[e]):
                    gs = Q.fp4q_global(float(np.abs(mat).max()))
                    c, sc = Q.fp4q_rows(mat, gs)
                    parts.append(C.nvfp4_rows(c, sc).tobytes())
                    scales.append(gs)
                tail = np.array([scales[0], scales[1], np.float32(scales[2]) * np.float32(pes[e]), 0.0], dtype="<f4")
                want_l0.extend(parts + [tail.tobytes()])
            l0_bytes = b"".join(want_l0)
            self.assertEqual(got[:len(l0_bytes)], l0_bytes)

    def test_mlp_nvfp4_planes_match_cpu_reference_and_fallback(self):
        h, ff, vocab, hd = 256, 256, 16, 128
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            G._AMAX.clear()
            G._ROW_AMAX.clear()
            vals, tens = {}, {}

            def add(name, sh):
                v = bf16_values(sh)
                vals[name] = v
                tens[name] = ("BF16", sh, (v.view(np.uint32) >> 16).astype("<u2").tobytes())

            P, L = G.TEXT, f"{G.TEXT}layers.0."
            add(P + "embed_tokens.weight", (vocab, h))
            add(P + "norm.weight", (h,))
            add(L + "input_layernorm.weight", (h,))
            add(L + "self_attn.q_proj.weight", (2 * hd, h))
            add(L + "self_attn.k_proj.weight", (hd, h))
            add(L + "self_attn.v_proj.weight", (hd, h))
            add(L + "self_attn.o_proj.weight", (h, 2 * hd))
            add(L + "self_attn.q_norm.weight", (hd,))
            add(L + "self_attn.k_norm.weight", (hd,))
            add(L + "post_attention_layernorm.weight", (h,))
            add(L + "pre_feedforward_layernorm.weight", (h,))
            add(L + "mlp.gate_proj.weight", (ff, h))
            add(L + "mlp.up_proj.weight", (ff, h))
            add(L + "mlp.down_proj.weight", (h, ff))
            add(L + "post_feedforward_layernorm.weight", (h,))
            add(L + "layer_scalar", (1,))
            write_safetensors(d / "model-00001-of-00001.safetensors", tens)
            tc = {"model_type": "gemma4_text", "num_hidden_layers": 1, "hidden_size": h, "intermediate_size": ff,
                  "vocab_size": vocab, "num_attention_heads": 2, "num_key_value_heads": 1,
                  "num_global_key_value_heads": 1, "head_dim": hd, "global_head_dim": hd,
                  "layer_types": ["sliding_attention"], "enable_moe_block": False, "attention_k_eq_v": False,
                  "attention_bias": False, "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0,
                  "use_double_wide_mlp": False, "hidden_activation": "gelu_pytorch_tanh", "tie_word_embeddings": True}
            (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": tc}))
            ck = C.Checkpoint(d)
            plan = G.Plan(ck, None, mlp_nvfp4=True)
            with multiprocessing.Pool(1) as pool:
                got = b"".join(plan.chunks("blk.0.ffn_gate.weight", pool))
            with mock.patch.object(fp4q_cuda, "rows_bf16", new=lambda *_: None), \
                 mock.patch.object(S, "bounded_imap", side_effect=lambda _pool, fn, jobs, _depth: (fn(j) for j in jobs)):
                cpu_fallback = b"".join(plan.chunks("blk.0.ffn_gate.weight", None))
            self.assertEqual(got, cpu_fallback)

            mat = vals[L + "mlp.gate_proj.weight"]
            gs = Q.fp4q_global(float(np.abs(mat).max()))
            c, sc = Q.fp4q_rows(mat, gs)
            want = c.tobytes() + Q.nvfp4_scale_tiles(sc).tobytes()
            self.assertEqual(got, want)


class HeadEmbeddingTest(unittest.TestCase):
    H, FF, VOCAB, HD = 128, 128, 16, 64

    def _write_text_checkpoint(self, d: Path, tied: object = True, top_tied: object = None,
                               with_lm_head: bool = False, extra_tensors: dict | None = None):
        G._AMAX.clear()
        G._ROW_AMAX.clear()
        h, ff, vocab, hd = self.H, self.FF, self.VOCAB, self.HD
        vals, tens = {}, {}

        def add(name, sh):
            v = bf16_values(sh)
            vals[name] = v
            tens[name] = ("BF16", sh, (v.view(np.uint32) >> 16).astype("<u2").tobytes())

        P, L = G.TEXT, f"{G.TEXT}layers.0."
        add(P + "embed_tokens.weight", (vocab, h))
        if with_lm_head:
            add("lm_head.weight", (vocab, h))
        add(P + "norm.weight", (h,))
        add(L + "input_layernorm.weight", (h,))
        add(L + "self_attn.q_proj.weight", (2 * hd, h))
        add(L + "self_attn.k_proj.weight", (hd, h))
        add(L + "self_attn.v_proj.weight", (hd, h))
        add(L + "self_attn.o_proj.weight", (h, 2 * hd))
        add(L + "self_attn.q_norm.weight", (hd,))
        add(L + "self_attn.k_norm.weight", (hd,))
        add(L + "post_attention_layernorm.weight", (h,))
        add(L + "pre_feedforward_layernorm.weight", (h,))
        add(L + "mlp.gate_proj.weight", (ff, h))
        add(L + "mlp.up_proj.weight", (ff, h))
        add(L + "mlp.down_proj.weight", (h, ff))
        add(L + "post_feedforward_layernorm.weight", (h,))
        add(L + "layer_scalar", (1,))
        if extra_tensors:
            tens.update(extra_tensors)
        write_safetensors(d / "model-00001-of-00001.safetensors", tens)
        tc = {"model_type": "gemma4_text", "num_hidden_layers": 1, "hidden_size": h, "intermediate_size": ff,
              "vocab_size": vocab, "num_attention_heads": 2, "num_key_value_heads": 1,
              "num_global_key_value_heads": 1, "head_dim": hd, "global_head_dim": hd,
              "layer_types": ["sliding_attention"], "enable_moe_block": False, "attention_k_eq_v": False,
              "attention_bias": False, "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0,
              "use_double_wide_mlp": False, "hidden_activation": "gelu_pytorch_tanh"}
        if tied is not None:
            tc["tie_word_embeddings"] = tied
        cfg = {"model_type": "gemma4", "text_config": tc}
        if top_tied is not None:
            cfg["tie_word_embeddings"] = top_tied
        (d / "config.json").write_text(json.dumps(cfg))
        return vals

    def test_tied_head_uses_embed_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            vals = self._write_text_checkpoint(d, tied=True, with_lm_head=False)
            plan = G.Plan(C.Checkpoint(d), None)
            self.assertTrue(plan.tied)
            self.assertEqual(plan.tensors["output.weight"].src, G.TEXT + "embed_tokens.weight")
            self.assertEqual(plan.tensors["output.scale"].src, G.TEXT + "embed_tokens.weight")
            emb = vals[G.TEXT + "embed_tokens.weight"]
            want_sc = Q.f8q_row_scales(np.abs(emb).max(-1))
            want_codes = Q.e4m3_round(emb.astype(np.float64) / want_sc.astype(np.float64)[:, None]).tobytes()
            self.assertEqual(plan.float_bytes("output.scale"), want_sc.astype("<f4").tobytes())
            with multiprocessing.Pool(1) as pool:
                self.assertEqual(b"".join(plan.chunks("output.weight", pool)), want_codes)

    def test_untied_head_uses_lm_head_and_keeps_embed_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            vals = self._write_text_checkpoint(d, tied=False, top_tied=False, with_lm_head=True)
            plan = G.Plan(C.Checkpoint(d), None)
            self.assertFalse(plan.tied)
            self.assertEqual(plan.tensors["token_embd.weight"].src, G.TEXT + "embed_tokens.weight")
            self.assertEqual(plan.tensors["output.weight"].src, "lm_head.weight")
            self.assertEqual(plan.tensors["output.scale"].src, "lm_head.weight")
            emb = vals[G.TEXT + "embed_tokens.weight"]
            head = vals["lm_head.weight"]
            self.assertEqual(plan.float_bytes("token_embd.weight"),
                             (emb.view(np.uint32) >> 16).astype("<u2").tobytes())
            want_sc = Q.f8q_row_scales(np.abs(head).max(-1))
            want_codes = Q.e4m3_round(head.astype(np.float64) / want_sc.astype(np.float64)[:, None]).tobytes()
            self.assertEqual(plan.float_bytes("output.scale"), want_sc.astype("<f4").tobytes())
            with multiprocessing.Pool(1) as pool:
                got_codes = b"".join(plan.chunks("output.weight", pool))
            self.assertEqual(got_codes, want_codes)
            emb_sc = Q.f8q_row_scales(np.abs(emb).max(-1))
            self.assertNotEqual(got_codes, Q.e4m3_round(emb.astype(np.float64) / emb_sc.astype(np.float64)[:, None]).tobytes())

    def test_untied_validation_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._write_text_checkpoint(d, tied=False, with_lm_head=False)
            with self.assertRaisesRegex(S.ConvertError, "no tensor lm_head\\.weight"):
                G.Plan(C.Checkpoint(d), None)

            self._write_text_checkpoint(d, tied=True, with_lm_head=True)
            with self.assertRaisesRegex(S.ConvertError, "tie_word_embeddings is True.*lm_head\\.weight"):
                G.Plan(C.Checkpoint(d), None)

            self._write_text_checkpoint(d, tied=True, top_tied=False, with_lm_head=True)
            with self.assertRaisesRegex(S.ConvertError, "disagrees"):
                G.Plan(C.Checkpoint(d), None)

            self._write_text_checkpoint(d, tied="false", with_lm_head=True)
            with self.assertRaisesRegex(S.ConvertError, "expected bool"):
                G.Plan(C.Checkpoint(d), None)

            self._write_text_checkpoint(d, tied=False, with_lm_head=True,
                                        extra_tensors={"lm_head.bias": ("BF16", (self.VOCAB,), bytes(2 * self.VOCAB))})
            with self.assertRaisesRegex(S.ConvertError, "no pack counterpart.*lm_head\\.bias"):
                G.Plan(C.Checkpoint(d), None)

            self._write_text_checkpoint(d, tied=False, with_lm_head=False,
                                        extra_tensors={"lm_head.weight": ("F32", (self.VOCAB, self.H),
                                                                          bytes(4 * self.VOCAB * self.H))})
            with self.assertRaisesRegex(S.ConvertError, "lm_head\\.weight is F32"):
                G.Plan(C.Checkpoint(d), None)


if __name__ == "__main__":
    unittest.main()
