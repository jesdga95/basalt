"""Bit-exact parity tests for IEEE-754 E4M3/UE4M3 rounding, MXFP8/FP8 row quantization, and SIMD fp4q_rows.

    python3 tools/convert/test_fp8_mxfp8_fp4q.py
    python3 -m unittest discover -s tools/convert -p 'test_fp8_mxfp8_fp4q.py'"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
import model_sections as S  # noqa: E402


def _ref_ue4m3_round(x: np.ndarray) -> np.ndarray:
    ue64 = Q.UE4M3.astype(np.float64)
    x64 = np.minimum(np.asarray(x, dtype=np.float64), 448.0)
    i = np.clip(np.searchsorted(ue64, x64), 1, 126)
    lo, hi = ue64[i - 1], ue64[i]
    up = (x64 - lo > hi - x64) | ((x64 - lo == hi - x64) & (i % 2 == 0))
    return np.where(up, i, i - 1).astype(np.uint8)


def _ref_e4m3_round(x: np.ndarray) -> np.ndarray:
    c = _ref_ue4m3_round(np.abs(x))
    return c | np.where((x < 0) & (c > 0), 0x80, 0).astype(np.uint8)


def _ref_mxfp8_matrix(x: np.ndarray) -> bytes:
    rows, K = x.shape
    b = x.reshape(rows, K // 32, 32).astype(np.float64)
    amax = np.abs(b).max(axis=2)
    e = np.frexp(amax / 448.0)[1].astype(np.int64)
    e = np.where(amax <= np.ldexp(448.0, e - 1), e - 1, e)
    e = np.where(amax > np.ldexp(448.0, e), e + 1, e)
    e = np.clip(np.where(amax > 0, e, -127), -127, 127)
    codes = _ref_e4m3_round(np.ldexp(b, -e[:, :, None])).reshape(rows, K)
    return C.mxfp8_rows(codes, (e + 127).astype(np.uint8)).tobytes()


def _ref_fp8_row_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = C.E4M3[:0x7F].astype(np.float64)
    amax = np.max(np.abs(x), axis=1)
    zero = amax == np.float32(0.0)
    raw = (amax.astype(np.float64) / 448.0).astype(np.float32)
    bits = raw.view(np.uint32).astype(np.uint64)
    words = ((bits + np.uint64(0x7FFF) + ((bits >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)).astype(np.uint16)
    words[(words == 0) & ~zero] = 1
    scale = (words.astype(np.uint32) << 16).view(np.float32)
    recip = np.zeros(scale.shape, dtype=np.float32)
    recip[~zero] = (1.0 / scale[~zero].astype(np.float64)).astype(np.float32)
    v = np.clip((x.astype(np.float64) * recip[:, None].astype(np.float64)).astype(np.float32), -448.0, 448.0)
    mag = np.abs(v).astype(np.float64)
    upper = np.minimum(np.searchsorted(pos, mag, side="left").astype(np.int16), 0x7E)
    lower = np.maximum(upper - 1, 0)
    dl = mag - pos[lower]
    du = pos[upper] - mag
    up = (du < dl) | ((du == dl) & ((upper & 1) == 0))
    codes = np.where(up, upper, lower).astype(np.uint8)
    codes |= np.where(np.signbit(v), 0x80, 0).astype(np.uint8)
    codes[zero] = 0
    words[zero] = 0
    return codes, words


def _ref_fp4q_rows(x: np.ndarray, gs: np.float32, col_weight: np.ndarray | None = None):
    rows, K = x.shape
    g = x.reshape(rows, K // 16, 16)
    cw = None if col_weight is None else np.asarray(col_weight, np.float32).reshape(1, K // 16, 16)
    c0 = _ref_ue4m3_round(np.abs(g).max(-1) / (np.float32(6) * gs)).astype(np.int32)
    best_err = best_code = None
    for d in sorted(Q.FP4Q_STEPS, key=abs):
        c = np.clip(c0 + d, 0, 126)
        sd = Q.UE4M3[c] * gs
        inv = np.where(sd > 0, np.float32(1) / np.where(sd > 0, sd, 1), 0).astype(np.float32)
        q = Q.e2m1_round(g * inv[..., None])
        e2 = (Q.E2M1[q].astype(np.float32) * sd[..., None] - g) ** 2
        err = (e2 if cw is None else e2 * cw).sum(-1)
        if best_err is None:
            best_err, best_code = err, c
        else:
            better = err < best_err
            best_err, best_code = np.where(better, err, best_err), np.where(better, c, best_code)
    sd = Q.UE4M3[best_code] * gs
    inv = np.where(sd > 0, np.float32(1) / np.where(sd > 0, sd, 1), 0).astype(np.float32)
    q = Q.e2m1_round(g * inv[..., None]).reshape(rows, K)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8), best_code.astype(np.uint8)


class Fp8Mxfp8Fp4qParityTest(unittest.TestCase):
    """Bit-exact parity checks for IEEE-754 E4M3/UE4M3 rounding, MXFP8/FP8 row quantization, and SIMD fp4q_rows."""

    def test_ue4m3_and_e4m3_round_edges_and_shapes(self):
        ue64 = Q.UE4M3.astype(np.float64)
        mids = 0.5 * (ue64[:-1] + ue64[1:])
        rng = np.random.default_rng(19)

        # Float32: every E4M3 value and midpoint +- 1..2 ULP, subnormals, overflow, +-0.0, negatives, +-inf, +-nan.
        pts32 = [0.0, -0.0, -1e-20, -1.0, -np.inf, 448.0, 500.0, 3.4028235e38, np.inf, np.nan, -np.nan,
                 2.0 ** -149, 2.0 ** -140, 2.0 ** -127, 2.0 ** -126, 2.0 ** -10, 2.0 ** -6]
        for v in np.concatenate([ue64, mids]):
            f = np.float32(v)
            lo1 = np.nextafter(f, np.float32(-np.inf))
            hi1 = np.nextafter(f, np.float32(np.inf))
            pts32.extend([np.nextafter(lo1, np.float32(-np.inf)), lo1, f, hi1, np.nextafter(hi1, np.float32(np.inf))])
        bf16_all = S._bf16_to_f32(np.arange(65536, dtype=np.uint16))
        bf16_fin = bf16_all[np.isfinite(bf16_all)]
        rand32 = np.exp(rng.uniform(-40, 10, 70000)).astype(np.float32)
        x32_pos = np.concatenate([np.array(pts32, np.float32), np.abs(bf16_fin), rand32])
        x32_sgn = np.concatenate([x32_pos, -x32_pos])

        np.testing.assert_array_equal(Q.ue4m3_round(x32_pos), _ref_ue4m3_round(x32_pos))
        np.testing.assert_array_equal(Q.e4m3_round(x32_sgn), _ref_e4m3_round(x32_sgn))
        self.assertFalse((Q.e4m3_round(x32_sgn) == 0x80).any())

        # Float64: fine boundaries (2^-10 +- 2^-60, 2^-6 +- 2^-58), subnormals, every midpoint +- 1 ULP, overflow, +-nan.
        pts64 = [0.0, -0.0, -1e-20, -1.0, -np.inf, 448.0, 500.0, 3.4028235e38, 1e300, np.inf, np.nan, -np.nan,
                 2.0 ** -1074, 2.0 ** -1022, 2.0 ** -149, 2.0 ** -126,
                 2.0 ** -10 - 2.0 ** -60, 2.0 ** -10, 2.0 ** -10 + 2.0 ** -60,
                 2.0 ** -6 - 2.0 ** -58, 2.0 ** -6, 2.0 ** -6 + 2.0 ** -58]
        for v in np.concatenate([ue64, mids]):
            pts64.extend([np.nextafter(v, -np.inf), v, np.nextafter(v, np.inf)])
        rand64 = np.exp(rng.uniform(-40, 10, 70000))
        x64_pos = np.concatenate([np.array(pts64, np.float64), rand64])
        x64_sgn = np.concatenate([x64_pos, -x64_pos])

        np.testing.assert_array_equal(Q.ue4m3_round(x64_pos), _ref_ue4m3_round(x64_pos))
        np.testing.assert_array_equal(Q.e4m3_round(x64_sgn), _ref_e4m3_round(x64_sgn))
        self.assertFalse((Q.e4m3_round(x64_sgn) == 0x80).any())

        # Shapes (0D, empty, 1D, 2D, 3D), non-contiguous views, and non-native byte order.
        for dt in (np.float32, np.float64, ">f4", ">f8"):
            a = rng.standard_normal((6, 10, 8)).astype(dt) * 20
            for view in (a, a[:, ::2, ::-1], a.transpose(2, 0, 1), a[0, 0, 0], a[:0]):
                v_pos = np.abs(view)
                np.testing.assert_array_equal(Q.ue4m3_round(v_pos), _ref_ue4m3_round(v_pos))
                np.testing.assert_array_equal(Q.e4m3_round(view), _ref_e4m3_round(view))

    def test_mxfp8_matrix_bit_exact(self):
        rng = np.random.default_rng(23)
        # Float32: multi-chunk (> 131072 elems), zero rows/blocks, -0.0, subnormals, 448*2^k +- 1 ULP, overflow.
        x32 = (rng.standard_normal((1040, 256)) * 0.1).astype(np.float32)
        x32[0, :] = 0.0
        x32[1, :32] = -0.0
        x32[2, :32] = np.float32(2.0 ** -149)
        x32[2, 32:64] = np.float32(-2.0 ** -130)
        x32[2, 64:96] = np.float32(2.0 ** -126)
        b_edge = np.float32(448.0 * (2.0 ** -127))
        x32[3, 0] = np.nextafter(b_edge, np.float32(0.0))
        x32[3, 32] = b_edge
        x32[3, 64] = np.nextafter(b_edge, np.float32(np.inf))
        x32[4, 0] = np.nextafter(np.float32(448.0), np.float32(0.0))
        x32[4, 32] = np.float32(448.0)
        x32[4, 64] = np.nextafter(np.float32(448.0), np.float32(np.inf))
        x32[5, :32] = np.float32(3.4028235e38)
        x32[5, 32:64] = np.float32(-3.4028235e38)
        self.assertEqual(C.mxfp8_matrix(x32), _ref_mxfp8_matrix(x32))
        self.assertEqual(C.mxfp8_matrix(x32[::2]), _ref_mxfp8_matrix(x32[::2]))
        self.assertEqual(C.mxfp8_matrix(x32[:4, :].astype(">f4")), _ref_mxfp8_matrix(x32[:4, :].astype(">f4")))
        self.assertEqual(C.mxfp8_matrix(np.empty((0, 128), np.float32)), b"")

        # Float64: includes e == +127 clamp (1e40), fine sub-ULP offsets, and tiny normals/subnormals.
        x64 = rng.standard_normal((12, 256)) * 0.1
        x64[0, :] = 0.0
        x64[1, :32] = 1e40
        x64[2, :32] = -1e45
        x64[3, 0] = 448.0
        x64[3, 1] = 1.0625 + 2.0 ** -40
        x64[3, 2] = -(1.0625 + 2.0 ** -40)
        x64[4, :32] = 2.0 ** -1050
        x64[4, 32:64] = 2.0 ** -1022
        self.assertEqual(C.mxfp8_matrix(x64), _ref_mxfp8_matrix(x64))
        self.assertEqual(C.mxfp8_matrix(x64[::2]), _ref_mxfp8_matrix(x64[::2]))
        # Subnormal float64 below 448 * 2^-1074 still clamps scale exponent to -127 (byte 0).
        tiny64 = np.full((1, 128), 2.0 ** -1070, dtype=np.float64)
        self.assertEqual(C.mxfp8_matrix(tiny64), bytes(132))
        # Non-finite values (NaN / +-inf) are rejected cleanly with ConvertError in both dtypes.
        for dt in (np.float32, np.float64):
            for bad in (np.inf, -np.inf, np.nan, -np.nan):
                m = np.full((2, 128), 0.1, dtype=dt)
                m[1, 37] = dt(bad)
                with self.assertRaisesRegex(S.ConvertError, "non-finite"):
                    C.mxfp8_matrix(m)

    def test_fp8_row_quantize_bit_exact(self):
        rng = np.random.default_rng(29)
        x = (rng.standard_normal((600, 256)) * 0.25).astype(np.float32)
        x[0, :] = 0.0
        x[1, :] = -0.0
        x[2, 0] = np.float32(1.0)
        x[2, 1] = np.float32(-0.0)
        x[2, 2] = np.float32(-1e-12)              # rounds to -0 (0x80) on a non-zero row
        x[2, 3] = np.float32(1e-12)
        x[3, 0] = np.float32(3.4028235e38)
        x[3, 1] = np.float32(-3.4028235e38)
        x[4, 0] = np.float32(2.0 ** -149)         # subnormal BF16 scale (recip overflows to inf)
        x[4, 1] = np.float32(-2.0 ** -149)
        x[4, 2] = np.float32(-0.0)
        x[4, 3:] = np.float32(0.0)
        x[5, 0] = np.float32(2.0 ** -126)
        x[5, 1] = np.float32(-2.0 ** -130)
        with np.errstate(over="ignore", invalid="ignore"):
            got_c, got_w = C.fp8_row_quantize(x)
            ref_c, ref_w = _ref_fp8_row_quantize(x)
        np.testing.assert_array_equal(got_c, ref_c)
        np.testing.assert_array_equal(got_w, ref_w)
        self.assertEqual(int(got_c[2, 1]), 0x80)
        self.assertEqual(int(got_c[2, 2]), 0x80)
        self.assertTrue((got_c[1] == 0).all() and int(got_w[1]) == 0)

        # Non-contiguous view, float64 input, and empty shape.
        xc = x[:16, ::2]
        with np.errstate(over="ignore", invalid="ignore"):
            np.testing.assert_array_equal(C.fp8_row_quantize(xc)[0], _ref_fp8_row_quantize(xc)[0])
            np.testing.assert_array_equal(C.fp8_row_quantize(xc)[1], _ref_fp8_row_quantize(xc)[1])
        x64 = x[:8].astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            np.testing.assert_array_equal(C.fp8_row_quantize(x64)[0], _ref_fp8_row_quantize(x64)[0])
            np.testing.assert_array_equal(C.fp8_row_quantize(x64)[1], _ref_fp8_row_quantize(x64)[1])
        ec, ew = C.fp8_row_quantize(np.empty((0, 64), np.float32))
        self.assertEqual((ec.shape, ew.shape), ((0, 64), (0,)))

    def test_fp4q_rows_bit_exact(self):
        rng = np.random.default_rng(31)
        # Multi-chunk (> 32768 elems) random matrix with outliers, zero groups, and -0.0.
        x = (rng.standard_normal((160, 256)) * 0.05).astype(np.float32)
        x[:, 7] *= 12.0
        x[0, :32] = 0.0
        x[1, :16] = -0.0
        x[2, :16] = np.float32(1.0)               # exact representable tie-breaking
        x[3, :16] = np.float32(-2.0)
        gs = Q.fp4q_global(float(np.abs(x).max()))
        cw = rng.uniform(0.0, 4.0, size=(256,)).astype(np.float32)
        cw[:16] = 0.0

        for w in (None, cw):
            gc, gs_out = Q.fp4q_rows(x, gs, w)
            rc, rs_out = _ref_fp4q_rows(x, gs, w)
            np.testing.assert_array_equal(gc, rc)
            np.testing.assert_array_equal(gs_out, rs_out)

        # Every E2M1 midpoint (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0) +- 1 ULP, saturation (> 6), and +-0.0.
        mids = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
        vals = [0.0, -0.0, 6.0, -6.0, 6.5, -6.5, 100.0, -100.0]
        for m in mids:
            f = np.float32(m)
            for sgn in (np.float32(1.0), np.float32(-1.0)):
                v = sgn * f
                vals.extend([np.nextafter(v, np.float32(-np.inf)), v, np.nextafter(v, np.float32(np.inf))])
        pad = (-len(vals)) % 64
        xm = np.array(vals + [0.0] * pad, dtype=np.float32).reshape(-1, 64)
        for gs_m in (np.float32(1.0), np.float32(0.125), np.float32(1e-37)):
            with np.errstate(over="ignore", invalid="ignore"):
                gc, gs_out = Q.fp4q_rows(xm, gs_m)
                rc, rs_out = _ref_fp4q_rows(xm, gs_m)
            np.testing.assert_array_equal(gc, rc)
            np.testing.assert_array_equal(gs_out, rs_out)

        # Non-contiguous slices (such as fp4q_gptq's 16-column slices) and empty matrix.
        sub = x[::2, 16:48]
        gc, gs_out = Q.fp4q_rows(sub, gs, cw[16:48])
        rc, rs_out = _ref_fp4q_rows(sub, gs, cw[16:48])
        np.testing.assert_array_equal(gc, rc)
        np.testing.assert_array_equal(gs_out, rs_out)
        ec, es = Q.fp4q_rows(np.empty((0, 64), np.float32), gs)
        self.assertEqual((ec.shape, es.shape), ((0, 32), (0, 4)))


if __name__ == "__main__":
    unittest.main()
