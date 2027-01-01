"""Tests for exl3.py on synthetic tiles.

    python3 -m unittest discover -s tools/convert -p 'test_exl3.py'"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exl3 as X  # noqa: E402


NGRAM_SUMS = {160: (0x65c72248, 0xe38af004, 0xc013affc, 0x01541584, 0x116b08d8, 0xbc7c6740, 0xe1eb33f8, 0xeb39dcc8),
              128: (0xb706e768, 0xb01a1984, 0x492923d4, 0x5b27ff6c, 0x58533f84, 0xd17d4de0, 0x41488468, 0x2356dc08)}


def slow_states(tile: np.ndarray, k2: int) -> list:
    """One tile's states read bit by bit: the stream is the uint32 words, most significant bit first."""
    words = tile.view("<u4")
    bits = [(int(w) >> (31 - i)) & 1 for w in words for i in range(32)]
    out, end = [], 0
    for t in range(256):
        end += k2 // 2 + (k2 % 2 and t % 2)
        s = 0
        for i in range(end - 16, end):
            s = (s << 1) | bits[i % len(bits)]
        out.append(s)
    return out


def ref_tile_states(tiles: np.ndarray) -> np.ndarray:
    """Verbatim uint64 per-step reference for tile_states."""
    tiles = np.ascontiguousarray(tiles).view("<u2")
    k2 = X.k2_of_words(tiles.shape[-1])
    w = tiles.reshape(-1, tiles.shape[-1]).view("<u4").astype(np.uint64)
    nw = w.shape[1]
    out = np.empty((w.shape[0], 256), np.uint16)
    for t, e in enumerate(X.step_ends(k2)):
        hi = (int(e) - 1) // 32
        lo = (hi - 1) % nw
        out[:, t] = (((w[:, lo] << np.uint64(32)) | w[:, hi]) >> np.uint64((hi + 1) * 32 - int(e))) & np.uint64(0xFFFF)
    return out


def ref_reconstruct(trellis: np.ndarray) -> np.ndarray:
    """Verbatim reference for reconstruct."""
    kt, nt, words = trellis.shape
    v = X.mul1_table()[ref_tile_states(trellis.reshape(-1, words))]
    tile = np.empty_like(v)
    tile[:, X.PERM] = v
    return tile.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(kt * 16, nt * 16)


def ref_hadamard(n: int = X.HAD) -> np.ndarray:
    """Uncached reference for hadamard."""
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def ref_weight(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """Verbatim reference for weight."""
    inner = ref_reconstruct(trellis).astype(np.float64)
    k, n = inner.shape
    h = ref_hadamard()
    w = (h @ inner.reshape(k // X.HAD, X.HAD, n)).reshape(k, n)
    w *= suh.astype(np.float64)[:, None]
    w = (w.reshape(k, n // X.HAD, X.HAD) @ h).reshape(k, n)
    w *= svh.astype(np.float64)[None, :]
    return w


class Exl3Test(unittest.TestCase):
    def test_ring_bits_refuses_no_groups_before_dividing(self):
        for groups in (0, -1):
            with self.assertRaisesRegex(X.Exl3Error, f"not {groups} rings"):
                X.ring_bits(64, groups)
        self.assertEqual(X.ring_bits(2 * 17, 2), 1)

    def test_states_match_a_bitwise_read(self):
        rng = np.random.default_rng(0)
        for k2 in X.K2_VALID:
            tiles = rng.integers(0, 65536, size=(3, 8 * k2), dtype=np.uint16)
            got = X.tile_states(tiles)
            for i in range(3):
                self.assertEqual(got[i].tolist(), slow_states(tiles[i], k2), f"k2 {k2}")

    def test_unknown_bitrates_are_refused(self):
        for words in (0, 12, 20, 136, 72):
            with self.assertRaises(X.Exl3Error):
                X.k2_of_words(words)

    def test_mul1_is_the_rounded_affine_byte_sum(self):
        s = np.arange(65536, dtype=np.uint32)
        bs = X.mul1_bytesum(s)
        self.assertEqual(int(bs[1]), 0x83 + 0xDC + 0xD1 + 0x2D)
        v = X.mul1_table().astype(np.float64)
        affine = (bs - 510) * X.K_INV + (1534 * X.K_INV + X.K_BIAS)
        self.assertLessEqual(np.abs(v - affine).max(), 2.0 ** -10)
        self.assertEqual(X.K_INV, 0.00676727294921875)
        self.assertEqual(X.K_BIAS, -10.3828125)

    def test_perm_is_a_permutation_of_the_tile(self):
        self.assertEqual(sorted(X.PERM.tolist()), list(range(256)))
        # steps 0..7: inputs 0, 1, 8, 9 of outputs 0 and 8
        self.assertEqual(X.PERM[:8].tolist(), [0, 16, 128, 144, 8, 24, 136, 152])

    def test_reconstruct_places_tiles_k_major(self):
        rng = np.random.default_rng(1)
        tr = rng.integers(0, 65536, size=(8, 16, 32), dtype=np.uint16)
        inner = X.reconstruct(tr)
        self.assertEqual(inner.shape, (128, 256))
        one = X.reconstruct(tr[3:4, 5:6])
        self.assertTrue(np.array_equal(inner[48:64, 80:96], one))
        st = X.tile_states(tr[3, 5][None])[0]
        self.assertEqual(float(one[1, 8]), float(X.mul1_table()[st[5]]))   # step 5: input 1, output 8

    def test_weight_is_the_two_sided_transform(self):
        rng = np.random.default_rng(2)
        tr = rng.integers(0, 65536, size=(16, 8, 24), dtype=np.uint16)
        suh = (rng.standard_normal(256) * 0.01).astype(np.float16)
        svh = rng.standard_normal(128).astype(np.float16)
        w = X.weight(tr, suh, svh)
        x = rng.standard_normal(256)
        h = X.hadamard()
        xr = ((x * suh.astype(np.float64)).reshape(2, 128) @ h).reshape(256)
        y = (xr @ X.reconstruct(tr).astype(np.float64)) @ h * svh.astype(np.float64)
        self.assertLess(np.abs(x @ w - y).max(), 1e-9)
        self.assertLess(np.abs(h @ h - np.eye(128)).max(), 1e-12)

    def test_embedding_rows_are_rotated_rings(self):
        rng = np.random.default_rng(3)
        for k in (2, 4, 5):
            groups, n = 3, 4
            sym = rng.integers(0, 1 << k, size=(n * groups, X.RING))
            scale = (rng.random(n * groups) * 0.05 + 0.01).astype(np.float16)
            signs = np.where(rng.random((groups, X.RING)) < 0.5, -1, 1).astype(np.float16)
            rows = np.zeros((n * groups, 1 + 16 * k), np.uint16)
            rows[:, 0] = scale.view(np.uint16)
            for i in range(X.RING):          # step i's symbol at stream bits [i k, (i + 1) k), least significant first
                for b in range(k):
                    bit = i * k + b
                    rows[:, 1 + bit // 16] |= (((sym[:, i] >> b) & 1) << (bit % 16)).astype(np.uint16)
            got = X.embedding_rows(rows.reshape(n, -1), signs)
            self.assertEqual(got.shape, (n, groups * X.RING))
            # by hand: state i = symbols i, i - 1, ... from bit 0 up
            want = np.empty((n * groups, X.RING))
            for i in range(X.RING):
                st = np.zeros(n * groups, np.int64)
                for j in range((15 + k) // k):
                    st |= sym[:, (i - j) % X.RING] << (j * k)
                want[:, i] = X.mul1_table()[st & 0xFFFF].astype(np.float32) * scale.astype(np.float32)
            want = (want @ X.hadamard(X.RING)).reshape(n, groups, X.RING) * signs[None].astype(np.float64)
            self.assertLess(np.abs(got - want.reshape(n, -1)).max(), 1e-6, f"K {k}")
        with self.assertRaises(X.Exl3Error):
            X.ring_bits(650, 9)

    def test_ngram_rows_are_scaled_rings_plus_a_bias(self):
        rng = np.random.default_rng(4)
        for w in (160, 128):
            for k in range(1, 9):
                n = 5
                sym = rng.integers(0, 1 << k, size=(n, w))
                scale = (rng.random(n) * 0.05 + 0.01).astype(np.float16)
                bias = (rng.standard_normal((n, w)) * 0.01).astype(np.float16)
                rows = np.zeros((n, 1 + w * k // 16), np.uint16)
                rows[:, 0] = scale.view(np.uint16)
                for i in range(w):
                    for b in range(k):
                        bit = i * k + b
                        rows[:, 1 + bit // 16] |= (((sym[:, i] >> b) & 1) << (bit % 16)).astype(np.uint16)
                want = np.empty((n, w), np.float32)
                for i in range(w):
                    st = np.zeros(n, np.int64)
                    for j in range((15 + k) // k):
                        st |= sym[:, (i - j) % w] << (j * k)
                    want[:, i] = X.mul1_table()[st & 0xFFFF].astype(np.float32) * scale.astype(np.float32)
                self.assertTrue(np.array_equal(X.ngram_rows(rows, w), want), f"{w} K {k}")
                self.assertTrue(np.array_equal(X.ngram_rows(rows, w, bias), want + bias.astype(np.float32)), f"{w} K {k}")
        for words, w in ((92, 160), (41, 120), (0, 128)):   # no K of 1 .. 8; a width that is not whole 16-value groups
            with self.assertRaises(X.Exl3Error):
                X.ngram_rows(np.zeros((1, words), np.uint16), w)

    def test_ngram_row_checksums(self):
        # the values tests/kernels/exl3_ngram_parity.cpp expects of the engine's decoder
        for w, want in NGRAM_SUMS.items():
            for k in range(1, 9):
                i = np.arange(2 + w * k // 8)
                row = (((i * 37 + 11) & 0xFF) ^ (((i * i) >> 3) & 0xFF)).astype(np.uint8)
                v = X.ngram_rows(row.view("<u2")[None], w)[0]
                weights = np.arange(1, w + 1, dtype=np.uint64) * v.view(np.uint32).astype(np.uint64)
                s = int(weights.sum()) & 0xFFFFFFFF
                self.assertEqual(s, want[k - 1], f"{w} K {k}: {s:#010x}")

    def test_tile_states_bit_exact_all_k2_and_chunk_boundaries(self):
        rng = np.random.default_rng(10)
        chunk = X._TILE_CHUNK
        boundary_counts = sorted({0, 1, chunk - 1, chunk, chunk + 1, 2047, 2048, 2049})
        for k2 in X.K2_VALID:
            words = 8 * k2
            counts = boundary_counts if k2 in (2, 7, 8, 16) else (0, 1, chunk - 1, chunk, chunk + 1)
            for n in counts:
                tiles = rng.integers(0, 65536, size=(n, words), dtype=np.uint16)
                got = X.tile_states(tiles)
                want = ref_tile_states(tiles)
                self.assertEqual(got.dtype, np.uint16)
                self.assertEqual(got.shape, (n, 256))
                self.assertTrue(np.array_equal(got, want), f"k2={k2}, n={n}")
            # int16, 1D, 3D, and non-contiguous inputs
            tiles_i16 = rng.integers(-32768, 32768, size=(5, words), dtype=np.int16)
            self.assertTrue(np.array_equal(X.tile_states(tiles_i16), ref_tile_states(tiles_i16)), f"i16 k2={k2}")
            self.assertTrue(np.array_equal(X.tile_states(tiles_i16[0]), ref_tile_states(tiles_i16[0])), f"1d k2={k2}")
            self.assertTrue(
                np.array_equal(X.tile_states(tiles_i16[::2]), ref_tile_states(tiles_i16[::2])), f"strided k2={k2}"
            )
            tr3 = rng.integers(0, 65536, size=(2, 3, words), dtype=np.uint16)
            self.assertTrue(np.array_equal(X.tile_states(tr3), ref_tile_states(tr3)), f"3d k2={k2}")

    def test_reconstruct_bit_exact_all_k2_and_shapes(self):
        rng = np.random.default_rng(11)
        for k2 in X.K2_VALID:
            words = 8 * k2
            for kt, nt in ((0, 0), (0, 4), (4, 0), (1, 1), (3, 7), (7, 3)):
                tr = rng.integers(-32768, 32768, size=(kt, nt, words), dtype=np.int16)
                got = X.reconstruct(tr)
                want = ref_reconstruct(tr)
                self.assertEqual(got.dtype, np.float16)
                self.assertEqual(got.shape, (kt * 16, nt * 16))
                self.assertTrue(np.array_equal(got, want), f"k2={k2}, shape={(kt, nt)}")
            # non-contiguous slice
            tr_nc = rng.integers(0, 65536, size=(4, 6, words), dtype=np.uint16)[:, ::2, :]
            self.assertTrue(np.array_equal(X.reconstruct(tr_nc), ref_reconstruct(tr_nc)), f"strided k2={k2}")

        # chunk-boundary shapes covering both nt <= _TILE_CHUNK and nt > _TILE_CHUNK
        chunk = X._TILE_CHUNK
        boundary_shapes = (
            (1, chunk - 1),
            (1, chunk),
            (1, chunk + 1),
            (2, chunk + 1),
            (chunk + 1, 2),
            (1, 2047),
            (1, 2048),
            (1, 2049),
            (2047, 1),
            (2048, 1),
            (2049, 1),
            (17, 121),
        )
        for k2 in (4, 7, 8):
            words = 8 * k2
            for kt, nt in boundary_shapes:
                tr = rng.integers(0, 65536, size=(kt, nt, words), dtype=np.uint16)
                got = X.reconstruct(tr)
                want = ref_reconstruct(tr)
                self.assertEqual(got.dtype, np.float16)
                self.assertEqual(got.shape, (kt * 16, nt * 16))
                self.assertTrue(np.array_equal(got, want), f"k2={k2}, shape={(kt, nt)}")

        with self.assertRaises(X.Exl3Error):
            X.reconstruct(np.zeros((4, 32), np.uint16))
        with self.assertRaises(X.Exl3Error):
            X.reconstruct(np.zeros((0, 4, 12), np.uint16))

    def test_weight_bit_exact_all_k2(self):
        rng = np.random.default_rng(12)
        for k2 in X.K2_VALID:
            words = 8 * k2
            for kt, nt in ((8, 16), (16, 8)):
                tr = rng.integers(-32768, 32768, size=(kt, nt, words), dtype=np.int16)
                suh = (rng.standard_normal(kt * 16) * 0.05).astype(np.float16)
                svh = (rng.standard_normal(nt * 16) * 0.5).astype(np.float16)
                got = X.weight(tr, suh, svh)
                want = ref_weight(tr, suh, svh)
                self.assertEqual(got.dtype, np.float64)
                self.assertTrue(np.array_equal(got, want), f"k2={k2}, shape={(kt, nt)}")

    def test_hadamard_cached_and_read_only(self):
        for n in (1, 2, X.HAD, X.RING):
            h = X.hadamard(n)
            self.assertTrue(np.array_equal(h, ref_hadamard(n)), f"n={n}")
            self.assertFalse(h.flags.writeable, f"n={n}")
            with self.assertRaises(ValueError):
                h[0, 0] = 0.0
        self.assertIs(X.hadamard(), X.hadamard())
        self.assertIs(X.hadamard(X.RING), X.hadamard(X.RING))
        for bad in (0, -4, 3, 129):
            with self.assertRaises(X.Exl3Error):
                X.hadamard(bad)


if __name__ == "__main__":
    unittest.main()
