"""Unit tests for gguf_writer.py, model_file.py, and bit-exact parity of lossless converter optimizations."""
from __future__ import annotations

import hashlib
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
import checkpoint_experts as CE  # noqa: E402
import model_file  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import HEADER_BYTES, ModelFile, ModelWriter, append_section, undo_append  # noqa: E402


# ---- verbatim reference implementations prior to lossless perf optimizations
def _ref_q2_0(x: np.ndarray) -> np.ndarray:
    x = x.reshape(-1, 64).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    best_err = np.full((x.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, np.float32(1.0) / np.where(d > 0, d, np.float32(1.0)), np.float32(0.0))
        q = np.clip(np.rint(x * inv), np.float32(-1), np.float32(2))
        err = ((q * d - x) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)
    inv = np.where(d > 0, np.float32(1.0) / np.where(d > 0, d, np.float32(1.0)), np.float32(0.0))
    codes = (np.clip(np.rint(x * inv), np.float32(-1), np.float32(2)) + np.float32(1)).astype(np.uint8)
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(-1)


def _ref_q8_0(x: np.ndarray) -> bytes:
    b = x.reshape(-1, 32).astype(np.float32)
    d = np.abs(b).max(axis=1) / np.float32(127.0)
    inv = np.where(d > 0, np.float32(1.0) / np.where(d > 0, d, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def _ref_fp8_rows_to_q8_0(raw: np.ndarray, scale: float) -> bytes:
    x = S.fp8_e4m3_table()[raw.reshape(-1)] * np.float32(scale)
    if not np.isfinite(x).all():
        raise S.ConvertError("the FP8 table holds a non-finite value")
    return _ref_q8_0(x)


def _ref_iq4_nl(x: np.ndarray, chunk: int = 4096) -> bytes:
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    out = np.empty((b.shape[0], 18), np.uint8)
    rows = np.arange(min(chunk, b.shape[0]))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i in range(0, b.shape[0], chunk):
            blk = b[i:i + chunk]
            n = blk.shape[0]
            mx = blk[rows[:n], np.abs(blk).argmax(axis=1)]
            live = np.abs(mx) >= np.float32(1e-15)
            safe = np.where(live, mx, np.float32(1))
            idt = np.empty((n, 16), np.float32)
            idt[:, 0] = np.float32(1) / (-safe / S.IQ4_NL_TABLE[0])
            idt[:, 1:] = S._IQ4_NL_LANES[None, 1:] / safe[:, None]
            q = S.IQ4_NL_TABLE[np.searchsorted(S._IQ4_NL_MID, idt[:, :, None] * blk[:, None, :], side="right")]
            wq = (blk * blk)[:, None, :] * q
            sqx = np.cumsum(wq * blk[:, None, :], axis=2)[:, :, -1]
            sq2 = np.cumsum(wq * q, axis=2)[:, :, -1]
            d = np.where(sq2[:, 0] > 0, sqx[:, 0] / sq2[:, 0], np.float32(0)).astype(np.float32)
            best = d * sqx[:, 0]
            for t in range(1, 16):
                take = (sq2[:, t] > 0) & (sqx[:, t] * sqx[:, t] > best * sq2[:, t])
                dt = np.where(take, sqx[:, t] / sq2[:, t], d).astype(np.float32)
                best = np.where(take, dt * sqx[:, t], best).astype(np.float32)
                d = dt
            d = np.where(live, d, np.float32(0)).astype(np.float32)
            inv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
            codes = np.searchsorted(S._IQ4_NL_MID, inv[:, None] * blk, side="right").astype(np.uint8)
            out[i:i + n, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
            out[i:i + n, 2:] = codes[:, :16] | (codes[:, 16:] << 4)
    return out.tobytes()


def _ref_fp8_rows_to_iq4_nl(raw: np.ndarray, scale: float) -> bytes:
    x = S.fp8_e4m3_table()[raw.reshape(-1)] * np.float32(scale)
    if not np.isfinite(x).all():
        raise S.ConvertError("the FP8 table holds a non-finite value")
    return _ref_iq4_nl(x)


def _ref_q6_k(x: np.ndarray) -> bytes:
    nb = x.size // S.Q6K_BLOCK
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(nb, 16, 16)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mx = x[:, :, 0].copy()
        for k in range(1, 16):
            v = x[:, :, k]
            mx = np.where(np.abs(v) > np.abs(mx), v, mx)
        start = np.where(mx != 0, -32.0 / np.where(mx == 0, 1, mx), 0.0)
        l = np.clip(np.rint(x * start[..., None]), -32, 31)
        x64 = x.astype(np.float64)
        l64 = l.astype(np.float64)
        den = np.zeros((nb, 16))
        num = np.zeros((nb, 16))
        for k in range(16):
            c, v = l64[:, :, k], x64[:, :, k]
            den += c * c
            num += v * c
        scale = np.where(den > 0, num / np.where(den == 0, 1, den), 0.0)
        smax = scale[:, 0].copy()
        for g in range(1, 16):
            smax = np.where(np.abs(scale[:, g]) > np.abs(smax), scale[:, g], smax)
        d = smax / 127.0
        d16 = d.astype(np.float16)
        sc = np.clip(np.rint(scale / np.where(d == 0, 1, d)[..., None]), -128, 127)
        eff = d16.astype(np.float32)[..., None] * sc
        q = np.where(eff[..., None] != 0, np.rint(x / np.where(eff == 0, 1, eff)[..., None]), 0)
        q = np.clip(q, -32, 31).astype(np.int32) + 32
    q = q.reshape(nb, 2, 4, 32)
    ql = np.empty((nb, 2, 64), np.uint8)
    ql[..., :32] = (q[:, :, 0] & 15) | ((q[:, :, 2] & 15) << 4)
    ql[..., 32:] = (q[:, :, 1] & 15) | ((q[:, :, 3] & 15) << 4)
    qh = (q[:, :, 0] >> 4) | ((q[:, :, 1] >> 4) << 2) | ((q[:, :, 2] >> 4) << 4) | ((q[:, :, 3] >> 4) << 6)
    out = np.empty((nb, S.Q6K_BYTES), np.uint8)
    out[:, 0:128] = ql.reshape(nb, 128)
    out[:, 128:192] = qh.astype(np.uint8).reshape(nb, 64)
    out[:, 192:208] = sc.astype(np.int8).view(np.uint8).reshape(nb, 16)
    out[:, 208:210] = d16.view(np.uint8).reshape(nb, 2)
    return out.tobytes()


def _ref_q5_k(x: np.ndarray) -> bytes:
    """ggml's quantize_row_q5_K_ref, one value at a time in float32 (codes 0 where the stored scale is 0)."""
    f, out = np.float32, bytearray()

    def code(v):
        return min(31, max(0, int(np.rint(v))))

    def fit(g):
        """(scale, -min) of one 32-value group."""
        sq = f(0)
        for v in g:
            sq += v * v
        w = [np.sqrt(sq / f(32)) + abs(v) for v in g]
        low, high = min(f(0), g.min()), g.max()
        if high == low:
            return f(0), -low
        sum_w = sum_x = f(0)
        for wi, v in zip(w, g):
            sum_w += wi
            sum_x += wi * v

        def error(codes, scale, m):
            e = f(0)
            for c, wi, v in zip(codes, w, g):
                diff = scale * f(c) + m - v
                e += wi * (diff * diff)
            return e

        inv = f(31) / (high - low)
        scale = f(1) / inv
        best = error([code(inv * (v - low)) for v in g], scale, low)
        for step in range(16):
            inv = (f(-0.5) + f(0.1) * f(step) + f(31)) / (high - low)
            codes = [code(inv * (v - low)) for v in g]
            sl = sl2 = sxl = f(0)
            for c, wi, v in zip(codes, w, g):
                sl += wi * f(c)
                sl2 += wi * f(c) * f(c)
                sxl += wi * f(c) * v
            det = sum_w * sl2 - sl * sl
            if det > 0:
                s, m = (sum_w * sxl - sum_x * sl) / det, (sl2 * sum_x - sl * sxl) / det
                if m > 0:
                    s, m = sxl / sl2, f(0)
                e = error(codes, s, m)
                if e < best:
                    best, scale, low = e, s, m
        return scale, -low

    for b in np.asarray(x, np.float32).reshape(-1, 256):
        stored = []
        for vals in zip(*(fit(g) for g in b.reshape(8, 32))):
            top = max(f(0), *vals)
            inv = f(63) / top if top > 0 else f(0)
            stored.append((np.float16(top / f(63)), [min(63, int(np.rint(inv * v))) for v in vals]))
        (d, ls), (dm, lm) = stored
        scales, qh, ql = bytearray(12), bytearray(32), bytearray(128)
        for j in range(8):
            if j < 4:
                scales[j], scales[j + 4] = ls[j], lm[j]
            else:
                scales[j + 4] = (ls[j] & 15) | ((lm[j] & 15) << 4)
                scales[j - 4] |= (ls[j] >> 4) << 6
                scales[j] |= (lm[j] >> 4) << 6
            scale, m = f(d) * f(ls[j]), f(dm) * f(lm[j])
            for i, v in enumerate(b[32 * j:32 * j + 32]):
                q = code((v + m) / scale) if scale else 0
                ql[32 * (j // 2) + i] |= (q & 15) << (4 * (j % 2))
                qh[i] |= (q >> 4) << j
        out += d.tobytes() + dm.tobytes() + scales + qh + ql
    return bytes(out)


def _ref_nvfp4_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    rows, cols = codes.shape[0], codes.shape[1] * 2
    v = np.empty((rows, cols), np.uint8)
    v[:, 0::2] = codes & 15
    v[:, 1::2] = codes >> 4
    v = v.reshape(rows, cols // 64, 4, 16)
    out = np.empty((rows, cols // 64, 36), np.uint8)
    out[..., :4] = scales.reshape(rows, cols // 64, 4)
    out[..., 4:] = (v[..., :8] | (v[..., 8:] << 4)).reshape(rows, cols // 64, 32)
    return out.reshape(-1)


def _ref_mxfp4_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    rows = codes.shape[0]
    cols = 2 * codes.shape[1]
    v = np.empty((rows, cols), np.uint8)
    v[:, 0::2] = codes & 15
    v[:, 1::2] = codes >> 4
    v = v.reshape(rows, cols // 32, 2, 16)
    out = np.empty((rows, cols // 32, 17), np.uint8)
    out[..., 0] = scales
    out[..., 1:] = v[:, :, 0, :] | (v[:, :, 1, :] << 4)
    return out.reshape(-1)


def _ref_csf_decode(fixed: np.ndarray, exceptions: np.ndarray) -> np.ndarray:
    rows, cols = fixed.shape[0] * 16, (fixed.shape[1] // 16 - 1) * 2
    base = fixed[:, :16].reshape(rows, 1).astype(np.int16)
    packed = fixed[:, 16:].reshape(rows, cols // 2)
    out = (base + np.stack((packed & 15, packed >> 4), axis=-1).reshape(rows, cols)).reshape(-1)
    pos = exceptions & 0xFFFFFF
    out[pos] = exceptions >> 24
    return out.astype(np.uint8).reshape(rows, cols)


class GgufWriterUtf8Test(unittest.TestCase):
    def test_utf8_keys_and_tensor_names_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "utf8.gguf"
            w = GGUFWriter()
            w.add("general.architecture", "qwen4exp")
            w.add("custom.clé_日本語", "valeur_αβγ")
            arr = np.arange(8, dtype=np.float32)
            w.add_f32("blk.0.tenseur_λ.weight", arr)
            w.write(p)

            g = GGUFFile(p)
            self.assertEqual(g.metadata["custom.clé_日本語"], "valeur_αβγ")
            self.assertEqual([t.name for t in g.tensors], ["blk.0.tenseur_λ.weight"])
            with p.open("rb") as f:
                f.seek(g.data_start + g.tensors[0].offset)
                got = np.frombuffer(f.read(arr.nbytes), dtype="<f4")
            np.testing.assert_array_equal(got, arr)


class ModelFileAppendUndoTest(unittest.TestCase):
    def _make_pack(self, path: Path, payload: bytes, meta: bytes) -> None:
        w = ModelWriter(str(path))
        w.add_bytes("dense", payload)
        w.add_bytes("meta", meta)
        w.close()

    def test_overlapping_appends_leave_one_verified_pack(self):
        winner_data = b"A" * 512
        for contender_data in (winner_data, b"B" * 512):
            with self.subTest(identical=contender_data == winner_data), tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                pack = t / "model.basalt"
                base_meta = b'{"v":1}'
                self._make_pack(pack, b"base weights", base_meta)
                before = pack.read_bytes()
                winner_src, contender_src = t / "winner.bin", t / "contender.bin"
                winner_src.write_bytes(winner_data)
                contender_src.write_bytes(contender_data)
                winner_undo, contender_undo = t / "undo-winner", t / "undo-contender"
                expected_meta = hashlib.sha256(base_meta).digest()
                write_zeros = model_file._write_zeros
                overlapped = False

                def overlap(f, size):
                    nonlocal overlapped
                    if not overlapped:
                        overlapped = True
                        self.assertTrue((winner_undo / "meta.bin").exists())
                        with self.assertRaisesRegex(BlockingIOError, "another writer"):
                            append_section(str(pack), "extra", str(contender_src), b'{"v":2}', str(contender_undo),
                                           expected_meta=expected_meta,
                                           expected_source=(len(contender_data), hashlib.sha256(contender_data).digest()))
                        with self.assertRaisesRegex(BlockingIOError, "another writer"):
                            undo_append(str(pack), str(winner_undo))
                        self.assertFalse(contender_undo.exists())
                        self.assertEqual(pack.read_bytes(), before)
                    write_zeros(f, size)

                winner_meta = b'{"v":2}'
                with mock.patch.object(model_file, "_write_zeros", side_effect=overlap):
                    append_section(str(pack), "extra", str(winner_src), winner_meta, str(winner_undo),
                                   expected_meta=expected_meta,
                                   expected_source=(len(winner_data), hashlib.sha256(winner_data).digest()))

                self.assertTrue(overlapped)
                m = ModelFile(str(pack))
                self.assertCountEqual(m.names(), ("dense", "extra", "meta"))
                self.assertTrue(all(m.verify(name) for name in m.names()))
                self.assertEqual(m.read("dense"), b"base weights")
                self.assertEqual(m.read("extra"), winner_data)
                self.assertEqual(m.read("meta"), winner_meta)
                undo_append(str(pack), str(winner_undo))
                self.assertEqual(pack.read_bytes(), before)

    def test_undo_excludes_other_writers_until_its_final_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pack, src = t / "model.basalt", t / "extra.bin"
            undo, contender_undo = t / "undo", t / "undo-contender"
            self._make_pack(pack, b"base weights", b'{"v":1}')
            before = pack.read_bytes()
            src.write_bytes(b"new weights")
            append_section(str(pack), "extra", str(src), b'{"v":2}', str(undo))
            sync = model_file._sync
            overlapped = False

            def overlap(f):
                nonlocal overlapped
                if not overlapped and pack.stat().st_size == len(before):
                    overlapped = True
                    with self.assertRaisesRegex(BlockingIOError, "another writer"):
                        append_section(str(pack), "other", str(src), b'{"v":3}', str(contender_undo))
                    with self.assertRaisesRegex(BlockingIOError, "another writer"):
                        undo_append(str(pack), str(undo))
                sync(f)

            with mock.patch.object(model_file, "_sync", side_effect=overlap):
                undo_append(str(pack), str(undo))

            self.assertTrue(overlapped)
            self.assertFalse(contender_undo.exists())
            self.assertEqual(pack.read_bytes(), before)

    def test_append_mid_copy_failure_truncates_and_stays_appendable(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pack = t / "model.basalt"
            self._make_pack(pack, b"A" * 1024, b'{"v":1}')
            before = pack.read_bytes()
            src = t / "extra.bin"
            src.write_bytes(b"X" * 4096)

            real_open = open

            class FailingReader:
                def __init__(self, f):
                    self._f = f
                    self._calls = 0

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    self._f.close()

                def read(self, n=-1):
                    self._calls += 1
                    if self._calls == 1:
                        return self._f.read(512)
                    raise OSError("simulated disk read error")

            def patched_open(p, mode="r", *a, **kw):
                f = real_open(p, mode, *a, **kw)
                if str(p) == str(src) and "rb" in mode:
                    return FailingReader(f)
                return f

            with mock.patch("builtins.open", side_effect=patched_open):
                with self.assertRaises(OSError):
                    append_section(str(pack), "extra", str(src), b'{"v":2}', str(t / "undo1"))

            # File must be truncated back to its original size and remain valid and appendable.
            self.assertEqual(pack.read_bytes(), before)
            append_section(str(pack), "extra", str(src), b'{"v":2}', str(t / "undo2"))
            m = ModelFile(str(pack))
            self.assertTrue(m.verify("extra"))
            self.assertEqual(m.read("extra"), src.read_bytes())
            after = pack.read_bytes()
            with self.assertRaisesRegex(ValueError, "no committed append header"):
                undo_append(str(pack), str(t / "undo1"))
            self.assertEqual(pack.read_bytes(), after)

    def test_consumed_undo_cannot_remove_a_byte_identical_later_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pack, src = t / "model.basalt", t / "extra.bin"
            self._make_pack(pack, b"base weights", b'{"v":1}')
            before = pack.read_bytes()
            src.write_bytes(b"new weights")
            undo = t / "undo"
            append_section(str(pack), "extra", str(src), b'{"v":2}', str(undo))
            after = pack.read_bytes()
            undo_append(str(pack), str(undo))
            undo_append(str(pack), str(undo))
            self.assertEqual(pack.read_bytes(), before)

            append_section(str(pack), "extra", str(src), b'{"v":2}', str(t / "undo2"))
            self.assertEqual(pack.read_bytes(), after)
            with self.assertRaisesRegex(ValueError, "does not match"):
                undo_append(str(pack), str(undo))
            self.assertEqual(pack.read_bytes(), after)

    def test_legacy_undo_recovers_an_original_header_with_an_interrupted_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pack, undo = t / "model.basalt", t / "undo"
            base_meta = b'{"v":1}'
            self._make_pack(pack, b"base weights", base_meta)
            before = pack.read_bytes()
            undo.mkdir()
            (undo / "header.bin").write_bytes(before[:HEADER_BYTES])
            (undo / "meta.bin").write_bytes(base_meta)
            with pack.open("ab") as f:
                f.write(b"interrupted payload")
            self.assertEqual(undo_append(str(pack), str(undo)), len(before))
            self.assertEqual(pack.read_bytes(), before)

    def test_undo_rejects_mixed_original_and_committed_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pack, src, undo = t / "model.basalt", t / "extra.bin", t / "undo"
            self._make_pack(pack, b"base weights", b'{"v":1}')
            src.write_bytes(b"new weights")
            append_section(str(pack), "extra", str(src), b'{"v":3}', str(undo))
            after = pack.read_bytes()

            other, other_meta = t / "other.basalt", b'{"v":2}'
            self._make_pack(other, b"base weights", other_meta)
            with other.open("rb") as f:
                (undo / "header.bin").write_bytes(f.read(HEADER_BYTES))
            (undo / "meta.bin").write_bytes(other_meta)
            with self.assertRaisesRegex(ValueError, "does not match"):
                undo_append(str(pack), str(undo))
            self.assertEqual(pack.read_bytes(), after)

    def test_readback_excludes_undo_and_restores_original_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pack, src = t / "model.basalt", t / "extra.bin"
            undo = t / "undo"
            self._make_pack(pack, b"base weights", b'{"v":1}')
            before = pack.read_bytes()
            old_meta_off, old_meta_size = ModelFile(str(pack)).section("meta")
            src.write_bytes(b"new weights")
            verify_range = model_file._verify_range
            checked = []

            def fail_meta(f, off, size, digest):
                with self.assertRaisesRegex(BlockingIOError, "another writer"):
                    undo_append(str(pack), str(undo))
                f.seek(old_meta_off)
                self.assertEqual(f.read(old_meta_size), b"\0" * old_meta_size)
                checked.append(digest)
                return verify_range(f, off, size, digest) and len(checked) == 1

            new_meta = b'{"v":2}'
            with mock.patch.object(model_file, "_verify_range", side_effect=fail_meta):
                with self.assertRaisesRegex(ValueError, "new sections do not read back"):
                    append_section(str(pack), "extra", str(src), new_meta, str(undo))
            self.assertEqual(checked, [hashlib.sha256(src.read_bytes()).digest(), hashlib.sha256(new_meta).digest()])
            self.assertEqual(pack.read_bytes(), before)

            committed = append_section(str(pack), "extra", str(src), new_meta, str(t / "undo2"))
            self.assertEqual(committed.names(), ["dense", "extra", "meta"])
            self.assertEqual(committed.total_bytes, pack.stat().st_size)
            after = pack.read_bytes()
            with self.assertRaisesRegex(ValueError, "no committed append header"):
                undo_append(str(pack), str(undo))
            self.assertEqual(pack.read_bytes(), after)

    def test_different_attachments_refuse_stale_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pack, src = t / "model.basalt", t / "extra.bin"
            base_meta, first_meta = b'{"v":1}', b'{"v":1,"first":true}'
            self._make_pack(pack, b"base weights", base_meta)
            src.write_bytes(b"new weights")
            first = append_section(str(pack), "first", str(src), first_meta, str(t / "undo1"))
            after = pack.read_bytes()
            with self.assertRaisesRegex(ValueError, "metadata changed"):
                append_section(str(pack), "second", str(src), b'{"v":1,"second":true}', str(t / "undo2"),
                               expected_meta=hashlib.sha256(base_meta).digest())
            self.assertFalse((t / "undo2").exists())
            self.assertEqual(pack.read_bytes(), after)

            combined_meta = b'{"v":1,"first":true,"second":true}'
            combined = append_section(str(pack), "second", str(src), combined_meta, str(t / "undo2"),
                                      expected_meta=hashlib.sha256(first_meta).digest())
            self.assertEqual(first.names(), ["dense", "first", "meta"])
            self.assertEqual(first.total_bytes, len(after))
            self.assertEqual(combined.names(), ["dense", "first", "second", "meta"])
            self.assertEqual(ModelFile(str(pack)).read("meta"), combined_meta)

            committed = pack.read_bytes()
            with self.assertRaisesRegex(ValueError, "does not match"):
                undo_append(str(pack), str(t / "undo1"))
            self.assertEqual(pack.read_bytes(), committed)
            undo_append(str(pack), str(t / "undo2"))
            self.assertEqual(pack.read_bytes(), after)
            undo_append(str(pack), str(t / "undo1"))

    def test_undo_append_refuses_wrong_pack_and_corrupt_undo_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pack_a = t / "a.basalt"
            pack_b = t / "b.basalt"
            self._make_pack(pack_a, b"A" * 1024, b'{"id":"a"}')
            self._make_pack(pack_b, b"B" * 1024, b'{"id":"b"}')
            before_a = pack_a.read_bytes()
            before_b = pack_b.read_bytes()
            src = t / "extra.bin"
            src.write_bytes(b"E" * 512)

            undo = t / "undo"
            append_section(str(pack_a), "extra", str(src), b'{"id":"a2"}', str(undo))

            # Wrong target file must be rejected without modifying pack_b.
            with self.assertRaisesRegex(ValueError, "does not match"):
                undo_append(str(pack_b), str(undo))
            self.assertEqual(pack_b.read_bytes(), before_b)

            # Corrupt meta.bin must be rejected without modifying pack_a.
            after_a = pack_a.read_bytes()
            saved_meta = (undo / "meta.bin").read_bytes()
            (undo / "meta.bin").write_bytes(b"X" * len(saved_meta))
            with self.assertRaisesRegex(ValueError, "meta.bin"):
                undo_append(str(pack_a), str(undo))
            self.assertEqual(pack_a.read_bytes(), after_a)
            (undo / "meta.bin").write_bytes(saved_meta)

            # Truncated header.bin must be rejected without modifying pack_a.
            saved_head = (undo / "header.bin").read_bytes()
            (undo / "header.bin").write_bytes(saved_head[:100])
            with self.assertRaises(ValueError):
                undo_append(str(pack_a), str(undo))
            self.assertEqual(pack_a.read_bytes(), after_a)
            (undo / "header.bin").write_bytes(saved_head)

            # Valid rollback restores pack_a bit for bit.
            self.assertEqual(len(saved_head), HEADER_BYTES)
            undo_append(str(pack_a), str(undo))
            self.assertEqual(pack_a.read_bytes(), before_a)


class BitExactPerfParityTest(unittest.TestCase):
    def test_q2_0_bit_exact_across_chunks_and_edges(self):
        rng = np.random.default_rng(42)
        # > 2048 blocks so multi-chunk path runs, plus zeros, negatives, ties, subnormals
        x = rng.standard_normal((2300, 64)).astype(np.float32)
        x[0] = 0.0
        x[1] = -0.0
        x[2] = np.float32(1e-7)
        x[3] = np.linspace(-3.0, 3.0, 64, dtype=np.float32)
        x[2047] = np.array(([0.5, -0.5, 1.5, -1.5] * 16), dtype=np.float32)
        x[2048] = x[2047] * np.float32(-1.0)
        np.testing.assert_array_equal(S.q2_0(x), _ref_q2_0(x))
        np.testing.assert_array_equal(S.q2_0(np.empty(0, dtype=np.float32)), np.empty(0, dtype=np.uint8))

    def test_q8_0_bit_exact_across_chunks_and_edges(self):
        rng = np.random.default_rng(43)
        # > 4096 blocks so multi-chunk path runs
        x = rng.standard_normal((4300, 32)).astype(np.float32)
        x[0] = 0.0
        x[1] = -0.0
        x[2] = np.array(([0.5, -0.5, 1.5, -1.5, 126.5, -126.5, 127.0, -127.0] * 4), dtype=np.float32)
        x[4095] = np.float32(1e-8)
        x[4096] = rng.uniform(-100.0, 100.0, 32).astype(np.float32)
        self.assertEqual(S.q8_0(x), _ref_q8_0(x))
        self.assertEqual(S.q8_0(np.empty(0, dtype=np.float32)), b"")

        # Chunk boundaries, tails, all-zero, mixed-zero, non-contiguous, read-only, and non-f32 inputs
        for nb in (0, 1, 17, 1023, 1024, 1025, 2049):
            sub = x[:nb]
            self.assertEqual(S.q8_0(sub), _ref_q8_0(sub))
        self.assertEqual(S.q8_0(np.zeros((1025, 32), dtype=np.float32)),
                         _ref_q8_0(np.zeros((1025, 32), dtype=np.float32)))
        self.assertEqual(S.q8_0(np.full((1025, 32), np.float32(-0.0), dtype=np.float32)),
                         _ref_q8_0(np.full((1025, 32), np.float32(-0.0), dtype=np.float32)))
        self.assertEqual(S.q8_0(x[::3]), _ref_q8_0(x[::3]))
        self.assertEqual(S.q8_0(x[::-1, ::-1]), _ref_q8_0(x[::-1, ::-1]))
        strided_cols = rng.standard_normal((120, 64)).astype(np.float32)[:, ::2]
        self.assertEqual(S.q8_0(strided_cols), _ref_q8_0(strided_cols))
        self.assertEqual(S.q8_0(np.asfortranarray(x[:1025])), _ref_q8_0(np.asfortranarray(x[:1025])))
        ro = x[:1025].copy()
        ro.flags.writeable = False
        self.assertEqual(S.q8_0(ro), _ref_q8_0(ro))
        self.assertEqual(S.q8_0(x[:64].astype(np.float64)), _ref_q8_0(x[:64].astype(np.float64)))
        self.assertEqual(S.q8_0(x[:64].astype(">f4")), _ref_q8_0(x[:64].astype(">f4")))

        # Every half-integer +/-0.5..+/-126.5 and +/-1 ULP neighbors (with unit scale d = 127 / 127 = 1.0)
        half_blocks = []
        for k in range(127):
            h = np.float32(k + 0.5)
            for sgn in (np.float32(1.0), np.float32(-1.0)):
                v = sgn * h
                blk = np.zeros(32, dtype=np.float32)
                blk[0] = np.float32(127.0)
                blk[1] = np.nextafter(v, np.float32(0.0))
                blk[2] = v
                blk[3] = np.nextafter(v, sgn * np.float32(128.0))
                blk[4] = np.float32(-127.0)
                blk[5] = np.float32(-0.0)
                half_blocks.append(blk)
        halves = np.stack(half_blocks)
        self.assertEqual(S.q8_0(halves), _ref_q8_0(halves))

        # Subnormals, near-max magnitudes, infinities, and NaN bit patterns
        extremes = np.stack([
            np.array([np.uint32(1).view(np.float32)] + [0.0] * 31, dtype=np.float32),
            np.array([1e-40, -1e-40, 0.0, -0.0] * 8, dtype=np.float32),
            np.array([np.finfo(np.float32).tiny, -np.finfo(np.float32).tiny, 0.0, -0.0] * 8, dtype=np.float32),
            np.array([3.4e38, -3.4e38, 1e38, 0.0] * 8, dtype=np.float32),
            np.array([np.finfo(np.float32).max, -np.finfo(np.float32).max, 0.0, 1e38] * 8, dtype=np.float32),
            np.array([np.inf, 1.0, -1.0, 0.0] * 8, dtype=np.float32),
            np.array([-np.inf, 1.0, -1.0, 0.0] * 8, dtype=np.float32),
            np.array([np.nan, 1.0, -1.0, 0.0] * 8, dtype=np.float32),
            np.array([np.uint32(0xFFC00000).view(np.float32), 1.0, -1.0, 0.0] * 8, dtype=np.float32),
        ])
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            self.assertEqual(S.q8_0(extremes), _ref_q8_0(extremes))

    def test_bf16_to_f32_bit_exact_all_patterns(self):
        all16 = np.arange(65536, dtype=np.uint16)
        tiled = np.tile(all16, 4)
        cases = [
            all16,
            tiled,
            tiled.reshape(256, 1024),
            tiled.reshape(262144, 1),
            tiled.reshape(8, 64, 512),
            tiled.reshape(256, 1024).T,
            np.tile(all16, 8).reshape(512, 1024)[::2, ::2],
            tiled.astype(">u2"),
            np.empty(0, dtype=np.uint16),
            np.empty((4, 0), dtype=np.uint16),
            np.array(0x3F80, dtype=np.uint16),
            np.uint16(0xBF80),
        ]
        for arr in cases:
            want = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
            got = S._bf16_to_f32(arr)
            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, np.float32)
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))

    def test_fp8_rows_to_q8_0_bit_exact_and_refuses_non_finite(self):
        finite = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
        # Repeat to multiple of 32 and PLE_DIM
        codes = np.resize(finite, (64, S.PLE_DIM))
        for scale in (0.0, 1e-4, 0.0125, 1.0, 17.5):
            with self.subTest(scale=scale):
                self.assertEqual(S.fp8_rows_to_q8_0(codes, scale), _ref_fp8_rows_to_q8_0(codes, scale))
        bad = codes.copy()
        bad[3, 5] = 0x7F
        with self.assertRaises(S.ConvertError):
            S.fp8_rows_to_q8_0(bad, 1.0)
        bad[3, 5] = 0xFF
        with self.assertRaises(S.ConvertError):
            S.fp8_rows_to_q8_0(bad, 1.0)
        with self.assertRaises(S.ConvertError):
            S.fp8_rows_to_q8_0(codes, float("inf"))

    def test_sha256_array_matches_tobytes(self):
        arr = np.random.default_rng(44).integers(0, 256, size=100_000, dtype=np.uint8)
        self.assertEqual(S._sha256_array(arr), hashlib.sha256(arr.tobytes()).hexdigest())

    def test_nvfp4_rows_bit_exact(self):
        rng = np.random.default_rng(45)
        codes = rng.integers(0, 256, size=(17, 128), dtype=np.uint8)
        # Cover every single byte value 0..255 deterministically
        codes[0, :] = np.arange(0, 128, dtype=np.uint8)
        codes[1, :] = np.arange(128, 256, dtype=np.uint8)
        scales = rng.integers(0, 0x7F, size=(17, 16), dtype=np.uint8)
        np.testing.assert_array_equal(C.nvfp4_rows(codes, scales), _ref_nvfp4_rows(codes, scales))
        # Also verify non-contiguous strided views (as checkpoint_inkling2 passes c13[e, 0::2]).
        np.testing.assert_array_equal(C.nvfp4_rows(codes[0::2], scales[0::2]), _ref_nvfp4_rows(codes[0::2], scales[0::2]))

    def test_mxfp4_rows_bit_exact(self):
        rng = np.random.default_rng(46)
        codes = rng.integers(0, 256, size=(17, 128), dtype=np.uint8)
        codes[0, :] = np.arange(0, 128, dtype=np.uint8)
        codes[1, :] = np.arange(128, 256, dtype=np.uint8)
        scales = rng.integers(0, 255, size=(17, 8), dtype=np.uint8)
        np.testing.assert_array_equal(CE.mxfp4_rows(codes, scales), _ref_mxfp4_rows(codes, scales))
        np.testing.assert_array_equal(CE.mxfp4_rows(codes[1::2], scales[1::2]), _ref_mxfp4_rows(codes[1::2], scales[1::2]))

    def test_csf_decode_bit_exact(self):
        rng = np.random.default_rng(47)
        fixed = rng.integers(0, 256, size=(4, 16 + 8 * 32), dtype=np.uint8)
        fixed[:, :16] = rng.integers(0, 241, size=(4, 16), dtype=np.uint8)
        fixed[0, 0] = 240  # max base + max nibble 15 == 255, must not wrap
        fixed[0, 16] = 0xFF
        exc = np.array([0 | (12 << 24), 63 | (255 << 24), (64 * 32 - 1) | (0 << 24)], dtype=np.uint32)
        np.testing.assert_array_equal(C.csf_decode(fixed, exc), _ref_csf_decode(fixed, exc))
        empty_exc = np.empty(0, dtype=np.uint32)
        np.testing.assert_array_equal(C.csf_decode(fixed, empty_exc), _ref_csf_decode(fixed, empty_exc))

    def test_iq4_nl_bit_exact_thresholds_and_edges(self):
        rng = np.random.default_rng(48)
        blocks = []
        # All 15 codebook midpoints at -1 ULP, exact, and +1 ULP (with -127 peak so lane 0 has unit scale)
        for m in S._IQ4_NL_MID:
            m32 = np.float32(m)
            blk = np.zeros(32, dtype=np.float32)
            blk[0] = np.float32(-127.0)
            blk[1] = np.nextafter(m32, np.float32(-np.inf))
            blk[2] = m32
            blk[3] = np.nextafter(m32, np.float32(np.inf))
            blk[4] = np.float32(127.0)
            blocks.append(blk)
        # Signed zeros, near-zero threshold around 1e-15, and subnormals
        blocks.append(np.zeros(32, dtype=np.float32))
        blocks.append(np.full(32, np.float32(-0.0), dtype=np.float32))
        mix0 = np.zeros(32, dtype=np.float32)
        mix0[::2] = np.float32(-0.0)
        blocks.append(mix0)
        blocks.append(np.full(32, np.float32(1e-16), dtype=np.float32))
        blocks.append(np.full(32, np.nextafter(np.float32(1e-15), np.float32(0.0)), dtype=np.float32))
        blocks.append(np.full(32, np.float32(1e-15), dtype=np.float32))
        blocks.append(np.full(32, np.float32(-1e-15), dtype=np.float32))
        blocks.append(np.full(32, np.float32(1e-40), dtype=np.float32))
        # Blocks whose squares overflow float32 (> 1.84e19), forcing NaN scales and code-15 searchsorted fallback
        for scale in (1.9e19, 1e20, 1e30, float(np.finfo(np.float32).max)):
            ov = rng.uniform(-0.9, 0.9, 32).astype(np.float32) * np.float32(scale)
            ov[0] = np.float32(scale)
            ov[1] = np.float32(0.0)
            blocks.append(ov)
            ov_neg = ov.copy()
            ov_neg[0] = np.float32(-scale)
            blocks.append(ov_neg)
        # Opposite-sign peak ties and subnormals mixed with large peaks
        for s0, s1 in ((2.0, -2.0), (-2.0, 2.0)):
            tie = np.zeros(32, dtype=np.float32)
            tie[3], tie[7] = np.float32(s0), np.float32(s1)
            blocks.append(tie)
        sub_huge = np.zeros(32, dtype=np.float32)
        sub_huge[0], sub_huge[1], sub_huge[2] = np.float32(1e38), np.float32(1e-5), np.float32(-1e-5)
        blocks.append(sub_huge)
        # Random blocks spanning multiple chunks plus an odd tail
        rand = rng.standard_normal((1100, 32)).astype(np.float32)
        x = np.concatenate([np.stack(blocks), rand], axis=0)
        self.assertEqual(S.iq4_nl(x), _ref_iq4_nl(x))
        # Explicit non-default chunk sizes and non-chunk-multiple counts
        for nb in (0, 1, 17, 255, 256, 257):
            sub = x[:nb]
            self.assertEqual(S.iq4_nl(sub, chunk=64), _ref_iq4_nl(sub))
        self.assertEqual(S.iq4_nl(np.empty(0, dtype=np.float32)), b"")

    def test_fp8_rows_to_iq4_nl_bit_exact_and_refuses_non_finite(self):
        finite = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
        codes = np.resize(finite, (67, S.PLE_DIM))
        for scale in (0.0, -0.0, 1e-4, 0.0125, 1.0, 17.5, -2.5):
            with self.subTest(scale=scale):
                self.assertEqual(S.fp8_rows_to_iq4_nl(codes, scale), _ref_fp8_rows_to_iq4_nl(codes, scale))
        # Small codes remain finite under a large scale that overflows higher FP8 codes
        small_codes = np.full((3, S.PLE_DIM), 0x38, dtype=np.uint8)
        self.assertEqual(S.fp8_rows_to_iq4_nl(small_codes, 1e37), _ref_fp8_rows_to_iq4_nl(small_codes, 1e37))
        bad = codes.copy()
        bad[3, 5] = 0x7F
        with self.assertRaises(S.ConvertError):
            S.fp8_rows_to_iq4_nl(bad, 1.0)
        bad[3, 5] = 0xFF
        with self.assertRaises(S.ConvertError):
            S.fp8_rows_to_iq4_nl(bad, 1.0)
        with self.assertRaises(S.ConvertError):
            S.fp8_rows_to_iq4_nl(codes, float("inf"))
        with self.assertRaises(S.ConvertError):
            S.fp8_rows_to_iq4_nl(codes, float("nan"))
        with self.assertRaises(S.ConvertError):
            S.fp8_rows_to_iq4_nl(codes, 1e37)

    def test_q6_k_bit_exact_across_chunks_and_edges(self):
        rng = np.random.default_rng(49)
        blocks = []
        blocks.append(np.zeros((16, 16), dtype=np.float32))
        blocks.append(np.full((16, 16), np.float32(-0.0), dtype=np.float32))
        # Per-group peak ties (+v/-v, -v/+v, +/-0.0), subnormals, and symmetric ramps
        ties = np.zeros((16, 16), dtype=np.float32)
        ties[0, 2], ties[0, 5] = np.float32(1.5), np.float32(-1.5)
        ties[1, 2], ties[1, 5] = np.float32(-1.5), np.float32(1.5)
        ties[2, 0], ties[2, 1] = np.float32(-0.0), np.float32(0.0)
        ties[3, :] = np.float32(1e-40)
        ties[4, 0], ties[4, 1] = np.float32(1e-40), np.float32(0.0)
        ties[5, :] = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
        ties[6, :] = np.linspace(1.0, -1.0, 16, dtype=np.float32)
        blocks.append(ties)
        # Super-scale (smax) opposite-sign ties across groups
        for s0, s1 in ((2.0, -2.0), (-2.0, 2.0)):
            st = np.zeros((16, 16), dtype=np.float32)
            st[0, 0], st[1, 0] = np.float32(s0), np.float32(s1)
            blocks.append(st)
        # Super-scale overflow to fp16 inf
        huge = np.zeros((16, 16), dtype=np.float32)
        huge[0, 0] = np.float32(1e10)
        blocks.append(huge)
        # Random blocks spanning multiple chunks plus an odd tail
        rand = (rng.standard_normal((1100, 16, 16)) * 0.03).astype(np.float32)
        x = np.concatenate([np.stack(blocks), rand], axis=0)
        self.assertEqual(S.q6_k(x), _ref_q6_k(x))
        for nb in (0, 1, 17, 511, 512, 513):
            sub = x[:nb]
            self.assertEqual(S.q6_k(sub), _ref_q6_k(sub))
        # Non-contiguous view
        self.assertEqual(S.q6_k(x[::3]), _ref_q6_k(x[::3]))
        self.assertEqual(S.q6_k(np.empty(0, dtype=np.float32)), b"")

    def test_q5_k_matches_ggml_reference(self):
        rng = np.random.default_rng(13)
        x = (rng.standard_normal((9, 256)) * 0.02).astype(np.float32)
        x[1], x[2], x[3] = 0, 1, -1
        x[4], x[5] = np.abs(x[4]), -np.abs(x[5])
        x[6, 32:64] *= np.float32(1e-4)        # a group whose stored scale is 0
        x[7] = 0
        x[7, 100] = -3
        got = S.q5_k(x)
        self.assertEqual(len(got), 9 * S.Q5K_BYTES)
        self.assertEqual(got, _ref_q5_k(x))
        self.assertEqual(S.q5_k(x, chunk=2), got)
        self.assertEqual(S.q5_k(x[::2]), _ref_q5_k(x[::2]))
        self.assertEqual(S.q5_k(np.empty(0, dtype=np.float32)), b"")


if __name__ == "__main__":
    unittest.main()
