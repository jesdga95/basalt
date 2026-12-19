"""Tests for the Q6_K requantizer, the per-tensor FP8 n-gram table and bounded_imap (split from test_convert.py)."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert  # noqa: E402
import ggufq  # noqa: E402
import hc8 as H  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile, ModelWriter, append_section  # noqa: E402
from test_convert import TOKENS, small_ints  # noqa: E402


class PleFp8Test(unittest.TestCase):
    """The FP8 n-gram table as Q8_0 rows: every code decodes as the plain formula says, and the Q8_0 values stay
    within about half a step (plus the fp16 scale rounding) of the exact products."""

    @staticmethod
    def decode(code: int) -> float:
        sign, e, m = -1.0 if code >> 7 else 1.0, (code >> 3) & 15, code & 7
        if e == 15 and m == 7:
            return float("nan")
        return sign * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))

    def test_table_matches_formula(self):
        want = np.array([self.decode(c) for c in range(256)], dtype=np.float32)
        np.testing.assert_array_equal(S.fp8_e4m3_table(), want)

    def test_q8_0_rows(self):
        rng = np.random.default_rng(1)
        codes = rng.integers(0, 256, size=(7, S.PLE_DIM), dtype=np.uint8)
        codes[(codes & 0x7F) == 0x7F] = 0x38
        scale = 0.0125
        # IQ4_NL: the products rounded once by the converter's IQ4_NL rule, 18 bytes a block
        iq = S.fp8_rows_to_iq4_nl(codes, scale)
        x = S.fp8_e4m3_table()[np.frombuffer(codes, np.uint8)] * np.float32(scale)
        self.assertEqual(iq, S.iq4_nl(x))
        self.assertEqual(len(iq), (codes.size // 32) * 18)
        got = S.fp8_rows_to_q8_0(codes, scale)
        self.assertEqual(len(got), 7 * S.PLE_DIM // 32 * 34)
        deq = ggufq.dequantize(np.frombuffer(got, dtype=np.uint8), ggufq.GGMLQuantizationType.Q8_0).reshape(-1, 32)
        ref = (S.fp8_e4m3_table()[codes] * np.float32(scale)).reshape(-1, 32)
        step = np.abs(ref).max(axis=1, keepdims=True) / 127.0
        self.assertTrue((np.abs(deq - ref) <= step * 0.6 + 1e-9).all())

    def test_iq4_nl_positive_peak_is_not_clipped(self):
        # the codebook ends at +113 but -127: a block whose largest value is positive takes a negative scale, so the
        # peak lands on -127 instead of being clipped to 113/127 of itself
        x = np.linspace(-0.1, 0.1, 32, dtype=np.float32)
        x[5] = 1.0
        blk = np.frombuffer(S.iq4_nl(x), np.uint8)
        d = float(blk[:2].copy().view(np.float16)[0])
        q = np.concatenate([blk[2:] & 15, blk[2:] >> 4])
        self.assertLess(d, 0)
        self.assertEqual(q[5], 0)
        self.assertAlmostEqual(S.IQ4_NL_TABLE[q[5]] * d, 1.0, delta=0.01)    # an unsigned amax / 127 scale gives 0.89

    def test_reads_safetensors_shards(self):
        rng = np.random.default_rng(2)
        shards = [rng.integers(0, 0x70, size=(r, S.PLE_DIM), dtype=np.uint8) for r in (3, 5)]
        stem = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
        scale_bf16 = np.array([0x3C23], dtype="<u2")            # 0.0098...
        head, data, at = {}, b"", 0
        for k, arr, dt in [(stem + "weight_scale", scale_bf16, "BF16"), (stem + "shard_0.weight", shards[0], "F8_E4M3"),
                           (stem + "shard_1.weight", shards[1], "F8_E4M3")]:
            raw = arr.tobytes()
            head[k] = {"dtype": dt, "shape": list(arr.shape) if arr.ndim > 1 else [1], "data_offsets": [at, at + len(raw)]}
            data += raw
            at += len(raw)
        hb = json.dumps(head).encode()
        want = b"".join(S.fp8_rows_to_q8_0(a, float(np.array([0x3C23 << 16], np.uint32).view(np.float32)[0]))
                        for a in shards)

        def write(path, entries):
            head, data, at = {}, b"", 0
            for k, arr, dt in entries:
                raw = arr.tobytes()
                head[k] = {"dtype": dt, "shape": list(arr.shape) if arr.ndim > 1 else [1],
                           "data_offsets": [at, at + len(raw)]}
                data += raw
                at += len(raw)
            hb = json.dumps(head).encode()
            path.write_bytes(struct.pack("<Q", len(hb)) + hb + data)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.safetensors"
            path.write_bytes(struct.pack("<Q", len(hb)) + hb + data)
            ple = S.PleFp8(str(path), chunk_rows=4, dim=S.PLE_DIM)
            self.assertEqual(ple.rows, 8)
            self.assertAlmostEqual(ple.scale, float(np.array([0x3C23 << 16], np.uint32).view(np.float32)[0]), places=9)
            got = b"".join(S._ple_job(j) for j in ple.jobs())
            self.assertEqual(len(got), ple.nbytes)
            self.assertEqual(got, want)
            import multiprocessing
            with multiprocessing.Pool(2) as pool:
                self.assertEqual(b"".join(ple.chunks(pool, depth=2)), want)

            # the same table as IQ4_NL rows: 90 bytes a row and the type the engine's own PLE rows are
            iq = S.PleFp8(str(path), chunk_rows=4, quant="iq4_nl", dim=S.PLE_DIM)
            self.assertEqual(iq.row_bytes, 90)
            self.assertEqual((iq.type_name, iq.type_id), ("IQ4_NL", 20))
            self.assertEqual(iq.nbytes, iq.rows * 90)
            want_iq = b"".join(S.fp8_rows_to_iq4_nl(a, float(np.array([0x3C23 << 16], np.uint32).view(np.float32)[0]))
                               for a in shards)
            self.assertEqual(b"".join(S._ple_job(j) for j in iq.jobs()), want_iq)
            with self.assertRaises(S.ConvertError):
                S.PleFp8(str(path), quant="q4_0", dim=S.PLE_DIM)

            # a consolidated release spreads the shards over several files; the scale sits in one of them
            a, b = Path(tmp) / "a.safetensors", Path(tmp) / "b.safetensors"
            write(a, [(stem + "shard_1.weight", shards[1], "F8_E4M3")])
            write(b, [(stem + "weight_scale", scale_bf16, "BF16"), (stem + "shard_0.weight", shards[0], "F8_E4M3")])
            split = S.PleFp8([str(a), str(b)], chunk_rows=4, dim=S.PLE_DIM)
            self.assertEqual(split.rows, 8)
            self.assertEqual(b"".join(S._ple_job(j) for j in split.jobs()), want)
            # a missing shard is refused, not silently dropped
            write(a, [(stem + "shard_2.weight", shards[1], "F8_E4M3")])
            with self.assertRaises(S.ConvertError):
                S.PleFp8([str(a), str(b)], dim=S.PLE_DIM)


class BoundedImapTest(unittest.TestCase):
    def test_order_and_depth(self):
        class Pool:
            live = peak = 0

            def apply_async(self, fn, args):
                Pool.live += 1
                Pool.peak = max(Pool.peak, Pool.live)
                return self

            def get(self):
                Pool.live -= 1
                return 1

        self.assertEqual(sum(S.bounded_imap(Pool(), None, range(20), 3)), 20)
        self.assertEqual(Pool.peak, 3)


class Q6KRequantTest(unittest.TestCase):
    """Q6_K blocks decode (through the reference dequantizer) to within the 6-bit error of their source, and a pack
    rewrite changes only the Q8_0 projections it can."""

    def dequant(self, blob: bytes) -> np.ndarray:
        return ggufq.dequantize(np.frombuffer(blob, dtype=np.uint8), ggufq.GGMLQuantizationType.Q6_K).reshape(-1)

    def test_error_bound(self):
        rng = np.random.default_rng(3)
        x = (rng.standard_normal((64, 512)) * 0.02).astype(np.float32)
        x[3, :256] = 0.0
        x[4, 7] = 0.5
        got = S.q6_k(x)
        self.assertEqual(len(got), 64 * 2 * S.Q6K_BYTES)
        deq = self.dequant(got).reshape(x.shape)
        err = deq - x
        self.assertLess(np.sqrt((err ** 2).mean()), 0.025 * x.std())
        blk = np.abs(x).reshape(-1, 256).max(axis=1)
        self.assertTrue((np.abs(err).reshape(-1, 256).max(axis=1) <= blk * 0.035 + 1e-7).all())
        np.testing.assert_array_equal(deq[3, :256], 0.0)

    def test_from_q8_0_is_within_both_steps(self):
        rng = np.random.default_rng(4)
        x = (rng.standard_normal((8, 256)) * 0.05).astype(np.float32)
        q8 = S.q8_0(x)
        vals = S.q8_0_values(np.frombuffer(q8, dtype=np.uint8)).reshape(x.shape)
        self.assertLessEqual(np.abs(vals - x).max(), np.abs(x).max() / 127 * 0.51)
        deq = self.dequant(S.q6_k(vals)).reshape(x.shape)
        self.assertLess(np.sqrt(((deq - x) ** 2).mean()), 0.025 * x.std())

    def test_large_input_quantizes_each_block_once(self):
        """A matrix of many blocks must quantize each block the same as it does alone: a per-group term that goes
        wrong only at scale zeroes whole 16-value groups, which both checks below catch."""
        rng = np.random.default_rng(6)
        x = (rng.standard_normal((512, 512)) * 0.03).astype(np.float32)       # 1024 blocks
        blob = S.q6_k(x)
        self.assertEqual(blob[:len(S.q6_k(x[:8]))], S.q6_k(x[:8]))
        deq = self.dequant(blob).reshape(x.shape)
        self.assertLess(np.sqrt(((deq - x) ** 2).mean()), 0.02 * x.std())
        self.assertLess((deq == 0).mean(), 0.06)

    def test_gdn_head_order(self):
        src = S.gdn_block_source()
        self.assertEqual(sorted(src), list(range(48)))
        self.assertEqual(list(src[:4]), [0, 3, 6, 9])           # GGUF head r * 16 + k comes from checkpoint head k * 3 + r
        self.assertEqual(src[16], 1)
        idx = S.gdn_index(4096 + 6144, 4096)
        np.testing.assert_array_equal(idx[:4096], np.arange(4096))
        self.assertEqual(sorted(idx), list(range(4096 + 6144)))
        self.assertEqual(idx[4096 + 128], 4096 + 3 * 128)

    def test_pack_rewrite(self):
        rng = np.random.default_rng(5)
        a = (rng.standard_normal((6, 512)) * 0.03).astype(np.float32)       # blk.0.attn_qkv: ne0 512, 6 rows
        b = (rng.standard_normal((4, 160)) * 0.03).astype(np.float32)       # blk.0.attn_k: rows not whole blocks
        qa, qb = S.q8_0(a), S.q8_0(b)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            w = ModelWriter(str(t / "base.basalt"))
            w.add_bytes("dense", b"d" * 100)
            offs = w.add_parts("gguf", [qa, qb], 32)
            w.add_bytes("experts", b"e" * 300)
            tens = {"blk.0.attn_qkv.weight": {"type": "Q8_0", "type_id": 8, "shape": [512, 6], "bytes": len(qa), "offset": offs[0]},
                    "blk.0.attn_k.weight": {"type": "Q8_0", "type_id": 8, "shape": [160, 4], "bytes": len(qb), "offset": offs[1]}}
            w.add_bytes("meta", json.dumps({"tensors": tens}).encode())
            w.close()
            out = t / "out.basalt"
            args = type("A", (), {"out": str(out), "requant_dense_q6k": str(t / "base.basalt"), "checkpoint": None,
                                  "workers": 2, "force": False})
            convert.requant_dense(args)
            m = ModelFile(str(out))
            meta = json.loads(m.read("meta"))
            self.assertEqual(m.read("dense"), b"d" * 100)
            self.assertEqual(m.read("experts"), b"e" * 300)
            ta, tb = meta["tensors"]["blk.0.attn_qkv.weight"], meta["tensors"]["blk.0.attn_k.weight"]
            self.assertEqual((ta["type"], ta["type_id"], ta["bytes"]), ("Q6_K", 14, 6 * 2 * S.Q6K_BYTES))
            self.assertEqual(tb["type"], "Q8_0")
            g = m.read("gguf")
            self.assertEqual(g[tb["offset"]:tb["offset"] + tb["bytes"]], qb)
            deq = self.dequant(g[ta["offset"]:ta["offset"] + ta["bytes"]]).reshape(a.shape)
            self.assertLess(np.sqrt(((deq - a) ** 2).mean()), 0.03 * a.std())

    def test_pack_rewrite_preserves_own_section_tensors(self):
        rng = np.random.default_rng(7)
        a = (rng.standard_normal((6, 512)) * 0.03).astype(np.float32)
        qa = S.q8_0(a)
        engram_blob = bytes(range(200))
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            w = ModelWriter(str(t / "base.basalt"))
            w.add_bytes("dense", b"d" * 100)
            offs = w.add_parts("gguf", [qa], 32)
            w.add_bytes("engram", engram_blob)
            tens = {
                "blk.0.attn_qkv.weight": {"type": "Q8_0", "type_id": 8, "shape": [512, 6], "bytes": len(qa), "offset": offs[0]},
                "blk.0.engram.weight": {"section": "engram", "type": "Q8_0", "type_id": 8, "shape": [64, 2],
                                        "bytes": len(engram_blob), "offset": 0},
            }
            w.add_bytes("meta", json.dumps({"tensors": tens}).encode())
            w.close()
            out = t / "out.basalt"
            args = type("A", (), {"out": str(out), "requant_dense_q6k": str(t / "base.basalt"), "checkpoint": None,
                                  "workers": 2, "force": False})
            convert.requant_dense(args)
            m = ModelFile(str(out))
            meta = json.loads(m.read("meta"))
            self.assertEqual(m.read("engram"), engram_blob)
            self.assertEqual(meta["tensors"]["blk.0.engram.weight"], tens["blk.0.engram.weight"])
            ta = meta["tensors"]["blk.0.attn_qkv.weight"]
            self.assertEqual((ta["type"], ta["type_id"], ta["bytes"]), ("Q6_K", 14, 6 * 2 * S.Q6K_BYTES))
            # gguf must hold only the gguf tensor (not a spurious copy of engram)
            self.assertEqual(len(m.read("gguf")), ta["offset"] + ta["bytes"])

    def test_verify_pack_kind3_dense_file_offset(self):
        import verify_pack
        rng = np.random.default_rng(9)
        t1 = rng.standard_normal((16, 32)).astype(np.float32)       # 2048 B stored F32 -> 1024 B F16 runtime (kind 3)
        t2 = rng.standard_normal((16, 32)).astype(np.float32)       # 2048 B stored F32 -> 2048 B F32 runtime (kind 2)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            gw = GGUFWriter()
            gw.add("general.architecture", "qwen4exp")
            gw.add_f32("blk.0.ssm_a", t1)
            gw.add_f32("blk.0.attn_norm.weight", t2)
            gguf_path = gw.write(t / "src.gguf")

            src = S.SourceModel([gguf_path])
            # Custom arch: ssm_a wants F16 (stored as kind "3", F32->F16 narrowing), attn_norm wants F32 (kind "2")
            class Kind3Arch:
                not_in_dense = frozenset()
                @staticmethod
                def form_of(name):
                    return "F16" if name == "blk.0.ssm_a" else "F32"
                @staticmethod
                def native(name, tname):
                    return False

            dense = S.Dense(src, arch=Kind3Arch())
            blob = b"".join(dense.chunks())
            idx = dense.index_text()
            # Sanity: r[3] (file offset = 2048) != r[5] (pool offset = 1024) for the second tensor!
            rows = verify_pack.parse_index(idx)
            self.assertNotEqual(int(rows["blk.0.attn_norm.weight"][3]), int(rows["blk.0.attn_norm.weight"][5]))

            pack = t / "pack.basalt"
            w = ModelWriter(str(pack))
            w.add_bytes("dense", blob)
            w.add_bytes("dense.index", idx)
            w.add_bytes("tokenizer/vocab.json", b"{}")
            w.add_bytes("tokenizer/merges.txt", b"")
            w.add_bytes("tokenizer/token_type.json", b"[]")
            w.add_bytes("tokenizer/tokenizer.json", b"{}")
            w.add_bytes("tokenizer/chat_template.jinja", b"tpl")
            w.add_bytes("meta", json.dumps({
                "tensors": {},
                "gguf_kv": {"tokenizer.ggml.tokens": [], "tokenizer.chat_template": "tpl"},
                "license": {"text": "Apache-2.0"},
            }).encode())
            w.close()
            del dense, src
            import gc
            gc.collect()
            self.assertTrue(verify_pack.verify(pack, gguf_path, workers=1))
            gc.collect()

    def test_dense_q6k_rejects_nan(self):
        rng = np.random.default_rng(12)
        a = (rng.standard_normal((2, 256)) * 0.03).astype(np.float32)
        qa = bytearray(S.q8_0(a))
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # 1) NaN in BF16 checkpoint source must raise ConvertError (not be masked by nan > 1.05 == False).
            w = ModelWriter(str(t / "base.basalt"))
            offs = w.add_parts("gguf", [bytes(qa)], 32)
            tens = {"blk.0.attn_q.weight": {"type": "Q8_0", "type_id": 8, "shape": [256, 2], "bytes": len(qa), "offset": offs[0]}}
            w.add_bytes("meta", json.dumps({"tensors": tens}).encode())
            w.close()
            ck = t / "ck"
            ck.mkdir()
            u16 = (a.view(np.uint32) >> 16).astype("<u2")
            u16[0, 0] = 0x7FC0  # BF16 NaN
            raw_bf16 = u16.tobytes()
            head = json.dumps({"model.language_model.layers.0.self_attn.q_proj.weight": {
                "dtype": "BF16", "shape": [2, 256], "data_offsets": [0, len(raw_bf16)]}}).encode()
            (ck / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + raw_bf16)
            plan = S.DenseQ6K(tens, str(ck))
            m = ModelFile(str(t / "base.basalt"))
            gguf_off, _ = m.section("gguf")
            import multiprocessing
            with multiprocessing.Pool(1) as pool:
                with self.assertRaises(S.ConvertError):
                    list(plan.chunks("blk.0.attn_q.weight", tens["blk.0.attn_q.weight"], str(t / "base.basalt"), gguf_off, pool))

            # 2) NaN fp16 scale in pack Q8_0 (st_path=None) must also raise ConvertError.
            qa[0:2] = b"\x00\x7e"  # fp16 NaN
            w2 = ModelWriter(str(t / "nan_q8.basalt"))
            offs2 = w2.add_parts("gguf", [bytes(qa)], 32)
            tens2 = {"blk.0.attn_q.weight": {"type": "Q8_0", "type_id": 8, "shape": [256, 2], "bytes": len(qa), "offset": offs2[0]}}
            w2.add_bytes("meta", json.dumps({"tensors": tens2}).encode())
            w2.close()
            plan2 = S.DenseQ6K(tens2, None)
            m2 = ModelFile(str(t / "nan_q8.basalt"))
            gguf_off2, _ = m2.section("gguf")
            with multiprocessing.Pool(1) as pool:
                with self.assertRaises(S.ConvertError):
                    list(plan2.chunks("blk.0.attn_q.weight", tens2["blk.0.attn_q.weight"], str(t / "nan_q8.basalt"), gguf_off2, pool))


def jq4k_reference_row(x):
    """quantize_row_jqk_impl (16 levels, phase 15, scales -32..31, ntry 7, plain weights) with the block's own
    dequantization, one 256-value superblock in scalar Python: the reference the vectorized quantizer is checked
    against (float ties may flip between the two, so comparisons carry a tolerance)."""
    kv = (-127, -96, -78, -62, -47, -34, -22, -11, -1, 11, 23, 36, 51, 67, 85, 104)
    phase = 15
    x = [float(v) for v in x]
    sigma2 = 2.0 * sum(v * v for v in x) / 256.0
    cb = (kv, tuple(v + phase for v in kv))

    def bindex(vals, v):
        idx, step = 0, 8
        while step:
            j = idx + step
            idx = j if 2.0 * v >= float(vals[j - 1] + vals[j]) else idx
            step //= 2
        return idx

    extra, scales, max_scale = 0, [0.0] * 16, 0.0
    for ib in range(16):
        xb = x[16 * ib:16 * ib + 16]
        w = [v * v for v in xb]
        if max(abs(v) for v in xb) < 1e-15:
            continue
        maxv = xb[max(range(16), key=lambda j: abs(xb[j]))]
        d = best = 0.0
        best_p = 0
        for p in (0, 1):
            for v0 in (cb[p][0], cb[p][15]):
                for itry in range(-7, 8):
                    iden = (itry + v0) / maxv
                    sqx = sumq2 = 0.0
                    for j in range(16):
                        q = cb[p][bindex(cb[p], iden * xb[j])]
                        sqx += w[j] * q * xb[j]
                        sumq2 += w[j] * q * q
                    if sumq2 > 0 and sqx * sqx > best * sumq2:
                        d, best, best_p = sqx / sumq2, sqx * sqx / sumq2, p
        scales[ib] = d
        if best_p:
            extra |= 1 << ib
        if abs(d) > abs(max_scale):
            max_scale = d
    raw = max_scale / -32.0
    hp = np.array(raw, dtype=np.float16)
    if abs(float(hp)) < abs(raw):
        hp = (hp.view(np.uint16) + np.uint16(1)).view(np.float16)
    d = float(hp)
    idg = 1.0 / d if d != 0.0 else 0.0
    ls = [min(31, max(-32, int(np.rint(idg * s)))) for s in scales]

    def codes(dl_d):
        L = []
        for ib in range(16):
            dl = dl_d * ls[ib]
            idl = 1.0 / dl if dl != 0.0 else 0.0
            v = cb[(extra >> ib) & 1]
            L += [bindex(v, idl * x[16 * ib + j]) for j in range(16)]
        return L

    L = codes(d)
    sqx = sumq2 = 0.0
    for ib in range(16):
        v = cb[(extra >> ib) & 1]
        for j in range(16):
            q = v[L[16 * ib + j]] * ls[ib]
            sqx += x[16 * ib + j] ** 2 * q * x[16 * ib + j]
            sumq2 += x[16 * ib + j] ** 2 * q * q
    if sumq2 > 0:
        d = float(np.array(sqx / sumq2, dtype=np.float16))
        L = codes(d)
    out = []
    for ib in range(16):
        dl = d * ls[ib]
        ph = phase if (extra >> ib) & 1 else 0
        for j in range(16):
            out.append(dl * (kv[L[16 * ib + j]] + ph))
    return np.array(out, np.float32)


class Jq4KTest(unittest.TestCase):
    """JQ4_K rows (type 47): the block layout and the scale and code ranges, the zero and weighted paths, the
    quantizer's determinism, and the vectorized quantizer against the scalar reference of its own rule."""

    @staticmethod
    def decode(blob: bytes) -> np.ndarray:
        return ggufq.dequantize(np.frombuffer(blob, np.uint8), ggufq.GGMLQuantizationType.JQ4_K)

    def test_against_the_scalar_reference(self):
        rng = np.random.default_rng(3)
        x = (rng.standard_normal((6, 256)) * 0.05).astype(np.float32)
        x[1, :16] = 0.0                       # an all-zero sub-block
        x[2, 16:32] *= 1e-9                   # a sub-block far below the others
        x[3] = 1e4 * rng.standard_normal(256).astype(np.float32)
        got = self.decode(S.jq4_k(x)).reshape(x.shape)
        for r in range(x.shape[0]):
            want = jq4k_reference_row(x[r])
            rel = np.linalg.norm(got[r] - want) / max(np.linalg.norm(want), 1e-30)
            self.assertLess(rel, 5e-3, f"row {r}: rel {rel:.2e}")

    def test_blocks_ranges_and_paths(self):
        rng = np.random.default_rng(5)
        x = (rng.standard_normal((5, 256)) * 0.05).astype(np.float32)
        x[1, :16] = 0.0
        x[2, 16:32] *= 1e-9
        x[3] = 1e4 * rng.standard_normal(256).astype(np.float32)
        got = S.jq4_k(x)
        self.assertEqual(len(got), 5 * 144)
        self.assertEqual(got, S.jq4_k(x))                       # deterministic
        y = self.decode(got).reshape(x.shape)
        self.assertLess(np.linalg.norm(y - x) / np.linalg.norm(x), 0.12)
        zero = self.decode(S.jq4_k(np.zeros((2, 256), np.float32))).reshape(2, 256)
        self.assertTrue((zero == 0).all())                      # an all-zero superblock decodes to zeros
        w = np.linspace(0.2, 3.0, 256).astype(np.float32)
        yw = self.decode(S.jq4_k(x, w)).reshape(x.shape)
        self.assertLess(np.linalg.norm(yw - x) / np.linalg.norm(x), 0.12)
        with self.assertRaises(ValueError):
            S.jq4_k(np.zeros((3, 100), np.float32))             # not whole superblocks
        with self.assertRaises(ValueError):
            S.jq4_k(x, np.zeros(200, np.float32))               # weights of another width
