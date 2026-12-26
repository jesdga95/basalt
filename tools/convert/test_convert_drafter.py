from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib
import json
import tempfile
import unittest

import convert
import model_sections as S
import numpy as np
import test_convert
from gguf_writer import GGUFWriter
from test_convert import TOKENS


class DrafterTest(unittest.TestCase):
    """The draft layer's sections at tiny dimensions."""

    H, FF, NE = 64, 64, 2

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        self._dims = (S.MTP_H, S.MTP_FF, S.MTP_NE)
        S.MTP_H, S.MTP_FF, S.MTP_NE = self.H, self.FF, self.NE
        rng = np.random.default_rng(1)
        manifest, self.vals = [], {}

        def put(name, shape):
            u16 = (rng.standard_normal(shape).astype(np.float32).view(np.uint32) >> 16).astype("<u2")
            f = name.replace(".", "_") + ".bin"
            u16.tofile(self.src / f)
            self.vals[name] = (u16.astype(np.uint32) << 16).view(np.float32)
            manifest.append({"name": name, "shape": list(shape), "file": f, "sha256": "0" * 64})

        put("mtp.fc_embedding.weight", (4, 64))                       # Q8_0
        put("mtp.hyper_connection_mixer.hc_norm.weight", (8,))        # norm: F32, +1
        put("mtp.layers.0.mlp.gate.weight", (4, 64))                  # BF16 as it is
        put("mtp.layers.0.mlp.experts.gate_up_proj", (self.NE, 2 * self.FF, self.H))
        put("mtp.layers.0.mlp.experts.down_proj", (self.NE, self.H, self.FF))
        (self.src / "mtp-manifest.json").write_text(json.dumps(manifest))

    def tearDown(self):
        S.MTP_H, S.MTP_FF, S.MTP_NE = self._dims
        self.tmp.cleanup()

    def test_dense(self):
        m = S.Mtp(self.src)
        blob = b"".join(m.dense_chunks())
        lines = [l.split() for l in m.dense_index().decode().splitlines()]
        self.assertEqual([l[0] for l in lines],
                         ["fc_embedding.weight", "hyper_connection_mixer.hc_norm.weight", "mlp.gate.weight"])
        by = {l[0]: l for l in lines}
        kind, rows, cols, off, n = by["fc_embedding.weight"][1:]
        self.assertEqual((kind, rows, cols, off), ("q8_0", "4", "64", "0"))
        self.assertEqual(blob[:int(n)], S.q8_0(self.vals["mtp.fc_embedding.weight"]))
        kind, rows, cols, off, n = by["hyper_connection_mixer.hc_norm.weight"][1:]
        self.assertEqual((kind, rows, cols), ("f32", "1", "8"))
        self.assertEqual(int(off) % 256, 0)
        got = np.frombuffer(blob[int(off):int(off) + int(n)], dtype="<f4")
        np.testing.assert_array_equal(got, self.vals["mtp.hyper_connection_mixer.hc_norm.weight"] + 1.0)
        kind, rows, cols, off, n = by["mlp.gate.weight"][1:]
        self.assertEqual(kind, "bf16")
        got = np.frombuffer(blob[int(off):int(off) + int(n)], dtype="<u2")
        np.testing.assert_array_equal((got.astype(np.uint32) << 16).view(np.float32).reshape(4, 64),
                                      self.vals["mtp.layers.0.mlp.gate.weight"])

    def test_experts(self):
        m = S.Mtp(self.src)
        blobs = list(m.expert_chunks())
        self.assertEqual(len(blobs), self.NE)
        size = 3 * (self.H * self.FF * 18 // 64)
        self.assertTrue(all(len(b) == size for b in blobs))
        # layout: the gate/up code plane first (rows interleaved: gate r, up r), then the down codes, then the scales
        gu = self.vals["mtp.layers.0.mlp.experts.gate_up_proj"][1]
        q_gate0 = S.q2_0(gu[0]).reshape(1, 18)
        q_up0 = S.q2_0(gu[self.FF]).reshape(1, 18)
        codes = np.frombuffer(blobs[1], dtype=np.uint8)
        self.assertEqual(codes[0:16].tobytes(), q_gate0[0, 2:].tobytes())
        self.assertEqual(codes[16:32].tobytes(), q_up0[0, 2:].tobytes())
        scales_at = 2 * self.FF * 16 + self.H * (self.FF // 64) * 16
        self.assertEqual(blobs[1][scales_at:scales_at + 2], q_gate0[0, :2].tobytes())
        self.assertEqual(blobs[1][scales_at + 2:scales_at + 4], q_up0[0, :2].tobytes())

    def test_geometry_from_manifest(self):
        # Mtp reads (ne, ff, h) from gate_up_proj's shape without mutating module globals, and tolerates missing shape
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            ne, ff, h = 3, 64, 128
            np.zeros((ne, 2 * ff, h), dtype="<u2").tofile(p / "gu.bin")
            np.zeros((ne, h, ff), dtype="<u2").tofile(p / "dn.bin")
            mf = [{"name": "mtp.layers.0.mlp.experts.gate_up_proj", "shape": [ne, 2 * ff, h],
                   "file": "gu.bin", "sha256": "0" * 64},
                  {"name": "mtp.layers.0.mlp.experts.down_proj", "shape": [ne, h, ff],
                   "file": "dn.bin", "sha256": "0" * 64}]
            (p / "mtp-manifest.json").write_text(json.dumps(mf))
            before = (S.MTP_H, S.MTP_FF, S.MTP_NE)
            m = S.Mtp(p)
            self.assertEqual((m.h, m.ff, m.ne), (h, ff, ne))
            self.assertEqual((S.MTP_H, S.MTP_FF, S.MTP_NE), before)
            self.assertEqual(len(list(m.expert_chunks())), ne)
            # missing shape falls back to module defaults without KeyError
            del mf[0]["shape"]
            (p / "mtp-manifest.json").write_text(json.dumps(mf))
            m2 = S.Mtp(p)
            self.assertEqual((m2.h, m2.ff, m2.ne), before)

    def test_q2_0_is_a_valid_quantization(self):
        x = np.random.default_rng(2).standard_normal(256).astype(np.float32)
        b = S.q2_0(x).reshape(-1, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, 64).astype(np.float32)
        back = ((codes - 1.0) * d).reshape(-1)
        self.assertLess(float(np.abs(back - x).mean()), 0.5 * float(np.abs(x).mean()))

    def test_in_a_model(self):
        t = test_convert.ConvertTest("test_sections")
        t.setUp()
        try:
            (t.t / "dv.bin").write_bytes(np.array([0, 1, 5], dtype="<i4").tobytes())
            convert.convert(t.args(mtp_source=str(self.src), draft_vocab=str(t.t / "dv.bin")))
            m = t.model()
            self.assertEqual({n for n in m.names() if n.startswith("mtp/")},
                             {"mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/draft_vocab"})
            self.assertEqual(len(m.read("mtp/experts")), self.NE * 3 * (self.H * self.FF * 18 // 64))
            self.assertEqual(m.read("mtp/draft_vocab"), (t.t / "dv.bin").read_bytes())
            self.assertEqual(t.planned(mtp_source=str(self.src), draft_vocab=str(t.t / "dv.bin"), force=True),
                             {k: m.sections[k][1] for k in m.names()})
            # verify_pack must handle 6-col external mtp/dense.index without falsely flagging MTP tensors.
            import verify_pack
            from gguf_reader import GGUFFile
            g0 = GGUFFile(t.gguf)
            raw = t.gguf.read_bytes()
            gw = GGUFWriter()
            for k, v in g0.metadata.items():
                if isinstance(v, int) and not isinstance(v, bool):
                    gw.add(k, v, "u32")
                elif isinstance(v, float):
                    gw.add(k, v, "f32")
                else:
                    gw.add(k, v)
            gw.add("tokenizer.chat_template", "{{ x }}")
            for ti in g0.tensors:
                nb = ti.expected_bytes()
                gw.add_raw(ti.name, ti.shape, ti.type_name, raw[g0.data_start + ti.offset:g0.data_start + ti.offset + nb])
            g_tpl = gw.write(t.t / "mtp-tpl.gguf")
            t.tok["vocab.json"] = json.dumps({tok: i for i, tok in enumerate(TOKENS)}).encode()
            out_mtp = t.t / "mtp-verify.basalt"
            convert.convert(t.args(gguf=[str(g_tpl)], out=str(out_mtp), mtp_source=str(self.src),
                                   draft_vocab=str(t.t / "dv.bin")))
            self.assertTrue(verify_pack.verify(str(out_mtp), str(g_tpl), workers=1))

            # Mtp.expert_chunks(pool) must be bit-exact against single-threaded Mtp.expert_chunks().
            import multiprocessing
            mtp = S.Mtp(self.src)
            serial = list(mtp.expert_chunks())
            with multiprocessing.Pool(2) as pool:
                parallel = list(mtp.expert_chunks(pool))
            self.assertEqual(parallel, serial)

            (t.t / "dv.bin").write_bytes(np.array([0, 6], dtype="<i4").tobytes())      # 6 is outside the 6 tokens
            with self.assertRaises(SystemExit):
                convert.convert(t.args(mtp_source=str(self.src), draft_vocab=str(t.t / "dv.bin"), force=True))
        finally:
            t.tearDown()

    def test_tuned_dense(self):
        t = test_convert.ConvertTest("test_sections")
        t.setUp()
        try:
            mtp = S.Mtp(self.src)
            plain = b"".join(mtp.dense_chunks())
            tuned = bytes(b ^ 0x5A for b in plain)
            f = t.t / "tuned.bin"
            f.write_bytes(tuned)
            convert.convert(t.args(mtp_source=str(self.src), mtp_dense=str(f)))
            m = t.model()
            self.assertEqual(m.read("mtp/dense"), tuned)
            self.assertEqual(m.read("mtp/dense.index"), mtp.dense_index())
            meta = json.loads(m.read("meta"))
            self.assertEqual(meta["mtp"]["dense"], {"tuning": "self_distilled", "sha256": hashlib.sha256(tuned).hexdigest()})
            f.write_bytes(tuned[:-1])
            with self.assertRaises(SystemExit):
                convert.convert(t.args(mtp_source=str(self.src), mtp_dense=str(f), force=True))
            with self.assertRaises(SystemExit):
                convert.convert(t.args(mtp_dense=str(f), force=True))
        finally:
            t.tearDown()


if __name__ == "__main__":
    unittest.main()
