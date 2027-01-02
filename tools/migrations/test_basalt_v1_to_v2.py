"""Tests for basalt_v1_to_v2.py on a tiny version 1 file.

    python3 -m unittest discover -s tools/migrations -p 'test_*.py'"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "convert"))
import basalt_v1_to_v2 as M  # noqa: E402
import hc8 as H  # noqa: E402
import model_file  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402


class Migrate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        rng = np.random.default_rng(2)
        self.w = (rng.standard_normal((2, 64)).astype(np.float32).view(np.uint32) >> 16).astype("<u2")
        self.mw = (rng.standard_normal((1, 32)).astype(np.float32).view(np.uint32) >> 16).astype("<u2")
        dense = b"\1" * 64 + self.w.tobytes()
        index = ("# dense index v3\n# align 64 pool 384 tensors 2\n"
                 "blk.0.attn_q.weight 0 2 0 64 0 64 16 1 0 0 1 0 0 0 0 0 0 0\n"
                 f"blk.0.hc_attn_down.weight 0 4 64 256 64 256 64 2 0 0 1 0 0 0 0 0 0 0\n").encode()
        mtp_index = f"attn_hyper_connection.input_mix_weight_down.weight bf16 1 32 0 {self.mw.nbytes}\n".encode()
        self.meta = {"format": "basalt", "version": 1, "name": "Tiny", "converter": {"tool": "c.py", "git": "abc"},
                     "gguf_kv": {"general.sampling.top_k": 20}, "profile": {"n_pairs": 1}, "hc8": {"bytes": 3},
                     "sampling": {"temperature": 1.0, "top_k": 40, "top_p": 0.95, "presence_penalty": 0.0}}
        self.sections = [("tokenizer/vocab.json", b'{"a":0}'), ("dense", dense), ("dense.index", index),
                         ("mtp/dense", self.mw.tobytes()), ("mtp/dense.index", mtp_index), ("profile", b"P" * 20),
                         ("hc8", b"old"), ("vision/mmproj", b"M" * 100)]
        self.v1 = self.t / "old.basalt"
        saved, model_file.LEGACY_VERSION = model_file.LEGACY_VERSION, 1   # a one-file pack writes the legacy version
        try:
            w = ModelWriter(str(self.v1))
            for n, b in self.sections:
                w.add_bytes(n, b)
            w.add_bytes("meta", json.dumps(self.meta).encode())
            w.close()
        finally:
            model_file.LEGACY_VERSION = saved

    def tearDown(self):
        self.tmp.cleanup()

    def test_source_can_have_the_old_staging_name(self):
        out = self.t / "new.basalt"
        src = self.v1.rename(self.t / "new.basalt.partial")
        original = src.read_bytes()
        M.migrate(src, out)
        self.assertEqual(src.read_bytes(), original)
        self.assertEqual(ModelFile(str(out)).version, 2)

    def test_other_writer_finishes_before_publication(self):
        out = self.t / "new.basalt"
        partial = self.t / "new.basalt.partial"
        partial.write_bytes(b"other work")
        close = ModelWriter.close

        def finish(writer):
            close(writer)
            out.write_bytes(b"other result")

        with mock.patch.object(ModelWriter, "close", finish), self.assertRaisesRegex(SystemExit, "exists"):
            M.migrate(self.v1, out)
        self.assertEqual(out.read_bytes(), b"other result")
        self.assertEqual(set(self.t.glob("*.partial")), {partial})
        with mock.patch.object(sys, "argv", ["migrate", str(self.v1), str(out), "--force"]):
            M.main()
        self.assertEqual(ModelFile(str(out)).version, 2)
        self.assertEqual(partial.read_bytes(), b"other work")

    def test_migrate(self):
        out = self.t / "new.basalt"
        M.migrate(self.v1, out)
        m = ModelFile(str(out))
        self.assertEqual(m.version, 2)
        self.assertEqual(m.names(), [n for n, _ in self.sections if n not in ("profile", "hc8")] + ["hc8", "meta"])
        for n, b in self.sections:
            if n not in ("profile", "hc8"):
                self.assertEqual(m.read(n), b, n)
        for n in m.names():
            self.assertTrue(m.verify(n), n)
        t = H.read_table(m.read("hc8"))
        self.assertEqual(list(t), ["blk.0.hc_attn_down.weight", "mtp.attn_hyper_connection.input_mix_weight_down.weight"])
        self.assertEqual(t["blk.0.hc_attn_down.weight"][3], H.quantize(self.w))
        self.assertEqual(t["mtp.attn_hyper_connection.input_mix_weight_down.weight"][3], H.quantize(self.mw))
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["version"], 2)
        for k in ("profile", "hc8", "sampling"):
            self.assertNotIn(k, meta)
        self.assertEqual(meta["converter"], {"tool": "c.py"})
        kv = meta["gguf_kv"]
        self.assertEqual(kv["general.sampling.top_k"], 20)          # the GGUF's own value stays
        self.assertEqual((kv["general.sampling.temp"], kv["general.sampling.top_p"]), (1.0, 0.95))
        self.assertNotIn("general.sampling.presence_penalty", kv)

    def test_close_error_preserves_write_error_and_cleans_staging(self):
        out = self.t / "new.basalt"

        def fail_write(writer, *args):
            close = writer.f.close

            def fail_close():
                close()
                raise OSError("close failed")

            writer.f.close = fail_close
            raise OSError("write failed")

        with mock.patch.object(ModelWriter, "add_file", fail_write), self.assertRaisesRegex(OSError, "write failed"):
            M.migrate(self.v1, out)
        self.assertEqual(list(self.t.glob("*.partial")), [])
        self.assertFalse(out.exists())

    def test_refusals(self):
        out = self.t / "new.basalt"
        M.migrate(self.v1, out)
        with mock.patch.object(M, "stage_pack") as stage, self.assertRaisesRegex(SystemExit, "exists"):
            M.migrate(self.v1, out)
        stage.assert_not_called()
        with self.assertRaises(SystemExit) as c:
            M.migrate(out, self.t / "again.basalt")
        self.assertIn("version 2", str(c.exception))
        with self.assertRaises(ValueError) as c:
            ModelFile(str(self.v1))
        self.assertIn("tools/migrations/basalt_v1_to_v2.py", str(c.exception))
        with open(self.v1, "rb") as f:
            self.assertEqual(struct.unpack_from("<I", f.read(12), 8)[0], 1)
        self.assertEqual(list(self.t.glob("*.partial")), [])

    def _write_v1(self, path: Path, sections: list[tuple[str, bytes]]) -> None:
        saved, model_file.LEGACY_VERSION = model_file.LEGACY_VERSION, 1   # a one-file pack writes the legacy version
        try:
            w = ModelWriter(str(path))
            for n, b in sections:
                w.add_bytes(n, b)
            w.add_bytes("meta", json.dumps(self.meta).encode())
            w.close()
        finally:
            model_file.LEGACY_VERSION = saved

    def test_migrate_without_dense_index(self):
        src = self.t / "no_dense.basalt"
        out = self.t / "no_dense_v2.basalt"
        self._write_v1(src, [("tokenizer/vocab.json", b'{"a":0}'), ("gguf", b"G" * 64), ("profile", b"P" * 8)])
        M.migrate(src, out)
        m = ModelFile(str(out))
        self.assertEqual(m.version, 2)
        self.assertNotIn("hc8", m.names())
        self.assertEqual(m.names(), ["tokenizer/vocab.json", "gguf", "meta"])

    def test_migrate_omits_empty_hc8(self):
        src = self.t / "no_hc.basalt"
        out = self.t / "no_hc_v2.basalt"
        index = ("# dense index v3\n# align 64 pool 64 tensors 1\n"
                 "blk.0.attn_q.weight 0 2 0 64 0 64 16 1 0 0 1 0 0 0 0 0 0 0\n").encode()
        self._write_v1(src, [("dense", b"\1" * 64), ("dense.index", index)])
        M.migrate(src, out)
        m = ModelFile(str(out))
        self.assertEqual(m.version, 2)
        self.assertNotIn("hc8", m.names())

    def test_migrate_mtp_only_hc8(self):
        src = self.t / "mtp_only.basalt"
        out = self.t / "mtp_only_v2.basalt"
        mtp_index = f"attn_hyper_connection.input_mix_weight_down.weight bf16 1 32 0 {self.mw.nbytes}\n".encode()
        self._write_v1(src, [("mtp/dense", self.mw.tobytes()), ("mtp/dense.index", mtp_index)])
        M.migrate(src, out)
        m = ModelFile(str(out))
        self.assertIn("hc8", m.names())
        t = H.read_table(m.read("hc8"))
        self.assertEqual(list(t), ["mtp.attn_hyper_connection.input_mix_weight_down.weight"])


if __name__ == "__main__":
    unittest.main()
