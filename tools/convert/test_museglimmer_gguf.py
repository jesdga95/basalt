"""GGUF block layout, folded norms and the DFlash tap columns, independent of a downloaded checkpoint."""
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import museglimmer_gguf as mg  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES  # noqa: E402
from gguf_writer import GGUFWriter, TYPE_IDS  # noqa: E402


class GlimmerBlocks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = pathlib.Path(tmp.name) / "tiny.gguf"
        w = GGUFWriter()
        w.add("general.architecture", "muse-glimmer")
        self.q = np.arange(256*66, dtype=np.uint8).reshape(256, 66)
        w.add_raw("q", [256, 256, 1, 1], "IQ2_XXS", self.q)
        self.nv = np.arange(256*144, dtype=np.uint8).reshape(256, 144)
        w.add_raw("nv", [256, 256], "NVFP4", self.nv)
        w.add_f32("nv.scale", np.array([0.125], dtype="<f4"))
        self.b = np.arange(256*256, dtype="<u2").reshape(256, 256)
        w.add_raw("bf", [256, 256], "BF16", self.b)
        self.fc = np.arange(7*5*18, dtype=np.uint8).reshape(7, 5, 18)
        w.add_raw("fc.weight", [160, 7], "Q4_0", self.fc)
        self.norm = np.linspace(.5, 1.5, 32, dtype="<f4")
        w.add_f32("norm", self.norm)
        w.write(self.file)
        self.src = mg.Source(self.file, "muse-glimmer")
        self.plan = mg.Plan.__new__(mg.Plan)
        self.plan.items = []

    def data(self, index=-1):
        n, ty, tid, shape, size, read, how = self.plan.items[index]
        raw = b"".join(read().chunks)
        self.assertEqual(size, len(raw))
        return raw

    def test_rotary_moves_rows_only(self):
        self.plan.matrix(self.src, "q", 256, 256, rotary=True)
        self.assertEqual(self.plan.items[-1][1:4], ("IQ2_XXS", 16, [256, 256]))
        order = [head+i for head in (0, 128) for start in (0, 1) for i in range(start, 128, 2)]
        self.assertEqual(self.data(), self.q[order].tobytes())

    def test_gsq_rco_q2_0(self):
        # GSQ-RCO uses Q2_0 in both ordinary projections and rotary Q rows.
        w = GGUFWriter()
        w.add("general.architecture", "muse-glimmer")
        raw = np.random.default_rng(7).integers(256, size=(256, 4 * 18), dtype=np.uint8)
        w.add_raw("blk.0.attn_q.weight", [256, 256], "Q2_0", raw)
        path = self.file.with_name("gsq.gguf")
        w.write(path)
        src = mg.Source(path, "muse-glimmer")
        self.plan.matrix(src, "blk.0.attn_q.weight", 256, 256, rotary=True)
        self.assertEqual(self.plan.items[-1][1:5], ("Q2_0", 42, [256, 256], raw.nbytes))
        order = np.arange(256).reshape(2, 64, 2).transpose(0, 2, 1).reshape(-1)
        self.assertEqual(self.data(), raw[order].tobytes())
        with self.assertRaises(mg.S.ConvertError):
            self.plan.matrix(src, "blk.0.attn_q.weight", 256, 256, draft=True)

    def test_taps_by_column(self):
        for j in range(5):
            self.plan.matrix(self.src, "fc.weight", 32, 7, draft=True, part=j)
            self.assertEqual(self.data(), self.fc[:, j].tobytes())

    def test_native_precision_and_rotation(self):
        order = np.arange(256).reshape(2, 64, 2).transpose(0, 2, 1).reshape(-1)
        for key, ty, tid, raw in (("nv", "NVFP4", 40, self.nv), ("bf", "BF16", 30, self.b)):
            index = len(self.plan.items)
            self.plan.matrix(self.src, key, 256, 256, rotary=True)
            self.assertEqual(self.plan.items[index][1:4], (ty, tid, [256, 256]))
            self.assertEqual(self.data(index), raw[order].tobytes())
            if tid == 40:
                self.assertEqual(self.plan.items[-1][0], "nv.scale")
                self.assertEqual(self.data(), np.float32(.125).tobytes())
        self.plan.matrix(self.src, "bf", 256, 256, draft=True)
        self.assertEqual(self.data(), self.b.tobytes())

    def test_mixed_text_blocks(self):
        # Unsloth varies the quantizer by matrix. Exercise all the text block sizes in one file.
        formats = (6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 42)
        w = GGUFWriter()
        w.add("general.architecture", "muse-glimmer")
        expected = {}
        for tid in formats:
            ty = GGML_TYPES[tid]
            block, size = BLOCK_GEOMETRY[ty]
            expected[ty] = np.arange(256 * 3 // block * size, dtype=np.uint8).tobytes()
            w.add_raw(ty, [256, 3], ty, expected[ty])
        path = self.file.with_name("mixed.gguf")
        with patch.dict(TYPE_IDS, {GGML_TYPES[t]: t for t in formats}):
            w.write(path)
        src = mg.Source(path, "muse-glimmer")
        for ty, raw in expected.items():
            with self.subTest(ty=ty):
                self.plan.matrix(src, ty, 256, 3)
                self.assertEqual(self.data(), raw)

    def test_norm_is_already_folded(self):
        self.plan.norm(self.src, "norm", 32)
        self.assertEqual(self.data(), self.norm.tobytes())

    def test_build_writes_the_pack(self):
        # The whole route to a file: the plan's tensors, through the writer it shares with the checkpoint converter.
        import tokenizer
        from convert_job import Job
        out = self.file.with_name("tiny.basalt")
        a = types.SimpleNamespace(gguf=[self.file], drafter=None, mmproj=None, verify=None, out=out, name="tiny",
                                  force=False)

        def plan(src, name):
            self.plan.sources, self.plan.kv = [src], {"general.name": name}
            self.plan.matrix(src, "q", 256, 256)
            self.plan.norm(src, "norm", 32)
            return self.plan

        def files(kv, to):
            (to / "tokenizer").mkdir()
            (to / "tokenizer" / "kv.json").write_text(json.dumps(kv))

        def die(message):
            raise AssertionError(message)

        with patch.object(mg, "Plan", plan), patch.object(tokenizer, "extract_metadata", files):
            mg.build(a, Job, lambda path: "0", die)
        m = mg.ModelFile(out)
        meta = json.loads(m.read("meta"))
        self.assertEqual((meta["arch"], set(meta["tensors"])), ("museglimmer", {"q", "norm"}))
        self.assertEqual(meta["gguf_kv"], {"general.name": "tiny"})
        self.assertEqual(json.loads(m.read("tokenizer/kv.json")), {"general.name": "tiny"})
        data = m.read("gguf")
        for name, raw in (("q", self.q.tobytes()), ("norm", self.norm.tobytes())):
            t = meta["tensors"][name]
            entry = next(i for i in self.plan.items if i[0] == name)
            self.assertEqual((t["type"], t["type_id"], t["shape"], t["bytes"], t["how"]),
                             (entry[1], entry[2], [int(x) for x in entry[3]], entry[4], entry[6]))
            self.assertEqual(bytes(data[t["offset"]:t["offset"] + t["bytes"]]), raw)

    def test_reject_wrong_shape_type_and_truncation(self):
        del self.src.ts["nv.scale"]
        with self.assertRaises(mg.S.ConvertError):
            self.plan.matrix(self.src, "nv", 256, 256)
        with self.assertRaises(mg.S.ConvertError):
            self.plan.matrix(self.src, "q", 256, 128)
        with self.assertRaises(mg.S.ConvertError):
            self.plan.matrix(self.src, "q", 256, 256, draft=True)
        with self.file.open("rb+") as f:
            f.truncate(self.src.start+32)
        with self.assertRaises(mg.S.ConvertError):
            mg.Source(self.file, "muse-glimmer")
