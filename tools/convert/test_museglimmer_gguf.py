"""Check GGUF conversion and verification without loading a model or requiring CUDA."""
import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import museglimmer_gguf as mg  # noqa: E402
from model_file import ModelWriter  # noqa: E402


class NativeLayouts(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = pathlib.Path(self.directory.name) / "blocks"

    def part(self, array):
        self.path.write_bytes(b"prefix" + array.tobytes())
        return self.path, 6, array.nbytes

    def test_rotary(self):
        x = np.random.default_rng(17).integers(256, size=(2, 128, 110), dtype=np.uint8)
        p = self.part(x)
        expected = np.concatenate([x[:, ::2], x[:, 1::2]], axis=1)
        self.assertEqual(mg.split_half_rows(p, 256), expected.tobytes())
        with self.assertRaises(ValueError):
            mg.split_half_rows(p, 127)

    def test_features(self):
        x = np.random.default_rng(17).integers(256, size=(256, 5, 144), dtype=np.uint8)
        p = self.part(x)
        result = [b"".join(part.chunks) for part in mg.feature_blocks(p, 256)]
        self.assertEqual(result, [x[:, i, :].tobytes() for i in range(5)])
        with self.assertRaises(ValueError):
            list(mg.feature_blocks(p, 512))

    def test_tensor_types_and_shapes(self):
        def tensor(name, typ, *shape):
            return SimpleNamespace(name=name, type_id=typ, shape=shape)

        head = tensor("output.weight", 14, 6656, 202048)
        for tensors, draft, msg in [
            ([head], False, "missing tensor"),
            ([head, head], False, "duplicate tensor"),
            ([tensor("output.weight", 21, 6656, 202048)], False, "unexpected"),
            ([tensor("fc.weight", 12, 6656, 33280)], True, "unexpected"),
            ([tensor("fc.weight", 21, 33280, 6656)], True, "unexpected"),
        ]:
            with self.subTest(tensors=tensors), self.assertRaisesRegex(ValueError, msg):
                mg.check_tensors(SimpleNamespace(tensors=tensors), draft)

    def test_mixed_layers(self):
        h, f, vocab = 6656, 19968, 202048
        table = {}

        def add(name, typ, *shape):
            table[name] = SimpleNamespace(name=name, type_id=typ, shape=shape)

        add("output_norm.weight", 0, h)
        add("token_embd.weight", 12, h, vocab)
        add("output.weight", 12, h, vocab)
        for i in range(52):
            b = f"blk.{i}."
            for norm in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
                add(b + norm + ".weight", 0, h)
            for proj, width in (("q", 4096), ("k", 256), ("v", 256)):
                add(b + "attn_" + proj + ".weight", (12, 13)[i % 2], h, width)
            for proj in ("q", "k"):
                add(b + "attn_" + proj + "_norm.weight", 0, 128)
            add(b + "attn_gate.weight", (18, 21)[i % 2], h, 4096)
            add(b + "attn_output.weight", (12, 13, 21)[i % 3], 4096, h)
            for proj in ("gate", "up"):
                add(b + "ffn_" + proj + ".weight", (22, 21, 18, 12)[i % 4], h, f)
            add(b + "ffn_down.weight", (21, 12)[i % 2], f, h)
        src = SimpleNamespace(tensors=list(table.values()))
        mg.check_tensors(src)
        for name, typ in (("blk.51.ffn_down.weight", 22), ("blk.33.attn_q.weight", 14),
                          ("blk.0.ffn_gate.weight", 30), ("token_embd.weight", 23)):
            t = table[name]
            old, t.type_id = t.type_id, typ
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                mg.check_tensors(src)
            t.type_id = old

    def test_drafter_shapes_drop_only_padding(self):
        h, f, vocab = 6656, 19968, 202048
        entries = {"fc.weight": (12, 5 * h, h), "output_norm.weight": (0, h),
                   "enc.output_norm.weight": (0, h), "selector_hidden.weight": (30, h, 256),
                   "selector_predecessor.weight": (30, 256, vocab), "selector_successor.weight": (30, 256, vocab)}
        layer = {"attn_q.weight": (12, h, 4096), "attn_k.weight": (12, h, 1024),
                 "attn_v.weight": (12, h, 1024), "attn_output.weight": (12, 4096, h),
                 "ffn_gate.weight": (12, h, f), "ffn_up.weight": (12, h, f), "ffn_down.weight": (12, f, h),
                 "attn_norm.weight": (0, h), "ffn_norm.weight": (0, h),
                 "attn_q_norm.weight": (0, 128), "attn_k_norm.weight": (0, 128)}
        for path in ("attn", "ffn"):
            layer[f"{path}_conv_base"] = (0, h, 2, 2)
            layer[f"{path}_conv_proj.weight"] = (30, h, h // 4)
        for i in range(5):
            entries.update({f"blk.{i}.{name}": spec for name, spec in layer.items()})
        tensors = {name: SimpleNamespace(name=name, type_id=spec[0], shape=spec[1:] + (1,) * (5 - len(spec)))
                   for name, spec in entries.items()}
        draft = SimpleNamespace(tensors=list(tensors.values()))
        self.assertEqual(mg.check_tensors(draft, draft=True), {name: list(spec[1:]) for name, spec in entries.items()})
        tensors["selector_hidden.weight"].shape = (h, 256, 1, 2)
        with self.assertRaisesRegex(ValueError, "selector_hidden.weight"):
            mg.check_tensors(draft, draft=True)

    def test_verify(self):
        path = str(self.path.with_suffix(".basalt"))
        part = self.part(np.arange(8, dtype=np.uint8))
        writer = ModelWriter(path)
        writer.add_parts("gguf", [part])
        meta = {"name": "test", "arch": "museglimmer", "gguf_kv": {"general.name": "test"},
                "tensors": {"x": {"offset": 0, "bytes": 8}}}
        writer.add_bytes("meta", json.dumps(meta).encode())
        writer.close()

        def verify():
            mg.verify(path, {"x": {"bytes": 8}}, [part], {}, [])

        verify()
        self.part(np.zeros(8, dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "tensor mismatch"):
            verify()
        start, _ = mg.ModelFile(path, one_file=True).section("gguf")
        with open(path, "r+b") as f:
            f.seek(start)
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verify()


if __name__ == "__main__":
    unittest.main()
