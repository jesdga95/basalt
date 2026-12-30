"""The native worker must not start for an unsupported model or pack."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.native_amd import load_native
from serve.native_model import MODEL, native_metadata
from tools.gguf_writer import GGUFWriter
from tools.test_model_registry import registry_entries


class NativeAdmission(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "model.gguf"
        self.writer = GGUFWriter()
        self.writer.add("general.architecture", "qwen4exp")
        self.writer.add("qwen4exp.block_count", 41)
        self.writer.add("qwen4exp.nextn_predict_layers", 1)
        self.writer.add("qwen4exp.embedding_length", 2048)
        self.writer.add("qwen4exp.expert_count", 256)
        self.writer.add("qwen4exp.expert_used_count", 8)

    def refused(self, path, reason):
        with patch("serve.native_amd.NativeEngine") as engine:
            with self.assertRaisesRegex(ValueError, reason):
                load_native("unused", path)
            engine.assert_not_called()

    def test_registered_shapes(self):
        entries = registry_entries()
        self.assertEqual(len(entries), 15)
        for model, arch, prefix, layers, width, experts, _ in entries:
            with self.subTest(model=model):
                g = GGUFWriter()
                g.add("general.architecture", arch)
                g.add(prefix + ".block_count", int(layers))
                g.add(prefix + ".embedding_length", int(width))
                if int(experts):
                    g.add(prefix + ".expert_count", int(experts))
                    g.add(prefix + ".expert_used_count", 8)
                # The supported shape reaches tensor validation even without a drafter.
                expected = "missing native tensor" if model == MODEL else (
                    "40 base layers" if arch == "qwen4exp" else "unsupported native AMD architecture")
                self.refused(g.write(self.path), expected)

    def test_draft_layer_is_excluded(self):
        self.refused(self.writer.write(self.path), "missing native tensor")
        for key, value in (("nextn_predict_layers", -1), ("nextn_predict_layers", 2),
                           ("embedding_length", 2560), ("expert_count", 512), ("expert_used_count", 4),
                           ("context_length", 1024)):
            with self.subTest(key=key, value=value):
                previous = self.writer.metadata.copy()
                self.writer.add("qwen4exp." + key, value)
                self.refused(self.writer.write(self.path), "requires")
                self.writer.metadata = previous

    def test_wrong_container_and_damaged_headers(self):
        self.path.write_bytes(b"BASALTMF")
        self.refused(self.path, "Basalt packs")
        self.path.write_bytes(b"GGUF")
        self.refused(self.path, "invalid GGUF header")
        self.writer.add_raw("token_embd.weight", [32, 1], "Q8_0", b"x")
        self.refused(self.writer.write(self.path), "truncated GGUF tensor")

    def test_other_encodings_and_wrong_shape(self):
        for encoding in ("NVFP4", "MXFP8", "Q4_K", "F16", "Q8_0"):
            with self.subTest(encoding=encoding):
                self.writer.tensors.clear()
                self.writer.add_raw("token_embd.weight", [256, 1], encoding, bytes(512))
                self.refused(self.writer.write(self.path), f"unsupported native tensor .*{encoding}")

    def test_shard_identity(self):
        self.writer.add("split.count", 2)
        self.writer.add("split.no", 0)
        first = self.writer.write(self.root / "model-00001-of-00002.gguf")
        with self.assertRaises(FileNotFoundError):
            native_metadata(first)
        second = self.writer.write(self.root / "model-00002-of-00002.gguf")
        self.refused(first, "inconsistent GGUF split metadata")
        self.refused(second, "first GGUF shard")
        self.writer.add("split.no", 1)
        self.writer.write(second)
        self.refused(first, "missing native tensor")
        self.writer.add_raw("repeat", [1], "F32", bytes(4))
        self.writer.write(second)
        self.writer.add("split.no", 0)
        self.refused(self.writer.write(first), "duplicate GGUF tensor")
