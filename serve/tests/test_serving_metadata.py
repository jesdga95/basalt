"""Server settings survive omitting duplicate tokenizer arrays."""
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from serve.engine.modelfile import TOKENIZER_SECTIONS
from serve.pack_meta import serving_metadata

MODULE = "_basalt_compact_bpe"
DUPLICATES = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type")


def example():
    return {"name": "Qwen4", "extra": {"revision": 4, "value": "hi\\n"},
            "gguf_kv": {"general.architecture": "qwen4exp", "tokenizer.ggml.pre": "qwen4",
                        "general.sampling.temp": 0.949999988079071, "other": ["x", "y"],
                        "tokenizer.ggml.tokens": ["ab", "c"], "tokenizer.ggml.merges": ["a b"],
                        "tokenizer.ggml.token_type": [1, 1]}}


def pack(data):
    return SimpleNamespace(read=lambda name: data, sections={"tokenizer/" + k: True for k in TOKENIZER_SECTIONS})


class Metadata(unittest.TestCase):
    def test_reference_path(self):
        meta = example()
        meta["name"] = "z" * (1 << 20)
        obj = pack(json.dumps(meta).encode())
        with patch.dict(sys.modules, {MODULE: None}):
            self.assertEqual(serving_metadata(obj), meta)
        with patch.dict(sys.modules, {MODULE: SimpleNamespace(API_VERSION=4)}):
            self.assertEqual(serving_metadata(obj), meta)
        obj.sections.clear()
        self.assertEqual(serving_metadata(obj), meta)
        with self.assertRaises(json.JSONDecodeError):
            serving_metadata(pack(b" " * (1 << 20) + b"{"))

    def test_incompatible_module_keeps_all_fields(self):
        def incompatible(raw):
            raise AssertionError("an incompatible metadata reader was called")

        data = pack(b" " * (1 << 20) + json.dumps(example()).encode())
        for version in (None, 3, 5):
            module = SimpleNamespace(serving_meta=incompatible)
            if version is not None:
                module.API_VERSION = version
            with self.subTest(version=version), patch.dict(sys.modules, {MODULE: module}):
                self.assertEqual(serving_metadata(data), example())

    def test_selective(self):
        try:
            from _basalt_compact_bpe import serving_meta
        except ImportError:
            self.skipTest("build the metadata extension")
        meta = example()
        data = json.dumps(meta, ensure_ascii=False).encode()
        expected = example()
        for key in DUPLICATES:
            del expected["gguf_kv"][key]
        self.assertEqual(json.loads(serving_meta(data)), expected)
        self.assertEqual(serving_metadata(pack(b" " * (1 << 20) + data)), expected)
        for key in DUPLICATES:
            partial = example()
            del partial["gguf_kv"][key]
            self.assertIsNone(serving_meta(json.dumps(partial).encode()))
        meta["gguf_kv"]["tokenizer.ggml.pre"] = "qwen35"
        self.assertIsNone(serving_meta(json.dumps(meta).encode()))
        for raw in [data[:-1], data + b"x", b"[]", b"{}", b"\xff", b"null"]:
            self.assertIsNone(serving_meta(raw))
