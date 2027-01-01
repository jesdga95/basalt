import errno
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

from export_ple import ConvertError, export, read_safetensors_header


class ExportPleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "checkpoint"
        self.src.mkdir()
        self.dest = self.src.parent / "ple.safetensors"

    def shard(self, file, index, raw, width=2, dtype="BF16", layer=1):
        name = f"layers.{layer}.ple.ngram_embedding.shard_{index}.weight"
        header = {"__metadata__": {"format": "pt"},
                  "other": dict(dtype="F32", shape=[1], data_offsets=[0, 4]),
                  name: dict(dtype=dtype, shape=[1, width], data_offsets=[4, 4 + len(raw)])}
        self.write_file(file, header, bytes(4) + raw)

    def write_file(self, file, header, payload):
        data = json.dumps(header).encode()
        data += b" " * (-len(data) % 8)
        (self.src / file).write_bytes(struct.pack("<Q", len(data)) + data + payload)

    def test_numeric_order_and_payload(self):
        for i in range(12):
            self.shard(f"{11-i:02}.safetensors", i, bytes([i]) * 4)
        expected = b"".join(bytes([i]) * 4 for i in range(12))
        self.assertEqual(export(self.src, self.dest), hashlib.sha256(expected).hexdigest())
        header, base = read_safetensors_header(self.dest)
        self.assertEqual(len(header), 12)
        self.assertNotIn("__metadata__", header)
        self.assertEqual(self.dest.read_bytes()[base:], expected)
        self.assertEqual([v["data_offsets"] for v in header.values()], [[4*i, 4*i+4] for i in range(12)])
        with self.assertRaises(ConvertError):
            export(self.src, self.dest)

    def test_failed_publish_keeps_the_finished_table(self):
        self.shard("a.safetensors", 0, bytes(4))
        failure = OSError(errno.EIO, "disk error")
        with mock.patch.multiple(os, link=mock.Mock(side_effect=failure), rename=mock.Mock(side_effect=failure),
                                 replace=mock.Mock(side_effect=failure)):
            with self.assertRaisesRegex(SystemExit, "disk error"):
                export(self.src, self.dest)
        self.assertFalse(self.dest.exists())
        kept, = (p for p in self.dest.parent.iterdir() if p != self.src)
        self.assertEqual(read_safetensors_header(kept)[0]["layers.1.ple.ngram_embedding.shard_0.weight"]["shape"], [1, 2])

    def test_failed_write_leaves_no_partial_table(self):
        self.shard("a.safetensors", 0, bytes(4))
        with mock.patch("export_ple.write_table", side_effect=OSError(errno.ENOSPC, "disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                export(self.src, self.dest)
        self.assertEqual(list(self.dest.parent.iterdir()), [self.src])

    def test_missing_weight_map(self):
        self.shard("a.safetensors", 0, bytes(4))
        (self.src / "model.safetensors.index.json").write_text("{}")
        with self.assertRaisesRegex(ConvertError, "weight_map"):
            export(self.src, self.dest)
        self.assertFalse(self.dest.exists())

    def test_missing_shape(self):
        tensor = dict(dtype="BF16", data_offsets=[0, 4])
        self.write_file("a.safetensors", {"ngram_embedding.shard_0.weight": tensor}, bytes(4))
        with self.assertRaisesRegex(ConvertError, "shape"):
            export(self.src, self.dest)
        self.assertFalse(self.dest.exists())

    def test_malformed_data_offsets(self):
        for offsets in (None, [0], ["0", "4"], [0.0, 4.0], [False, 4]):
            with self.subTest(offsets=offsets):
                tensor = dict(dtype="BF16", shape=[1, 2])
                if offsets is not None:
                    tensor["data_offsets"] = offsets
                self.write_file("a.safetensors", {"ngram_embedding.shard_0.weight": tensor}, bytes(4))
                with self.assertRaisesRegex(ConvertError, "data offsets"):
                    export(self.src, self.dest)
                self.assertFalse(self.dest.exists())

    def test_unsharded_table(self):
        tensor = dict(dtype="BF16", shape=[1, 2], data_offsets=[0, 4])
        self.write_file("a.safetensors", {"ngram_embedding.weight": tensor}, bytes(4))
        with self.assertRaisesRegex(ConvertError, "unsharded"):
            export(self.src, self.dest)
        self.assertFalse(self.dest.exists())

    def test_missing_last_shard(self):
        self.shard("a.safetensors", 0, bytes(4))
        weights = {f"layers.1.ple.ngram_embedding.shard_{i}.weight": f"{letter}.safetensors"
                   for i, letter in enumerate("ab")}
        (self.src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
        with self.assertRaises(ConvertError):
            export(self.src, self.dest)
        self.assertFalse(self.dest.exists())

    def test_refuse_ambiguous_or_invalid_shards(self):
        self.shard("a.safetensors", 0, bytes(4))
        for index, raw, kwargs in [(0, 4, {}), (2, 4, {}), (1, 6, dict(width=3)),
                                   (1, 4, dict(dtype="F16")), (1, 4, dict(layer=2)), (1, 2, {})]:
            with self.subTest(index=index, kwargs=kwargs, raw=raw):
                self.shard("b.safetensors", index, bytes(raw), **kwargs)
                with self.assertRaises(ConvertError):
                    export(self.src, self.dest)
                self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
