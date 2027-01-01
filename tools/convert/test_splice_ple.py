"""Raw PLE swaps: the donor contributes only its encoded table."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert  # noqa: E402
from gguf_writer import GGUFWriter, TYPE_IDS  # noqa: E402
from model_file import ModelFile, ModelWriter, TENSOR_ALIGN, resplit  # noqa: E402

TABLE = "per_layer_token_embd.weight"
MULT = "qwen4exp.ple.layer_multipliers"
ROWS = 64


def table(width, quant):
    block = {"IQ4_NL": 18, "Q8_0": 34}[quant]
    return bytes(i % 251 for i in range(block * width // 32 * ROWS))


def pack(path, width, quant, overrides=None, *, meta_overrides=None):
    kv = {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 16 * width,
          "qwen4exp.embedding_length_per_layer_input": width, "qwen4exp.ple.layers": [1],
          "qwen4exp.ple.ngram_size": 3, "qwen4exp.ple.heads_per_ngram": 8, MULT: [7, 11, 13],
          "qwen4exp.ple.head_offsets": [3 * i for i in range(16)], "qwen4exp.ple.head_vocab_sizes": [3] * 16,
          "qwen4exp.ple.eos_token_id": 1, "tokenizer.ggml.tokens": ["a", "b"]}
    kv.update(overrides or {})
    parts = [("token_embd.weight", "F32", [2], quant.encode().ljust(8)),
             (TABLE, quant, [width, ROWS], table(width, quant)),
             ("output_norm.weight", "F32", [1], b"tail")]
    writer = ModelWriter(str(path))
    writer.add_bytes("experts", path.name.encode())
    offsets = writer.add_parts("gguf", [p[3] for p in parts])
    tensors = {n: {"type": q, "type_id": TYPE_IDS[q], "shape": shape, "bytes": len(data), "offset": off}
               for (n, q, shape, data), off in zip(parts, offsets)}
    writer.add_bytes("vision/mmproj", quant.encode())
    meta = {"name": path.stem, "version": 2, "format": "basalt", "gguf_kv": kv, "tensors": tensors,
            "sources": [], "conversions": {"compat_bf16": False, "tensors": []}}
    meta.update(meta_overrides or {})
    writer.add_bytes("meta", json.dumps(meta).encode())
    writer.close()
    return path


class SplicePleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = pack(self.root / "base.basalt", 128, "IQ4_NL")
        self.out = self.root / "out.basalt"

    def splice(self, donor, *args, out=None):
        argv = ["convert.py", "--splice", self.base, "--ple", donor, "--out", out or self.out, *args]
        log = io.StringIO()
        with patch.object(sys, "argv", list(map(str, argv))), patch.object(convert, "_PART_CUT", None), \
                patch.object(ModelWriter, "section_limit", None), redirect_stdout(log), redirect_stderr(log):
            convert.main()
        return log.getvalue()

    def refused(self, donor, *args, out=None):
        with self.assertRaises(SystemExit) as exc:
            self.splice(donor, *args, out=out)
        self.assertNotEqual(exc.exception.code, 0)
        self.assertFalse(self.out.exists())

    def check_swap(self, donor, width):
        base = ModelFile(str(self.base))
        self.splice(donor)
        new = ModelFile(str(self.out))
        self.assertEqual(base.names(), new.names())
        for name in base.names():
            self.assertTrue(base.verify(name) and new.verify(name), name)
            if name not in ("gguf", "meta"):
                self.assertEqual(base.read(name), new.read(name), name)
        old, meta = (json.loads(p.read("meta")) for p in (base, new))
        for key in ("name", "gguf_kv"):
            self.assertEqual(old[key], meta[key])
        self.assertEqual(set(old["tensors"]), set(meta["tensors"]))
        self.assertEqual([r["dst_type"] for r in meta["conversions"]["tensors"] if r["name"] == TABLE], ["Q8_0"])
        before, after = base.read("gguf"), new.read("gguf")
        for name, t in meta["tensors"].items():
            b = old["tensors"][name]
            self.assertEqual(t["offset"] % TENSOR_ALIGN, 0)
            self.assertEqual(t["shape"], b["shape"])
            data = after[t["offset"]:t["offset"] + t["bytes"]]
            if name == TABLE:
                self.assertEqual((t["type"], t["type_id"]), ("Q8_0", 8))
                self.assertEqual(data, table(width, "Q8_0"))
            else:
                self.assertEqual(data, before[b["offset"]:b["offset"] + b["bytes"]])
        tail = "output_norm.weight"
        self.assertGreater(meta["tensors"][tail]["offset"], old["tensors"][tail]["offset"])

    def test_standalone_gguf_and_dry_run(self):
        g = GGUFWriter()
        g.add_raw(TABLE, [128, ROWS], "Q8_0", table(128, "Q8_0"))
        donor = g.write(self.root / "ple.gguf")
        log = self.splice(donor, "--dry-run")
        self.assertIn("IQ4_NL", log)
        self.assertIn("Q8_0", log)
        self.assertFalse(self.out.exists())
        self.check_swap(donor, 128)

    def test_pack(self):
        self.check_swap(pack(self.root / "donor.basalt", 128, "Q8_0"), 128)

    def test_table_in_later_part(self):
        self.base = pack(self.root / "flash.basalt", 160, "IQ4_NL")
        self.base = Path(resplit(str(self.base), str(self.root), 3 << 20)[0])
        donor = pack(self.root / "donor.basalt", 160, "Q8_0")
        first = resplit(str(donor), str(self.root), 3 << 20)[0]
        part = ModelFile(first).at("gguf")[0]
        self.assertNotEqual(first, part)
        self.refused(first, "--force", out=part)
        self.refused(first, "--force", out=ModelFile(str(self.base)).at("gguf")[0])
        self.check_swap(first, 160)

    def test_base_conversion_records(self):
        donor = pack(self.root / "donor.basalt", 128, "Q8_0")
        for conversions in (None, [], {"tensors": None}, {"tensors": {}}, {"tensors": [None]},
                            {"tensors": [{"name": TABLE}] * 2}):
            with self.subTest(conversions=conversions):
                pack(self.base, 128, "IQ4_NL", meta_overrides={"conversions": conversions})
                for flags in (("--dry-run",), ()):
                    with self.assertRaisesRegex(SystemExit, r"meta\.conversions"):
                        self.splice(donor, *flags)
                    self.assertFalse(self.out.exists())
        pack(self.base, 128, "IQ4_NL", meta_overrides={"conversions": {}})
        self.splice(donor, "--dry-run")
        self.check_swap(donor, 128)

    def test_incompatible_table(self):
        for width, kv in [(160, {}), (128, {MULT: [7, 11, 17]}), (128, {"tokenizer.ggml.tokens": ["b", "a"]}),
                          (128, {"general.architecture": "deepseek41"})]:
            with self.subTest(width=width, kv=kv):
                self.refused(pack(self.root / "donor.basalt", width, "Q8_0", kv))

    def test_truncated_gguf(self):
        g = GGUFWriter()
        g.add_raw(TABLE, [128, ROWS], "Q8_0", table(128, "Q8_0")[:-64])
        self.refused(g.write(self.root / "short.gguf"))

    def test_corrupt_pack_table(self):
        path = pack(self.root / "broken.basalt", 128, "Q8_0")
        m = ModelFile(str(path))
        with path.open("r+b") as f:
            f.seek(m.section("gguf")[0] + json.loads(m.read("meta"))["tensors"][TABLE]["offset"])
            f.write(b"!")
        self.refused(path)

    def test_inputs_and_other_modes(self):
        donor = pack(self.root / "donor.basalt", 128, "Q8_0")
        for path in (self.base, donor):
            before = path.read_bytes()
            self.refused(donor, "--force", out=path)
            self.assertEqual(path.read_bytes(), before)
        for extra in [("--one-copy",), ("--ple-q", "q8_0"), ("--checkpoint", self.root)]:
            with self.subTest(extra=extra):
                self.refused(donor, *extra)


if __name__ == "__main__":
    unittest.main()
