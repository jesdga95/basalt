"""A tiny synthetic deepseek41 GGUF converted end to end: sections, meta, expert layout and the Engram section."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import convert_splice  # noqa: E402
import model_file  # noqa: E402
import verify_pack  # noqa: E402
from deepseek41_dspark import check_dspark, check_dspark_tensors  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import SECTION_ALIGN, ModelFile, resplit  # noqa: E402

N_EXPERT, N_LAYERS, ROWS = 4, 2, 5
# Leave room for gguf and engram at separate aligned offsets in one part.
SPLIT_GB = str(4 * SECTION_ALIGN / 1e9)
TOKENS = ["a", "b", "c", "d"]
CHAT_TEMPLATE = "{{ messages }}"
BLOCK = {"IQ1_S": 50, "IQ2_XXS": 66, "Q6_K": 210, "IQ4_NL": 18, "Q5_K": 176, "MXFP4": 17, "F8_E4M3_RAW": 33}
# the Engram types the engine reads: the values in a block, the bytes of a row of 256 values the pack records for each,
# and the ggml type. F8_E4M3_RAW is type 43 as the standalone MXFP8 table stores it (a scale, then 32 codes).
ENGRAM_BLOCK_VALUES = {"IQ4_NL": 32, "Q5_K": 256, "Q6_K": 256, "MXFP4": 32, "F8_E4M3_RAW": 32}
ENGRAM_ROW_BYTES = {"IQ4_NL": 144, "Q5_K": 176, "Q6_K": 210, "MXFP4": 136, "F8_E4M3_RAW": 264}
GGML_TYPE = {"IQ4_NL": 20, "Q5_K": 13, "Q6_K": 14, "MXFP4": 39, "F8_E4M3_RAW": 43}
GU = ["IQ1_S", "IQ2_XXS"]          # gate/up type per layer
DOWN = ["IQ2_XXS", "IQ1_S"]        # down type per layer


class DeepSeek41Test(unittest.TestCase):
    engram_type = "IQ4_NL"     # the Engram table type setUp writes

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.gguf = self.write_model(self.t / "ds-00001-of-00001.gguf", self.engram_type)
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            (d / "tokenizer.json").write_bytes(b"{}")
            return sorted(d.iterdir())
        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def write_model(self, path, table_type="IQ4_NL"):
        """A tiny deepseek41 GGUF whose Engram table is `table_type`; every raw tensor lands in self.raw."""
        rng = np.random.default_rng(3)
        g = GGUFWriter()
        P = "deepseek41."
        g.add("general.architecture", "deepseek41")
        g.add("general.name", "Tiny-DS")
        g.add("general.version", "1017")
        g.add("general.quantized_by", "Someone")
        g.add(P + "block_count", N_LAYERS, "u32")
        g.add(P + "embedding_length", 256, "u32")
        g.add(P + "expert_count", N_EXPERT, "u32")
        g.add(P + "expert_used_count", 2, "u32")
        g.add(P + "embedding_length_per_layer_input", 256, "u32")
        g.add(P + "ple.layer_multipliers", [7, 11], "array:u64")
        g.add(P + "ple.head_offsets", [0, 2], "array:u64")
        g.add(P + "ple.head_vocab_sizes", [2, 3], "array:u64")
        g.add(P + "engram.vocab_size", 16, "u32")
        g.add(P + "engram.token_map", [0, 1, 2, 3], "array:u32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        g.add("tokenizer.chat_template", CHAT_TEMPLATE)
        self.raw = {}

        def raw(name, shape, ty, n_blocks):
            data = rng.bytes(BLOCK[ty] * n_blocks)
            self.raw[name] = data
            g.add_raw(name, shape, ty, data)

        raw("token_embd.weight", [256, 3], "Q6_K", 3)
        raw("per_layer_token_embd.weight", [256, ROWS], table_type, ROWS * 256 // ENGRAM_BLOCK_VALUES[table_type])
        for l in range(N_LAYERS):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", rng.standard_normal((8, N_EXPERT)))
            g.add_f32(f"blk.{l}.attn_norm.weight", rng.standard_normal(8))
            raw(f"blk.{l}.attn_q_a.weight", [256, 2], "Q6_K", 2)
            for role, ty in (("gate", GU[l]), ("up", GU[l]), ("down", DOWN[l])):
                raw(f"blk.{l}.ffn_{role}_exps.weight", [256, 2, N_EXPERT], ty, 2 * N_EXPERT)
        return g.write(path)

    def args(self, **kw):
        d = dict(gguf=[str(self.gguf)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, profile=None, profile_from=None, hc8=None, name="Tiny", compat_bf16=False,
                 no_vision=False, force=False, sections_from=None)
        d.update(kw)
        return type("A", (), d)()

    def test_sections_and_meta(self):
        convert.convert(self.args())
        m = ModelFile(str(self.t / "out.basalt"))
        self.assertEqual(set(m.names()), {"tokenizer/tokenizer.json", "dense", "dense.index", "experts",
                                          "experts.layout", "gguf", "engram", "meta"})
        for n in m.names():
            self.assertTrue(m.verify(n), n)
            self.assertEqual(m.section(n)[0] % SECTION_ALIGN, 0, n)
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["arch"], "deepseek41")
        self.assertEqual(meta["license"]["name"], "MIT")
        self.assertEqual(meta["geometry"]["expert_count"], N_EXPERT)
        self.assertIsNone(meta["vision"])
        self.assertIsNone(meta["mtp"])
        e = meta["engram"]
        rb = ENGRAM_ROW_BYTES[self.engram_type]
        self.assertEqual((e["rows"], e["row_values"], e["row_bytes"], e["bytes"]), (ROWS, 256, rb, ROWS * rb))
        self.assertEqual((e["type"], e["type_id"]), (self.engram_type, GGML_TYPE[self.engram_type]))
        self.assertEqual(e["ple.layer_multipliers"], [7, 11])
        self.assertEqual(e["ple.head_vocab_sizes"], [2, 3])

    def test_engram_section_is_the_table(self):
        convert.convert(self.args())
        m = ModelFile(str(self.t / "out.basalt"))
        self.assertEqual(m.read("engram"), self.raw["per_layer_token_embd.weight"])
        meta = json.loads(m.read("meta"))
        t = meta["tensors"]["per_layer_token_embd.weight"]
        self.assertEqual((t["section"], t["offset"], t["type"], t["shape"]),
                         ("engram", 0, self.engram_type, [256, ROWS]))
        self.assertEqual(t["bytes"], ROWS * ENGRAM_ROW_BYTES[self.engram_type])

    def test_every_engram_row_type_converts_as_published(self):
        for ty, rb in ENGRAM_ROW_BYTES.items():
            with self.subTest(type=ty):
                gguf = self.write_model(self.t / f"tbl-{ty}-00001-of-00001.gguf", ty)
                out = self.t / f"out-{ty}.basalt"
                convert.convert(self.args(gguf=[str(gguf)], out=str(out)))
                m = ModelFile(str(out))
                table = self.raw["per_layer_token_embd.weight"]
                self.assertEqual(len(table), ROWS * rb)          # one super-block, or eight 17-, 18- or 33-byte blocks
                self.assertEqual(m.read("engram"), table)        # byte for byte, requantized by no one
                e = json.loads(m.read("meta"))["engram"]
                self.assertEqual((e["type"], e["type_id"], e["row_values"], e["row_bytes"], e["bytes"]),
                                 (ty, GGML_TYPE[ty], 256, rb, ROWS * rb))

    def test_verify_compares_the_engram_table_of_every_row_type(self):
        """--verify hashes each tensor against its source: the table at its own byte count, not its GGUF geometry's."""

        def tokenizer_files(first, out_dir):     # what --verify reads next to tokenizer.json
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            (d / "tokenizer.json").write_bytes(b"{}")
            (d / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(TOKENS)}))
            (d / "merges.txt").write_text("")
            (d / "token_type.json").write_text("{}")
            (d / "chat_template.jinja").write_text(CHAT_TEMPLATE)
            return sorted(d.iterdir())

        orig, convert.export_tokenizer = convert.export_tokenizer, tokenizer_files
        try:
            for ty in ENGRAM_ROW_BYTES:
                with self.subTest(type=ty):
                    gguf = self.write_model(self.t / f"v-{ty}-00001-of-00001.gguf", ty)
                    out = self.t / f"v-{ty}.basalt"
                    convert.convert(self.args(gguf=[str(gguf)], out=str(out)))
                    self.assertTrue(verify_pack.verify(str(out), str(gguf)), ty)
        finally:
            convert.export_tokenizer = orig

    def test_an_engram_type_the_engine_cannot_read_is_refused(self):
        # Q4_K is 144 bytes a 256-value block: the shard holds whole blocks, so the table's type is what refuses it
        g = GGUFWriter()
        g.add("general.architecture", "deepseek41")
        g.add_raw("per_layer_token_embd.weight", [256, ROWS], "Q4_K", bytes(ROWS * 144))
        p = g.write(self.t / "q4k-00001-of-00001.gguf")
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(p)]))
        self.assertIn("IQ4_NL, Q5_K, Q6_K, MXFP4 or MXFP8", str(cm.exception))

    def test_bad_dense_tensor_type_is_refused_by_convert(self):
        for name, ty, want in (
            ("blk.0.hc_attn_fn.weight", "Q8_0", "F32"),
            ("blk.0.attn_compressor_kv.weight", "Q8_0", "BF16"),
        ):
            for dry in (False, True):
                with self.subTest(name=name, dry_run=dry):
                    g = GGUFWriter()
                    g.add("general.architecture", "deepseek41")
                    g.add_raw("per_layer_token_embd.weight", [256, ROWS], "IQ4_NL", bytes(ROWS * 144))
                    g.add_raw(name, [32, 2], ty, bytes(68))
                    p = g.write(self.t / f"bad-{name.replace('.', '_')}-{int(dry)}-00001-of-00001.gguf")
                    out = self.t / f"bad-{name.replace('.', '_')}-{int(dry)}.basalt"
                    with self.assertRaises(SystemExit) as cm:
                        convert.convert(self.args(gguf=[str(p)], out=str(out), dry_run=dry))
                    self.assertIn(name, str(cm.exception))
                    self.assertIn(want, str(cm.exception))
                    self.assertFalse(out.exists())

    def test_gguf_section_holds_the_quantized_tensors_but_not_the_table(self):
        convert.convert(self.args())
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        gg = m.read("gguf")
        for name in ("token_embd.weight", "blk.0.attn_q_a.weight", "blk.1.attn_q_a.weight"):
            t = meta["tensors"][name]
            self.assertEqual(gg[t["offset"]:t["offset"] + t["bytes"]], self.raw[name], name)
            self.assertEqual(t["offset"] % 4096, 0)
        self.assertNotIn("section", meta["tensors"]["token_embd.weight"])
        self.assertIn(b"attn_norm", m.read("dense.index"))

    def test_experts_with_mixed_types(self):
        convert.convert(self.args())
        m = ModelFile(str(self.t / "out.basalt"))
        lines = m.read("experts.layout").decode().splitlines()[1:]
        out, off = m.read("experts"), 0
        for l in range(N_LAYERS):
            per = {r: BLOCK[ty] * 2 for r, ty in (("gate", GU[l]), ("up", GU[l]), ("down", DOWN[l]))}
            blob = sum(per.values())
            ids = {"IQ1_S": 19, "IQ2_XXS": 16}
            self.assertEqual(lines[l], f"{l} {ids[GU[l]]} {ids[DOWN[l]]} {off} {blob}")
            for e in range(N_EXPERT):
                want = b"".join(self.raw[f"blk.{l}.ffn_{r}_exps.weight"][e * per[r]:(e + 1) * per[r]]
                                for r in ("gate", "up", "down"))
                self.assertEqual(out[off + e * blob:off + (e + 1) * blob], want, (l, e))
            off += blob * N_EXPERT
        self.assertEqual(off, len(out))

    def test_side_sections_are_refused(self):
        with self.assertRaises(SystemExit):
            convert.convert(self.args(draft_vocab=str(self.gguf)))

    def test_mmproj_becomes_the_vision_section(self):
        proj = self.t / "mmproj.gguf"
        proj.write_bytes(b"GGUF" + b"\0" * 16 + b"deepseek41v" + b"\1\2\3" * 100)
        convert.convert(self.args(mmproj=str(proj)))
        m = ModelFile(str(self.t / "out.basalt"))
        self.assertIn("vision/mmproj", m.names())
        self.assertTrue(m.verify("vision/mmproj"))
        self.assertEqual(m.read("vision/mmproj"), proj.read_bytes())
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["vision"]["mmproj"], "vision/mmproj")
        self.assertEqual(meta["vision"]["mmproj_bytes"], proj.stat().st_size)

    def drafter(self, name="dspark.gguf", fill=7, routed=False):
        g = GGUFWriter()
        g.add("general.architecture", "dflash")
        g.add("dflash.block_count", 3, "u32")
        g.add_raw("fc.weight", [32, 2], "Q8_0", bytes([fill]) * 68)
        if routed:
            for role, index in (("gate", 1), ("up", 2), ("down", 3)):
                g.add_raw(f"blk.0.ffn_{role}_exps.weight", [256, 1, 1], "IQ2_XXS",
                          b"\x00\x3c" + bytes([index, 0]) * 32)
        g.add_f32("enc.output_norm.weight", np.arange(64, dtype=np.float32))
        return g.write(self.t / name)

    @contextlib.contextmanager
    def _tiny_dspark_preflight(self):
        # These tests cover section writes, copies and publication with byte-sized fixtures.
        with patch.object(convert, "check_dspark"), patch.object(convert_splice, "check_dspark"):
            yield

    def _convert_with_tiny_dspark(self, args):
        with self._tiny_dspark_preflight():
            convert.convert(args)

    def _splice_with_tiny_dspark(self, base, draft, out, *flags):
        argv = [convert.__file__, "--splice", base.path, "--dspark", str(draft), "--out", str(out), *flags]
        stdout, stderr = io.StringIO(), io.StringIO()
        with (self._tiny_dspark_preflight(), patch.object(sys, "argv", argv), patch.object(convert, "_PART_CUT", None),
              patch.object(convert.ModelWriter, "section_limit", convert.ModelWriter.section_limit),
              contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
            try:
                convert.main()
                convert.cut_into_parts()
            except SystemExit as exc:
                code = exc.code
                if isinstance(code, str):
                    print(code, file=stderr)
                    code = 1
            else:
                code = 0
        return subprocess.CompletedProcess(argv, code, stdout.getvalue(), stderr.getvalue())

    def test_dspark_becomes_its_own_section(self):
        d = self.drafter()
        self._convert_with_tiny_dspark(self.args(dspark=str(d)))
        m = ModelFile(str(self.t / "out.basalt"))
        self.assertIn("dspark/gguf", m.names())
        self.assertTrue(m.verify("dspark/gguf"))
        self.assertEqual(m.section("dspark/gguf")[0] % SECTION_ALIGN, 0)
        self.assertEqual(m.read("dspark/gguf"), d.read_bytes())
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["dspark"], {"section": "dspark/gguf", "bytes": d.stat().st_size, "architecture": "dflash"})
        self.assertIn("dspark.gguf", [x["path"] for x in meta["sources"]])

    def test_no_dspark_means_no_section_and_no_meta(self):
        convert.convert(self.args())
        m = ModelFile(str(self.t / "out.basalt"))
        self.assertNotIn("dspark/gguf", m.names())
        self.assertNotIn("dspark", json.loads(m.read("meta")))

    def test_foreign_dspark_is_refused(self):
        with self.assertRaises(SystemExit):
            convert.convert(self.args(dspark=str(self.gguf)))

    def into_args(self, **kw):
        d = dict(into=str(self.t / "out.basalt"), dspark=None, undo_dir=str(self.t / "undo"), roll_back=False)
        d.update(kw)
        return type("A", (), d)()

    def test_adding_to_a_pack_leaves_every_other_section_alone(self):
        d = self.drafter()
        self._convert_with_tiny_dspark(self.args(dspark=str(d), out=str(self.t / "whole.basalt")))
        convert.convert(self.args())
        pack = self.t / "out.basalt"
        before = pack.read_bytes()
        old = ModelFile(str(pack))
        with self._tiny_dspark_preflight():
            convert.add_dspark(self.into_args(dspark=str(d)))
        m = ModelFile(str(pack))
        after = pack.read_bytes()
        for name in old.names():
            self.assertTrue(m.verify(name), name)
            if name != "meta":
                self.assertEqual(m.section(name), old.section(name), name)
                self.assertEqual(m.read(name), old.read(name), name)
        # past the header only the old meta, zeroed, and what lies past the old end differ
        off, size = old.section("meta")
        self.assertEqual(after[off:off + size], b"\0" * size)
        self.assertEqual(after[1 << 16:off], before[1 << 16:off])
        self.assertEqual(m.section("dspark/gguf")[0] % SECTION_ALIGN, 0)
        self.assertEqual(m.section("meta")[0] % SECTION_ALIGN, 0)
        self.assertEqual(m.read("dspark/gguf"), d.read_bytes())
        # the same records a whole conversion writes
        whole = ModelFile(str(self.t / "whole.basalt"))
        self.assertEqual(json.loads(m.read("meta")), json.loads(whole.read("meta")))
        self.assertEqual(sorted(m.names()), sorted(whole.names()))
        convert.add_dspark(self.into_args(roll_back=True))
        self.assertEqual(pack.read_bytes(), before)

    def test_adding_refuses_what_does_not_fit(self):
        d = self.drafter()
        self._convert_with_tiny_dspark(self.args(dspark=str(d)))
        with self._tiny_dspark_preflight(), self.assertRaises(SystemExit):   # it has one already
            convert.add_dspark(self.into_args(dspark=str(d)))
        self.assertFalse((self.t / "undo").exists())

    def multipart_dspark_pack(self):
        old = self.drafter()
        mmproj = self.t / "vision.gguf"
        mmproj.write_bytes(b"GGUF" + b"\0" * 16 + b"deepseek41v" + b"\1\2\3" * 100)
        pack = self.t / "base.basalt"
        self._convert_with_tiny_dspark(self.args(dspark=str(old), mmproj=str(mmproj), out=str(pack)))
        parts = self.t / "parts"
        parts.mkdir()
        paths = resplit(str(pack), str(parts), 4 * SECTION_ALIGN)
        self.assertGreater(len(paths), 1)
        return ModelFile(paths[0])

    def splice_dspark_cli(self, base, draft, out, *flags):
        return subprocess.run([sys.executable, "-B", convert.__file__, "--splice", base.path,
                               "--dspark", str(draft), "--out", str(out), *flags],
                              capture_output=True, text=True, timeout=60)

    def test_splicing_multipart_dspark_preserves_target_sections(self):
        base = self.multipart_dspark_pack()
        new = self.drafter(name="replacement.gguf", fill=29, routed=True)
        originals = {Path(path): Path(path).read_bytes() for path in base.parts}
        for size in (None, SPLIT_GB):
            with self.subTest(max_part_gb=size):
                out = self.t / ("new.basalt" if size is None else "split.basalt")
                flags = () if size is None else ("--max-part-gb", size)
                result = self._splice_with_tiny_dspark(base, new, out, *flags)
                self.assertEqual(result.returncode, 0, result.stderr)
                first = out if size is None else out.with_name("split-01.basalt")
                pack = ModelFile(str(first))
                self.assertEqual(len(pack.parts) > 1, size is not None)
                self.assertEqual(set(base.names()), set(pack.names()))
                for name in pack.names():
                    self.assertTrue(pack.verify(name), name)
                    if name not in {"meta", "dspark/gguf"}:
                        self.assertEqual(pack.read(name), base.read(name), name)
                self.assertEqual(pack.read("dspark/gguf"), new.read_bytes())
                old_meta, meta = (json.loads(m.read("meta")) for m in (base, pack))
                self.assertEqual(meta["dspark"], {"section": "dspark/gguf", "bytes": new.stat().st_size,
                                                  "architecture": "dflash"})
                self.assertEqual({k: v for k, v in old_meta.items() if k not in {"sources", "dspark"}},
                                 {k: v for k, v in meta.items() if k not in {"sources", "dspark"}})
                self.assertIn(new.name, [record["path"] for record in meta["sources"]])
                self.assertNotIn("dspark.gguf", [record["path"] for record in meta["sources"]])
                for path, content in originals.items():
                    self.assertEqual(path.read_bytes(), content, str(path))

    def test_splicing_dspark_rejects_input_aliases_and_preserves_existing_output(self):
        base = self.multipart_dspark_pack()
        new = self.drafter(name="replacement.gguf", fill=29)
        originals = {Path(path): Path(path).read_bytes() for path in base.parts}
        originals[new] = new.read_bytes()
        alias = self.t / "hardlink.basalt"
        alias.hardlink_to(base.parts[1])
        for path in (Path(base.path), Path(base.parts[1]), new, alias):
            with self.subTest(path=path.name):
                result = self._splice_with_tiny_dspark(base, new, path, "--force")
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("input", result.stderr)
        self.assertTrue(alias.samefile(base.parts[1]))
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content, str(path))

        out = self.t / "occupied.basalt"
        out.write_bytes(b"existing output")
        result = self._splice_with_tiny_dspark(base, new, out)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertEqual(out.read_bytes(), b"existing output")

    def test_interrupted_split_keeps_previous_pack_and_can_retry(self):
        base = self.multipart_dspark_pack()
        draft = self.drafter(name="replacement.gguf", fill=29)
        out = self.t / "new-01.basalt"
        previous = (self.t / "base.basalt").read_bytes()
        out.write_bytes(previous)
        args = (base, draft, self.t / "parts" / ".." / out.name, "--max-part-gb", SPLIT_GB, "--force")
        before = set(self.t.iterdir())
        read_back = model_file._chunk_read_back
        reads = 0

        def interrupt(*args):
            nonlocal reads
            reads += 1
            if reads == 2:
                raise OSError("second read-back failed")
            return read_back(*args)

        with patch.object(model_file, "_chunk_read_back", interrupt):
            failed = self._splice_with_tiny_dspark(*args)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("second read-back failed", failed.stderr)
        self.assertNotIn("done:", failed.stdout)
        self.assertEqual(set(self.t.iterdir()), before)
        self.assertEqual(out.read_bytes(), previous)
        retry = self._splice_with_tiny_dspark(*args)
        self.assertEqual(retry.returncode, 0, retry.stderr)
        pack = ModelFile(str(out))
        self.assertGreater(len(pack.parts), 2)
        self.assertTrue(all(pack.verify(name) for name in pack.names()))
        self.assertEqual(pack.read("dspark/gguf"), draft.read_bytes())

    def test_late_collision_preserves_other_writer_and_removes_only_new_parts(self):
        base = self.multipart_dspark_pack()
        draft = self.drafter(name="replacement.gguf")
        out = self.t / "new.basalt"
        out.write_bytes(b"previous output")
        other = self.t / "new-02.basalt"
        before = set(self.t.iterdir())
        split = model_file.split_in_place

        def concurrent_writer(*args):
            files = split(*args)
            self.assertGreater(len(files), 2)
            other.write_bytes(b"another writer")
            return files

        with patch.object(convert_splice, "split_in_place", concurrent_writer):
            result = self._splice_with_tiny_dspark(base, draft, out, "--max-part-gb", SPLIT_GB, "--force")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"{other}", result.stderr)
        self.assertIn("fresh --out", result.stderr)
        self.assertNotIn("use --force", result.stderr)
        self.assertEqual(other.read_bytes(), b"another writer")
        self.assertEqual(out.read_bytes(), b"previous output")
        self.assertEqual(set(self.t.iterdir()), before | {other})

    def test_drafter_changed_during_copy_does_not_replace_output(self):
        base = self.multipart_dspark_pack()
        draft = self.drafter(name="replacement.gguf")
        other = self.drafter(name="different.gguf", fill=11)
        self.assertEqual(draft.stat().st_size, other.stat().st_size)
        out = self.t / "new.basalt"
        out.write_bytes(b"previous output")
        copy = convert_splice.Job.file

        def replace_before_copy(job, name, *args, **kwargs):
            if name == "dspark/gguf":
                other.replace(draft)
            return copy(job, name, *args, **kwargs)

        with patch.object(convert_splice.Job, "file", replace_before_copy):
            result = self._splice_with_tiny_dspark(base, draft, out, "--force")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("changed", result.stderr)
        self.assertEqual(out.read_bytes(), b"previous output")
        self.assertFalse(list(self.t.glob(".dspark-splice-*")))

    def test_splice_rejects_directory_or_reserved_paths_before_copy(self):
        base = self.multipart_dspark_pack()
        draft = self.drafter(name="replacement.gguf")
        out = self.t / "new.basalt"
        with patch.object(convert_splice.Job, "file", side_effect=AssertionError("unexpected copy")):
            for flags in ((), ("--force",)):
                result = self._splice_with_tiny_dspark(base, draft, self.t, *flags)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("directory", result.stderr)
            for suffix in ("-02.basalt", ".split", ".split.tmp"):
                with self.subTest(suffix=suffix):
                    occupied = self.t / ("new" + suffix)
                    occupied.hardlink_to(base.parts[1])
                    result = self._splice_with_tiny_dspark(base, draft, out, "--max-part-gb", SPLIT_GB, "--force")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("input", result.stderr)
                    self.assertTrue(occupied.samefile(base.parts[1]))
                    occupied.unlink()
        self.assertFalse(out.exists())
        self.assertFalse(list(self.t.glob(".dspark-splice-*")))

    def test_splicing_refuses_an_incomplete_drafter_before_writing_output(self):
        base = self.multipart_dspark_pack()
        new = self.drafter(name="incomplete.gguf", fill=37)
        out = self.t / "occupied.basalt"
        out.write_bytes(b"existing output")
        originals = {Path(path): Path(path).read_bytes() for path in base.parts}
        result = self.splice_dspark_cli(base, new, out, "--force")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("dflash.embedding_length", result.stderr)
        self.assertFalse(list(self.t.glob(".dspark-splice-*")))
        self.assertEqual(out.read_bytes(), b"existing output")
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content, str(path))

    def test_foreign_mmproj_is_refused(self):
        with self.assertRaises(SystemExit):
            convert.convert(self.args(mmproj=str(self.gguf)))

    def test_dry_run_writes_nothing_and_matches_the_build(self):
        convert.convert(self.args(dry_run=True))
        self.assertFalse((self.t / "out.basalt").exists())
        self.assertFalse((self.t / "out.basalt.partial").exists())

    def test_missing_engram_is_refused(self):
        g = GGUFWriter()
        g.add("general.architecture", "deepseek41")
        g.add("tokenizer.ggml.tokens", TOKENS)
        g.add_f32("blk.0.ffn_gate_inp.weight", np.zeros((8, 2)))
        p = g.write(self.t / "bad-00001-of-00001.gguf")
        with self.assertRaises(SystemExit):
            convert.convert(self.args(gguf=[str(p)]))


class FromBaseTest(DeepSeek41Test):
    """--sections-from: a shard that stops after its header takes the table from the base, and the drafter comes along."""

    def write_gguf(self, path, table_last=True):
        rng = np.random.default_rng(5)
        g = GGUFWriter()
        P = "deepseek41."
        g.add("general.architecture", "deepseek41")
        g.add("general.name", "Tiny-DS")
        g.add(P + "block_count", N_LAYERS, "u32")
        g.add(P + "embedding_length", 256, "u32")
        g.add(P + "expert_count", N_EXPERT, "u32")
        g.add(P + "expert_used_count", 2, "u32")
        g.add(P + "embedding_length_per_layer_input", 256, "u32")
        g.add(P + "ple.layer_multipliers", [7, 11], "array:u64")
        g.add(P + "ple.head_offsets", [0, 2], "array:u64")
        g.add(P + "ple.head_vocab_sizes", [2, 3], "array:u64")
        g.add(P + "engram.vocab_size", 16, "u32")
        g.add(P + "engram.token_map", [0, 1, 2, 3], "array:u32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        g.add_raw("token_embd.weight", [256, 3], "Q6_K", self.raw["token_embd.weight"])
        for l in range(N_LAYERS):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", np.ones((8, N_EXPERT)))
            g.add_f32(f"blk.{l}.attn_norm.weight", np.ones(8))
            g.add_raw(f"blk.{l}.attn_q_a.weight", [256, 2], "Q6_K", self.raw[f"blk.{l}.attn_q_a.weight"])
            for role, ty in (("gate", GU[l]), ("up", GU[l]), ("down", DOWN[l])):
                n = f"blk.{l}.ffn_{role}_exps.weight"
                g.add_raw(n, [256, 2, N_EXPERT], ty, self.raw[n])
        g.add_raw("per_layer_token_embd.weight", [256, ROWS], "IQ4_NL", self.raw["per_layer_token_embd.weight"])
        return g.write(path)

    def test_header_only_table_comes_from_the_base(self):
        full = self.write_gguf(self.t / "full-00001-of-00001.gguf")
        d = self.drafter()
        self._convert_with_tiny_dspark(self.args(gguf=[str(full)], dspark=str(d), out=str(self.t / "base.basalt")))
        short = self.t / "short-00001-of-00001.gguf"
        short.write_bytes(full.read_bytes()[:-len(self.raw["per_layer_token_embd.weight"])])
        convert.convert(self.args(gguf=[str(short)], sections_from=str(self.t / "base.basalt"), out=str(self.t / "new.basalt")))
        base, new = ModelFile(str(self.t / "base.basalt")), ModelFile(str(self.t / "new.basalt"))
        for n in ("engram", "dspark/gguf", "experts", "dense", "gguf"):
            self.assertEqual(new.read(n), base.read(n), n)
            self.assertTrue(new.verify(n), n)
        meta = json.loads(new.read("meta"))
        self.assertEqual(meta["dspark"], json.loads(base.read("meta"))["dspark"])
        self.assertEqual(set(meta["sections_from"]["copied"]), {"engram", "dspark/gguf"})

    def test_header_only_table_without_a_base_is_refused(self):
        full = self.write_gguf(self.t / "full-00001-of-00001.gguf")
        short = self.t / "short-00001-of-00001.gguf"
        short.write_bytes(full.read_bytes()[:-len(self.raw["per_layer_token_embd.weight"])])
        with self.assertRaises(SystemExit):
            convert.convert(self.args(gguf=[str(short)]))


class DefaultNameTest(unittest.TestCase):
    """DeepSeek41.default_name: the pack name is general.name plus the quant tag of the file name (dash or dot
    separated, shard suffix stripped); a file name not starting with the base carries no quant."""

    def setUp(self):
        self.arch = convert.A.for_architecture("deepseek41")

    def test_shard_name(self):
        kv = {"general.name": "DeepSeek-V4.1-Flash-1017"}
        self.assertEqual(self.arch.default_name("DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf", kv),
                         "DeepSeek-V4.1-Flash-1017 UD-Q2_K_XL")

    def test_single_file_name(self):
        kv = {"general.name": "DeepSeek-V4.1-Flash-1017"}
        self.assertEqual(self.arch.default_name("DeepSeek-V4.1-Flash-1017-UD-IQ1_M.gguf", kv),
                         "DeepSeek-V4.1-Flash-1017 UD-IQ1_M")

    def test_dot_separated_tag(self):
        kv = {"general.name": "DeepSeek-V4.1-Flash"}
        self.assertEqual(self.arch.default_name("DeepSeek-V4.1-Flash.Q8_0.gguf", kv), "DeepSeek-V4.1-Flash Q8_0")

    def test_no_general_name_falls_back_to_the_base(self):
        self.assertEqual(self.arch.default_name("DeepSeek-V4.1-Flash.gguf", {}), "DeepSeek-V4.1-Flash")

    def test_file_name_not_starting_with_the_base_has_no_quant(self):
        kv = {"general.name": "DeepSeek-V4.1-Flash"}
        self.assertEqual(self.arch.default_name("some-fork-Q8_0.gguf", kv), "DeepSeek-V4.1-Flash")

    def test_base_only_counts_at_a_boundary(self):
        kv = {"general.name": "DeepSeek-V4.1-Flash"}
        self.assertEqual(self.arch.default_name("DeepSeek-V4.1-Flashy-Q8_0.gguf", kv), "DeepSeek-V4.1-Flash")


class DenseTypeValidationTest(unittest.TestCase):
    """Native-width F32 and BF16 tensors must keep their required ggml types at convert time (#1898)."""

    def setUp(self):
        self.arch = convert.A.for_architecture("deepseek41")

    def _t(self, type_id, type_name):
        return type("T", (), {"type_id": type_id, "type_name": type_name})()

    def test_valid_native_and_quantized_tensors_pass(self):
        tensors = {
            "output_norm.weight": self._t(0, "F32"),
            "blk.0.hc_attn_fn.weight": self._t(0, "F32"),
            "blk.0.hc_ffn_scale.weight": self._t(0, "F32"),
            "blk.0.attn_compressor_kv.weight": self._t(30, "BF16"),
            "blk.0.indexer.attn_k.weight": self._t(30, "BF16"),
            "blk.0.ffn_gate_inp.weight": self._t(30, "BF16"),
            "blk.1.ffn_gate_inp.weight": self._t(0, "F32"),
            "blk.0.attn_kv.weight": self._t(8, "Q8_0"),
        }
        self.arch.check_tensors(tensors)

    def test_mismatched_native_tensors_raise(self):
        from model_sections import ConvertError
        for name, tid, tname, want in (
            ("blk.0.hc_attn_fn.weight", 8, "Q8_0", "F32 (type 0)"),
            ("blk.1.hc_ffn_base.weight", 30, "BF16", "F32 (type 0)"),
            ("output_norm.weight", 8, "Q8_0", "F32 (type 0)"),
            ("blk.0.exp_probs_b_vl.bias", 8, "Q8_0", "F32 (type 0)"),
            ("blk.0.ffn_gate_inp.weight", 8, "Q8_0", "F32 (type 0) or BF16 (type 30)"),
            ("blk.0.attn_compressor_kv.weight", 8, "Q8_0", "BF16 (type 30)"),
            ("blk.0.indexer.attn_k.weight", 0, "F32", "BF16 (type 30)"),
            ("blk.0.indexer.proj.weight", 8, "Q8_0", "BF16 (type 30)"),
        ):
            with self.assertRaises(ConvertError) as cm:
                self.arch.check_tensors({name: self._t(tid, tname)})
            self.assertIn(name, str(cm.exception))
            self.assertIn(want, str(cm.exception))


class DSparkValidationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.draft = Path(directory.name) / "draft.gguf"

    def write_header(self, types=("IQ2_XXS",) * 3, changes=None, metadata=None, duplicate=None):
        g = GGUFWriter()
        kv = {
            "general.architecture": ("dflash", "string"),
            "dflash.block_count": (3, "u32"),
            "dflash.embedding_length": (5120, "u32"),
            "dflash.expert_count": (128, "u32"),
            "dflash.expert_used_count": (3, "u32"),
            "dflash.block_size": (5, "u32"),
            "dflash.expert_feed_forward_length": (2304, "u32"),
            "dflash.hyper_connection.single_pass": (True, "bool"),
            "dflash.target_layers": ([0, 3], "array:i32"),
            "tokenizer.ggml.mask_token_id": (2, "u32"),
        }
        kv.update(metadata or {})
        for key, entry in kv.items():
            if entry is not None:
                g.add(key, *entry)
        tensors = {
            "fc.weight": ([10240, 5120], "Q6_K"),
            "enc.output_norm.weight": ([5120], "F32"),
            "output_norm.weight": ([5120], "F32"),
            "conf_proj.weight": ([5376, 1], "F32"),
            "markov_w1.weight": ([256, 4], "BF16"),
            "markov_w2.weight": ([256, 4], "BF16"),
        }
        for stage, fmt in enumerate(types):
            local = {
                "attn_q_a.weight": ([5120, 1280], "Q8_0"),
                "attn_q_b.weight": ([1280, 32768], "MXFP8"),
                "attn_kv.weight": ([5120, 512], "Q8_0"),
                "attn_output_a.weight": ([4096, 8192], "Q6_K"),
                "attn_output_b.weight": ([8192, 5120], "Q6_K"),
                "ffn_gate_shexp.weight": ([5120, 2304], "Q6_K"),
                "ffn_up_shexp.weight": ([5120, 2304], "Q6_K"),
                "ffn_down_shexp.weight": ([2304, 5120], "BF16"),
                "ffn_gate_exps.weight": ([5120, 2304, 128], fmt),
                "ffn_up_exps.weight": ([5120, 2304, 128], fmt),
                "ffn_down_exps.weight": ([2304, 5120, 128], fmt),
                "attn_q_a_norm.weight": ([1280], "F32"),
                "attn_kv_a_norm.weight": ([512], "F32"),
                "attn_sinks.weight": ([64], "F32"),
                "attn_norm.weight": ([5120], "F32"),
                "ffn_norm.weight": ([5120], "F32"),
                "hc_attn_fn.weight": ([20480, 24], "F32"),
                "hc_attn_scale.weight": ([3], "F32"),
                "hc_attn_base.weight": ([24], "F32"),
                "hc_ffn_fn.weight": ([20480, 24], "F32"),
                "hc_ffn_scale.weight": ([3], "F32"),
                "hc_ffn_base.weight": ([24], "F32"),
                "ffn_gate_inp.weight": ([5120, 128], "F32"),
                "exp_probs_b.bias": ([128], "F32"),
            }
            tensors.update({f"blk.{stage}.{name}": pair for name, pair in local.items()})
        tensors.update(changes or {})
        for name, entry in tensors.items():
            if entry is not None:
                g.add_raw(name, *entry, b"")
        if duplicate:
            g.add_raw(duplicate, *tensors[duplicate], b"")
        self.draft.write_bytes(next(g.chunks()))
        return GGUFFile(self.draft)

    def test_accepts_mxfp4_iq2_and_per_stage_mixed_formats(self):
        for types in (("MXFP4",) * 3, ("IQ2_XXS",) * 3, ("MXFP4", "IQ2_XXS", "MXFP4")):
            with self.subTest(types=types):
                g = self.write_header(types)
                check_dspark_tensors(g, self.draft, {
                    "deepseek41.embedding_length": 5120, "deepseek41.block_count": 4,
                    "deepseek41.dspark.block_size": 5, "deepseek41.dspark.noise_token_id": 2,
                    "deepseek41.dspark.target_layers": [0, 3], "deepseek41.dspark.markov_rank": 256,
                    "deepseek41.dspark.expert_count": 128, "deepseek41.dspark.expert_used_count": 3,
                    "tokenizer.ggml.tokens": TOKENS,
                })

    def test_rejects_bad_runtime_metadata(self):
        cases = (
            ("dflash.block_count", None),
            ("dflash.expert_count", None),
            ("dflash.expert_used_count", (3.0, "f32")),
            ("dflash.block_size", (4, "u32")),
            ("dflash.hyper_connection.single_pass", (False, "bool")),
            ("general.alignment", (0, "i32")),
            ("general.alignment", (-32, "i32")),
            ("dflash.target_layers", ([0.0, 3.0], "array:f32")),
            ("dflash.target_layers", ([False, True], "array:bool")),
            ("dflash.target_layers", ([], "array:i32")),
            ("dflash.target_layers", ([3, 3], "array:i32")),
            ("dflash.target_layers", ([-1, 3], "array:i32")),
            ("tokenizer.ggml.mask_token_id", None),
            ("tokenizer.ggml.mask_token_id", (2.0, "f32")),
            ("tokenizer.ggml.mask_token_id", (4, "u32")),
        )
        for field, value in cases:
            with self.subTest(field=field, value=value):
                g = self.write_header(metadata={field: value})
                with self.assertRaisesRegex(SystemExit, field):
                    check_dspark_tensors(g, self.draft)

    def test_rejects_target_mismatch(self):
        g = self.write_header()
        for field, value, diagnostic in (
            ("deepseek41.embedding_length", 2048, "embedding_length"),
            ("deepseek41.block_count", 3, "outside the target block count"),
            ("deepseek41.dspark.target_layers", [3, 0], "deepseek41.dspark.target_layers"),
            ("deepseek41.dspark.noise_token_id", 1, "deepseek41.dspark.noise_token_id"),
            ("deepseek41.dspark.markov_rank", 512, "deepseek41.dspark.markov_rank"),
            ("deepseek41.dspark.expert_count", 256, "deepseek41.dspark.expert_count"),
            ("tokenizer.ggml.tokens", TOKENS[:-1], "target vocabulary"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(SystemExit, diagnostic):
                check_dspark_tensors(g, self.draft, {field: value})

    def test_alignment_controls(self):
        for value in ((0, "u32"), (32, "i32")):
            with self.subTest(value=value):
                g = self.write_header(metadata={"general.alignment": value})
                self.assertEqual(g.alignment, 32)
                check_dspark_tensors(g, self.draft)

    def test_matches_ordered_string_vocabularies(self):
        key = "tokenizer.ggml.tokens"
        pad = [*TOKENS[:2], "[PAD2]", "[PAD3]"]
        reserved = [*TOKENS[:2], "<|reserved_token_2|>", "<|reserved_token_3|>"]
        for draft, target in ((TOKENS, TOKENS), (pad, reserved), (reserved, pad)):
            with self.subTest(draft=draft, target=target):
                g = self.write_header(metadata={key: (draft, "array:string")})
                check_dspark_tensors(g, self.draft, {key: target})

        for draft, target in (
            ([TOKENS[1], TOKENS[0], *TOKENS[2:]], TOKENS),
            ([*pad[:2], pad[3], pad[2]], reserved),
        ):
            with self.subTest(draft=draft, target=target):
                g = self.write_header(metadata={key: (draft, "array:string")})
                with self.assertRaisesRegex(SystemExit, "drafter vocabulary.*target vocabulary"):
                    check_dspark_tensors(g, self.draft, {key: target})

        g = self.write_header(metadata={key: ([0, 1, 2, 3], "array:u32")})
        with self.assertRaisesRegex(SystemExit, "drafter vocabulary.*string"):
            check_dspark_tensors(g, self.draft, {key: TOKENS})

    def test_pack_preflight_requires_a_target_vocabulary(self):
        key = "tokenizer.ggml.tokens"
        self.write_header()
        for kv in ({}, {key: []}, {key: [0, "b", "c", "d"]}, {key: "abcd"}):
            with self.subTest(kv=kv), self.assertRaisesRegex(SystemExit, "target vocabulary"):
                convert_splice._check_pack_drafter(self.draft, {"gguf_kv": kv})
        with self.assertRaisesRegex(SystemExit, "truncated payload"):
            convert_splice._check_pack_drafter(self.draft, {"gguf_kv": {key: TOKENS}})

    def test_rejects_missing_or_malformed_runtime_tensors(self):
        gate, up, down = (f"blk.1.ffn_{role}_exps.weight" for role in ("gate", "up", "down"))
        cases = (
            (up, ([5120, 2304, 128], "MXFP4"), "mixed"),
            (down, None, "missing"),
            (gate, ([2304, 5120, 128], "IQ2_XXS"), "shape"),
            (down, ([5120, 2304, 128], "IQ2_XXS"), "shape"),
            (gate, ([5120, 2304, 64], "IQ2_XXS"), "shape"),
            (up, ([5120, 2304, 128], "Q8_0"), "Q8_0"),
            ("blk.0.attn_kv.weight", None, "missing tensor blk.0.attn_kv.weight"),
            ("blk.0.attn_q_a.weight", ([32, 2], "Q8_0"), "projection .* shape"),
            ("blk.0.ffn_norm.weight", ([5120], "BF16"), "must be F32"),
            ("blk.0.ffn_gate_inp.weight", ([5120, 127], "F32"), "must be F32"),
            ("blk.0.ffn_gate_inp.weight", ([128, 5120], "F32"), "ffn_gate_inp.weight must be F32.*shape"),
            ("blk.0.hc_attn_fn.weight", ([24, 20480], "F32"), "hc_attn_fn.weight must be F32.*shape"),
            ("blk.0.hc_ffn_fn.weight", ([20480, 12, 2], "F32"), "hc_ffn_fn.weight must be F32.*shape"),
            ("blk.0.exp_probs_b.bias", ([128], "BF16"), "must be F32"),
            ("fc.weight", ([10240, 5120], "BF16"), "fc.weight has unsupported type BF16"),
            ("fc.weight", ([5120, 5120], "Q6_K"), "fc.weight has shape"),
            ("conf_proj.weight", ([5120], "F32"), "conf_proj.weight must be F32"),
            ("output_norm.weight", None, "missing tensor output_norm.weight"),
            ("markov_w2.weight", ([256, 3], "BF16"), "Markov tables"),
            ("markov_w1.weight", ([256, 4], "F32"), "Markov tables"),
            ("unexpected.weight", ([128, 2], "IQ2_XXS"), "row width"),
            ("unexpected.weight", ([0], "F32"), "invalid shape"),
            ("unexpected.weight", ([8], "F8_E4M3_RAW"), "unsupported storage type"),
        )
        for name, value, diagnostic in cases:
            with self.subTest(name=name, value=value), self.assertRaisesRegex(SystemExit, diagnostic):
                check_dspark_tensors(self.write_header(changes={name: value}), self.draft)

    def test_rejects_duplicate_tensors_and_truncated_payload(self):
        g = self.write_header(duplicate="enc.output_norm.weight")
        with self.assertRaisesRegex(SystemExit, "duplicate tensor enc.output_norm.weight"):
            check_dspark_tensors(g, self.draft)
        self.write_header()
        with self.assertRaisesRegex(SystemExit, "truncated payload"):
            check_dspark(self.draft)

    def test_rejects_duplicate_gguf_metadata_keys(self):
        duplicate = "dflash.block_extra"
        self.write_header(metadata={duplicate: (4, "u32")})
        head = self.draft.read_bytes().replace(duplicate.encode(), b"dflash.block_count", 1)
        self.draft.write_bytes(head)
        with self.assertRaisesRegex(SystemExit, "duplicate GGUF metadata key dflash.block_count"):
            check_dspark(self.draft)


if __name__ == "__main__":
    unittest.main()
