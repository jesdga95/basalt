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
import verify_pack  # noqa: E402
from arch import deepseek41  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import SECTION_ALIGN, ModelFile, resplit  # noqa: E402
from test_dspark_validation import TOKENS, write_fixture_header  # noqa: E402

N_EXPERT, N_LAYERS, ROWS = 4, 2, 5
CHAT_TEMPLATE = "{{ messages }}"
BLOCK = {"IQ1_S": 50, "IQ2_XXS": 66, "Q6_K": 210, "IQ4_NL": 18, "Q5_K": 176, "MXFP4": 17, "F8_E4M3_RAW": 33,
         "Q2_0": 18, "Q4_K": 144}
# the Engram types the engine reads: the values in a block, the bytes of a row of 256 values the pack records for each,
# and the ggml type. F8_E4M3_RAW is type 43 as the standalone MXFP8 table stores it (a scale, then 32 codes).
ENGRAM_BLOCK_VALUES = {"IQ4_NL": 32, "Q5_K": 256, "Q6_K": 256, "MXFP4": 32, "F8_E4M3_RAW": 32,
                       "Q2_0": 64, "Q4_K": 256}
ENGRAM_ROW_BYTES = {"IQ4_NL": 144, "Q5_K": 176, "Q6_K": 210, "MXFP4": 136, "F8_E4M3_RAW": 264,
                    "Q2_0": 72, "Q4_K": 144}
GGML_TYPE = {"IQ4_NL": 20, "Q5_K": 13, "Q6_K": 14, "MXFP4": 39, "F8_E4M3_RAW": 43, "Q2_0": 42, "Q4_K": 12}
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

    def write_model(self, path, table_type="IQ4_NL", dspark_target=None, output_width=5120):
        """A tiny deepseek41 GGUF whose Engram table is `table_type`; every raw tensor lands in self.raw."""
        rng = np.random.default_rng(3)
        g = GGUFWriter()
        P = "deepseek41."
        g.add("general.architecture", "deepseek41")
        g.add("general.name", "Tiny-DS")
        g.add("general.version", "1017")
        g.add("general.quantized_by", "Someone")
        g.add(P + "block_count", N_LAYERS, "u32")
        g.add(P + "embedding_length", 5120, "u32")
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
        if dspark_target is not None:
            mask, layers = dspark_target
            g.add(P + "block_count", 4, "u32")
            g.add(P + "dspark.noise_token_id", mask, "u32")
            g.add(P + "dspark.target_layers", layers, "array:i32")
        self.raw = {}

        def raw(name, shape, ty, n_blocks):
            data = rng.bytes(BLOCK[ty] * n_blocks)
            self.raw[name] = data
            g.add_raw(name, shape, ty, data)

        for name, width in (("token_embd.weight", 5120), ("output.weight", output_width)):
            raw(name, [width, len(TOKENS)], "Q6_K", width // 256 * len(TOKENS))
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

    def test_separate_engram_companion_converts_without_changing_weights(self):
        from gguf_reader import GGUFFile
        source = GGUFFile(self.gguf)
        data = self.gguf.read_bytes()
        table = "per_layer_token_embd.weight"
        groups = [[t for t in source.tensors if t.name != table],
                  [t for t in source.tensors if t.name == table]]
        paths = []
        for i, tensors in enumerate(groups):
            writer = GGUFWriter()
            if i == 0:
                for key, value in source.metadata.items():
                    writer.add(key, value)
            writer.add("split.count", i + 1, "u32")
            writer.add("split.no", i, "u32")
            writer.add("split.tensors.count", len(groups[0]) if i == 0 else len(source.tensors), "u32")
            for t in tensors:
                start = source.data_start + t.offset
                writer.add_raw(t.name, t.shape, t.type_name, data[start:start + t.expected_bytes()])
            paths.append(writer.write(self.t / f"part-{i}.gguf"))
        convert.convert(self.args(out=str(self.t / "whole.basalt")))
        convert.convert(self.args(gguf=[str(p) for p in paths]))
        whole = ModelFile(str(self.t / "whole.basalt"))
        split = ModelFile(str(self.t / "out.basalt"))
        for name in ("engram", "dense", "experts", "experts.layout"):
            self.assertEqual(whole.read(name), split.read(name), name)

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
                self.assertEqual(len(table), ROWS * rb)          # block geometry of the row type, byte for byte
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

    def test_engram_block_geometry_matches_the_formats(self):
        """Literal block geometry and row bounds, independent of ENGRAM_BLOCKS itself."""
        from arch import deepseek41 as ds41_arch
        expected = {12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18), 39: (32, 17),
                    42: (64, 18), 43: (32, 33)}
        self.assertEqual(ds41_arch.ENGRAM_BLOCKS, expected)
        self.assertEqual(ds41_arch.engram_row_bytes(42, 256), 72)     # Q2_0: four 18-byte blocks of 64 values
        self.assertEqual(ds41_arch.engram_row_bytes(12, 256), 144)    # Q4_K: one 144-byte super-block of 256 values
        self.assertEqual(ds41_arch.engram_row_bytes(42, 512), 144)
        self.assertEqual(ds41_arch.engram_row_bytes(12, 512), 288)
        for tid, rv in ((42, 63), (42, 65), (42, 0), (12, 128), (12, 33), (12, 0), (8, 256)):
            self.assertEqual(ds41_arch.engram_row_bytes(tid, rv), 0, (tid, rv))

    def test_an_engram_type_the_engine_cannot_read_is_refused(self):
        # Q8_0 is 34 bytes a 32-value block (272 bytes a 256-value row): whole blocks, so the type is what refuses it
        g = GGUFWriter()
        g.add("general.architecture", "deepseek41")
        g.add_raw("per_layer_token_embd.weight", [256, ROWS], "Q8_0", bytes(ROWS * 272))
        p = g.write(self.t / "q8_0-00001-of-00001.gguf")
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(p)]))
        self.assertIn("IQ4_NL, Q5_K, Q6_K, MXFP4, MXFP8, Q2_0 or Q4_K", str(cm.exception))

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

    def drafter(self, fc="BF16", *, name="dspark.gguf", fill=b"\7"):
        # Keep the real validation path and shrink only storage for these file operations.
        draft = self.t / name
        draft.parent.mkdir(parents=True, exist_ok=True)
        self.enterContext(patch.object(deepseek41, "_dspark_geometry", side_effect=lambda t: (t.shape[0], 1)))
        header = write_fixture_header(draft, changes={"fc.weight": ([10240, 5120], fc)},
                                      metadata={"dflash.target_layers": ([0, 1], "array:i32")}, payload=True)
        with draft.open("r+b") as f:
            f.seek(header.data_start)
            f.write(fill * (draft.stat().st_size - header.data_start))
        return draft

    def incomplete_drafter(self):
        g = GGUFWriter()
        g.add("general.architecture", "dflash")
        g.add("dflash.block_count", 3, "u32")
        g.add_raw("fc.weight", [32, 2], "Q8_0", b"\7" * 68)
        g.add_f32("enc.output_norm.weight", np.arange(64, dtype=np.float32))
        return g.write(self.t / "incomplete.gguf")

    def test_dspark_becomes_its_own_section(self):
        d = self.drafter()
        source = convert.source_record(d)
        convert.convert(self.args(dspark=str(d)))
        m = ModelFile(str(self.t / "out.basalt"))
        self.assertIn("dspark/gguf", m.names())
        self.assertTrue(m.verify("dspark/gguf"))
        self.assertEqual(m.section("dspark/gguf")[0] % SECTION_ALIGN, 0)
        self.assertEqual(m.read("dspark/gguf"), d.read_bytes())
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["dspark"], {"section": "dspark/gguf", "bytes": d.stat().st_size, "architecture": "dflash"})
        self.assertIn(source, meta["sources"])

    def test_dspark_swap_during_convert_preserves_previous_output(self):
        draft = self.drafter()
        other = self.t / "different.gguf"
        changed = bytearray(draft.read_bytes())
        changed[-1] ^= 1
        other.write_bytes(changed)
        out = self.t / "out.basalt"
        out.write_bytes(b"previous output")
        copy = convert.Job.file

        def replace_before_copy(job, name, *args, **kwargs):
            if name == "dspark/gguf":
                other.replace(draft)
            return copy(job, name, *args, **kwargs)

        with patch.object(convert.Job, "file", replace_before_copy):
            with self.assertRaisesRegex(SystemExit, "DSpark input changed while copying"):
                convert.convert(self.args(dspark=str(draft), force=True))
        self.assertEqual(out.read_bytes(), b"previous output")
        self.assertFalse(list(self.t.glob(f".{out.name}.*.partial")))

    def test_dspark_dry_run_plans_the_section_without_hashing_the_full_input(self):
        draft = self.drafter()
        before = set(self.t.iterdir())
        stdout = io.StringIO()
        with (patch.object(convert_splice.hashlib, "file_digest", side_effect=AssertionError("unexpected full digest")),
              patch.object(convert.S, "stage_pack", side_effect=AssertionError("unexpected staging")),
              contextlib.redirect_stdout(stdout)):
            convert.convert(self.args(dspark=str(draft), dry_run=True))
        self.assertRegex(stdout.getvalue(), rf"(?m)^ +dspark/gguf +\d+ +{draft.stat().st_size}$")
        self.assertEqual(set(self.t.iterdir()), before)

    def test_incomplete_dspark_is_refused(self):
        draft = self.incomplete_drafter()
        with self.assertRaisesRegex(SystemExit, "dflash.embedding_length"):
            convert.convert(self.args(dspark=str(draft)))
        convert.convert(self.args())
        with self.assertRaisesRegex(SystemExit, "dflash.embedding_length"):
            convert.add_dspark(self.into_args(dspark=str(draft)))
        self.assertFalse((self.t / "undo").exists())

    def test_no_dspark_means_no_section_and_no_meta(self):
        convert.convert(self.args())
        m = ModelFile(str(self.t / "out.basalt"))
        self.assertNotIn("dspark/gguf", m.names())
        self.assertNotIn("dspark", json.loads(m.read("meta")))

    def test_foreign_or_f16_dspark_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "dflash"):
            convert.convert(self.args(dspark=str(self.gguf)))
        with self.assertRaises(SystemExit):
            convert.convert(self.args(dspark=str(self.drafter(fc="F16"))))

    def into_args(self, **kw):
        d = dict(into=str(self.t / "out.basalt"), dspark=None, undo_dir=str(self.t / "undo"), roll_back=False,
                 replace_dspark=False)
        d.update(kw)
        return type("A", (), d)()

    def test_changed_dspark_during_append_preserves_pack(self):
        draft = self.drafter()
        convert.convert(self.args())
        pack = self.t / "out.basalt"
        before = pack.read_bytes()
        append = convert_splice.append_section

        def replace_before_copy(*args, **kwargs):
            draft.write_bytes(b"changed after preflight")
            return append(*args, **kwargs)

        with patch.object(convert_splice, "append_section", replace_before_copy):
            with self.assertRaisesRegex(SystemExit, "input changed while appending dspark/gguf"):
                convert.add_dspark(self.into_args(dspark=str(draft)))
        self.assertEqual(pack.read_bytes(), before)

    def test_adding_to_a_pack_leaves_every_other_section_alone(self):
        d = self.drafter()
        convert.convert(self.args(dspark=str(d), out=str(self.t / "whole.basalt")))
        convert.convert(self.args())
        pack = self.t / "out.basalt"
        before = pack.read_bytes()
        old = ModelFile(str(pack))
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
        convert.convert(self.args(dspark=str(d)))
        pack = self.t / "out.basalt"
        original = pack.read_bytes()
        with patch.object(convert_splice, "dspark_source") as preflight:
            with self.assertRaisesRegex(SystemExit, "already has a dspark/gguf section"):
                convert.add_dspark(self.into_args(dspark=str(d)))
            preflight.assert_not_called()
        self.assertEqual(pack.read_bytes(), original)
        self.assertFalse((self.t / "undo").exists())

    def test_replace_requires_previous_dspark_before_preflight(self):
        convert.convert(self.args())
        pack = self.t / "out.basalt"
        before = pack.read_bytes()
        with patch.object(convert_splice, "dspark_source") as preflight:
            with self.assertRaisesRegex(SystemExit, "no dspark/gguf section to replace"):
                convert.add_dspark(self.into_args(dspark=str(self.drafter()), replace_dspark=True))
            preflight.assert_not_called()
        self.assertEqual(pack.read_bytes(), before)
        self.assertFalse((self.t / "undo").exists())

    def test_changed_dspark_during_replace_preserves_pack(self):
        convert.convert(self.args(dspark=str(self.drafter())))
        pack = self.t / "out.basalt"
        before = pack.read_bytes()
        draft = self.drafter(name="corrected.gguf", fill=b"\x13")
        append = convert_splice.append_section

        def change_before_copy(*args, **kwargs):
            with draft.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"\x29")
            return append(*args, **kwargs)

        with patch.object(convert_splice, "append_section", change_before_copy):
            with self.assertRaisesRegex(SystemExit, "input changed while appending dspark/gguf"):
                convert.add_dspark(self.into_args(dspark=str(draft), replace_dspark=True))
        self.assertEqual(pack.read_bytes(), before)

    def test_replace_dspark_rejects_truncated_gguf_before_writing(self):
        from gguf_reader import GGUFFile
        convert.convert(self.args(dspark=str(self.drafter())))
        pack = self.t / "out.basalt"
        original = pack.read_bytes()
        drafter = self.drafter(name="corrected.gguf", fill=b"\x13")
        data = drafter.read_bytes()
        start = GGUFFile(drafter).data_start
        for size in (start - 1, start, start + 1):
            with self.subTest(size=size):
                drafter.write_bytes(data[:size])
                undo = self.t / f"undo-{size}"
                with self.assertRaisesRegex(SystemExit, "truncated"):
                    convert.add_dspark(self.into_args(dspark=str(drafter), undo_dir=str(undo), replace_dspark=True))
                self.assertEqual(pack.read_bytes(), original)
                self.assertFalse(undo.exists())

    def test_replace_dspark_cli_and_rollback(self):
        old_drafter = self.drafter()
        new_drafter = self.drafter(name="corrected.gguf", fill=b"\x13")
        convert.convert(self.args(dspark=str(old_drafter)))
        pack = self.t / "out.basalt"
        undo = self.t / "undo"
        original = pack.read_bytes()
        before = ModelFile(str(pack))
        command = [sys.executable, convert.__file__, "--into", str(pack), "--undo-dir", str(undo)]
        attach = ["--dspark", str(new_drafter)]
        replace = [*attach, "--replace-dspark"]
        for args in (attach, [*replace, "--dry-run"], ["--replace-dspark", "--dspark", str(self.gguf)],
                     [*replace, "--trunk", "q8"], [*replace, "--mmproj=other.gguf"], [*replace, "--workers", "16"]):
            with self.subTest(args=args):
                failed = subprocess.run([*command, *args], capture_output=True, text=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertEqual(pack.read_bytes(), original)
                self.assertFalse(undo.exists())
        # Run the CLI in process so it sees the same reduced tensor geometry as the writer.
        with patch.object(sys, "argv", [*command[1:], *replace]), patch.object(convert, "_PART_CUT", None):
            convert.main()
        after = ModelFile(str(pack))
        self.assertEqual(set(after.names()), set(before.names()))
        for name in after.names():
            self.assertTrue(after.verify(name), name)
            if name not in ("meta", "dspark/gguf"):
                self.assertEqual(after.sections[name], before.sections[name], name)
        self.assertEqual(after.read("dspark/gguf"), new_drafter.read_bytes())
        meta = json.loads(after.read("meta"))
        self.assertEqual(meta["dspark"]["bytes"], new_drafter.stat().st_size)
        self.assertEqual(meta["sources"][-1]["path"], new_drafter.name)
        restored = subprocess.run([*command, "--roll-back"], capture_output=True, text=True)
        self.assertEqual(restored.returncode, 0, restored.stderr)
        self.assertEqual(pack.read_bytes(), original)

    def test_replace_dspark_rejects_corrupt_old_section_on_rollback(self):
        old_drafter = self.drafter()
        new_drafter = self.drafter(name="corrected.gguf", fill=b"\x13")
        convert.convert(self.args(dspark=str(old_drafter)))
        pack = self.t / "out.basalt"
        off, size = ModelFile(str(pack)).section("dspark/gguf")
        convert.add_dspark(self.into_args(dspark=str(new_drafter), replace_dspark=True))
        with pack.open("r+b") as f:
            f.seek(off + size - 1)
            byte = f.read(1)
            f.seek(off + size - 1)
            f.write(bytes([byte[0] ^ 1]))
        corrupted = pack.read_bytes()
        live = ModelFile(str(pack))
        for name in live.names():
            self.assertTrue(live.verify(name), name)
        with self.assertRaises(SystemExit):
            convert.add_dspark(self.into_args(roll_back=True))
        self.assertEqual(pack.read_bytes(), corrupted)

    def test_attach_then_replace_dspark_rolls_back_in_order(self):
        self._attach_then_replace(legacy=False)

    def test_legacy_attach_then_replace_dspark_rolls_back_in_order(self):
        self._attach_then_replace(legacy=True)

    def _attach_then_replace(self, *, legacy):
        first = self.drafter()
        second = self.drafter(name="second.gguf", fill=b"\x13")
        convert.convert(self.args())
        pack = self.t / "out.basalt"
        original = pack.read_bytes()
        undo_a, undo_b = (str(self.t / name) for name in ("undo-a", "undo-b"))
        convert.add_dspark(self.into_args(dspark=str(first), undo_dir=undo_a))
        if legacy:
            (Path(undo_a) / "appended-header.bin").unlink()
        once = pack.read_bytes()
        convert.add_dspark(self.into_args(dspark=str(second), undo_dir=undo_b, replace_dspark=True))
        twice = pack.read_bytes()
        with self.assertRaises(SystemExit):
            convert.add_dspark(self.into_args(undo_dir=undo_a, roll_back=True))
        self.assertEqual(pack.read_bytes(), twice)
        convert.add_dspark(self.into_args(undo_dir=undo_b, roll_back=True))
        self.assertEqual(pack.read_bytes(), once)
        convert.add_dspark(self.into_args(undo_dir=undo_a, roll_back=True))
        self.assertEqual(pack.read_bytes(), original)

    def test_attach_undo_rejects_another_attachment_with_the_same_layout(self):
        convert.convert(self.args())
        pack = self.t / "out.basalt"
        first = self.drafter()
        convert.add_dspark(self.into_args(dspark=str(first)))
        convert.add_dspark(self.into_args(roll_back=True))
        other = self.drafter(fill=b"\x13")
        convert.add_dspark(self.into_args(dspark=str(other), undo_dir=str(self.t / "another")))
        current = pack.read_bytes()
        with self.assertRaises(SystemExit):
            convert.add_dspark(self.into_args(roll_back=True))
        self.assertEqual(pack.read_bytes(), current)

    def test_replace_dspark_rolls_back_in_order(self):
        first = self.drafter()
        second = self.drafter(name="second.gguf", fill=b"\x13")
        third = self.drafter(name="third.gguf", fill=b"\x29")
        convert.convert(self.args(dspark=str(first)))
        pack = self.t / "out.basalt"
        original = pack.read_bytes()
        undo_a, undo_b = (str(self.t / name) for name in ("undo-a", "undo-b"))
        convert.add_dspark(self.into_args(dspark=str(second), undo_dir=undo_a, replace_dspark=True))
        once = pack.read_bytes()
        convert.add_dspark(self.into_args(dspark=str(third), undo_dir=undo_b, replace_dspark=True))
        twice = pack.read_bytes()
        with self.assertRaises(SystemExit):
            convert.add_dspark(self.into_args(undo_dir=undo_a, roll_back=True))
        self.assertEqual(pack.read_bytes(), twice)
        convert.add_dspark(self.into_args(undo_dir=undo_b, roll_back=True))
        self.assertEqual(pack.read_bytes(), once)
        convert.add_dspark(self.into_args(undo_dir=undo_a, roll_back=True))
        self.assertEqual(pack.read_bytes(), original)

    def test_replace_dspark_resplit_copy_preserves_sections(self):
        old_drafter = self.drafter()
        new_drafter = self.drafter(name="corrected.gguf", fill=b"\x13")
        convert.convert(self.args(dspark=str(old_drafter)))
        pack = self.t / "out.basalt"
        convert.add_dspark(self.into_args(dspark=str(new_drafter), replace_dspark=True))
        replaced = ModelFile(str(pack))
        out = self.t / "resplit"
        out.mkdir()
        limit = 17 << 20
        parts = resplit(str(pack), str(out), limit)
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(Path(part).stat().st_size <= limit for part in parts))
        copied = ModelFile(parts[0])
        self.assertEqual(set(copied.names()), set(replaced.names()))
        for name in copied.names():
            self.assertTrue(copied.verify(name), name)
            self.assertEqual(copied.read(name), replaced.read(name), name)
        self.assertEqual(copied.read("dspark/gguf"), new_drafter.read_bytes())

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
        g.add(P + "embedding_length", 5120, "u32")
        g.add(P + "expert_count", N_EXPERT, "u32")
        g.add(P + "expert_used_count", 2, "u32")
        g.add(P + "embedding_length_per_layer_input", 256, "u32")
        g.add(P + "ple.layer_multipliers", [7, 11], "array:u64")
        g.add(P + "ple.head_offsets", [0, 2], "array:u64")
        g.add(P + "ple.head_vocab_sizes", [2, 3], "array:u64")
        g.add(P + "engram.vocab_size", 16, "u32")
        g.add(P + "engram.token_map", [0, 1, 2, 3], "array:u32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        for name in ("token_embd.weight", "output.weight"):
            g.add_raw(name, [5120, len(TOKENS)], "Q6_K", self.raw[name])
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
        convert.convert(self.args(gguf=[str(full)], dspark=str(d), out=str(self.t / "base.basalt")))
        short = self.t / "short-00001-of-00001.gguf"
        short.write_bytes(full.read_bytes()[:-len(self.raw["per_layer_token_embd.weight"])])
        convert.convert(
            self.args(gguf=[str(short)], sections_from=str(self.t / "base.basalt"), out=str(self.t / "new.basalt")))
        base, new = ModelFile(str(self.t / "base.basalt")), ModelFile(str(self.t / "new.basalt"))
        for n in ("engram", "dspark/gguf", "experts", "dense", "gguf"):
            self.assertEqual(new.read(n), base.read(n), n)
            self.assertTrue(new.verify(n), n)
        meta = json.loads(new.read("meta"))
        self.assertEqual(meta["dspark"], json.loads(base.read("meta"))["dspark"])
        self.assertEqual(set(meta["sections_from"]["copied"]), {"engram", "dspark/gguf"})

    def test_dspark_copy_checks_mask_and_layer_order(self):
        draft = self.t / "draft.gguf"
        base = self.t / "base.basalt"
        matching = self.write_model(self.t / "matching.gguf", dspark_target=(2, [0, 3]))

        # Keep the actual tensor shapes and use a single storage byte per row for pack I/O.
        with patch.object(deepseek41, "_dspark_geometry", side_effect=lambda t: (t.shape[0], 1)):
            write_fixture_header(
                draft, ("MXFP4",) * 3, changes={"fc.weight": ([10240, 5120], "BF16")}, payload=True)
            convert.convert(self.args(gguf=[str(matching)], dspark=str(draft), out=str(base)))
            for mask, layers, key in ((2, [0, 3], None), (1, [0, 3], "noise_token_id"),
                                      (2, [3, 0], "target_layers")):
                target = self.write_model(self.t / "target.gguf", dspark_target=(mask, layers))
                for dry in (True, False):
                    with self.subTest(mask=mask, layers=layers, dry=dry):
                        out = self.t / "copied.basalt"
                        args = self.args(gguf=[str(target)], sections_from=str(base), out=str(out), dry_run=dry)
                        if key is not None:
                            with self.assertRaisesRegex(SystemExit, rf"deepseek41\.dspark\.{key}"):
                                convert.convert(args)
                            with self.assertRaisesRegex(SystemExit, rf"deepseek41\.dspark\.{key}"):
                                convert.convert(self.args(gguf=[str(target)], dspark=str(draft),
                                                          out=str(out), dry_run=dry))
                            self.assertFalse(out.exists())
                        else:
                            convert.convert(args)
                            if not dry:
                                copied = ModelFile(str(out))
                                self.assertEqual(copied.read("dspark/gguf"), draft.read_bytes())
                                self.assertTrue(copied.verify("dspark/gguf"))
                                out.unlink()

    def test_into_validates_the_existing_target_before_writing(self):
        draft = self.t / "draft.gguf"
        with patch.object(deepseek41, "_dspark_geometry", side_effect=lambda t: (t.shape[0], 1)):
            write_fixture_header(draft, payload=True)
            for mask, layers, key in ((1, [0, 3], "noise_token_id"), (2, [3, 0], "target_layers"), (2, [0, 3], None)):
                with self.subTest(key=key):
                    pack = self.t / f"target-{mask}-{layers[0]}.basalt"
                    target = self.write_model(self.t / "target.gguf", dspark_target=(mask, layers))
                    convert.convert(self.args(gguf=[str(target)], out=str(pack)))
                    before = pack.read_bytes()
                    args = self.into_args(into=str(pack), dspark=str(draft))
                    if key:
                        with self.assertRaisesRegex(SystemExit, key):
                            convert.add_dspark(args)
                        self.assertFalse(Path(args.undo_dir).exists())
                    else:
                        convert.add_dspark(args)
                        self.assertTrue(ModelFile(str(pack)).verify("dspark/gguf"))
                        convert.add_dspark(self.into_args(into=str(pack), roll_back=True))
                    self.assertEqual(pack.read_bytes(), before)

    def test_invalid_target_fails_before_drafter_hash(self):
        draft = self.t / "draft.gguf"
        with patch.object(deepseek41, "_dspark_geometry", side_effect=lambda t: (t.shape[0], 1)):
            write_fixture_header(draft, payload=True)
            with patch.object(convert_splice.hashlib, "file_digest", side_effect=AssertionError("premature digest")):
                target = self.write_model(self.t / "bad.gguf", dspark_target=(2, [0, 3]), output_width=256)
                with self.assertRaisesRegex(SystemExit, "output.weight"):
                    convert.convert(self.args(gguf=[str(target)], dspark=str(draft)))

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


if __name__ == "__main__":
    unittest.main()
