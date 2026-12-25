"""A tiny synthetic deepseek41 GGUF converted end to end: sections, meta, expert layout and the Engram section."""
import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import convert_job  # noqa: E402
import convert_splice  # noqa: E402
import gguf_writer  # noqa: E402
import model_file  # noqa: E402
import verify_pack  # noqa: E402
from arch import deepseek41  # noqa: E402
from arch.deepseek41 import check_dspark, check_dspark_tensors  # noqa: E402
from gguf_reader import GGUFFile, TensorInfo  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import SECTION_ALIGN, ModelFile  # noqa: E402
from model_sections import ConvertError  # noqa: E402

N_EXPERT, N_LAYERS, ROWS = 4, 2, 5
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

    def write_model(self, path, table_type="IQ4_NL", dspark_target=None):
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
        if dspark_target is not None:
            mask, layers = dspark_target
            g.add(P + "embedding_length", 5120, "u32")
            g.add(P + "block_count", 4, "u32")
            g.add(P + "dspark.noise_token_id", mask, "u32")
            g.add(P + "dspark.target_layers", layers, "array:i32")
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

    def drafter(self, fc="Q8_0"):
        g = GGUFWriter()
        g.add("general.architecture", "dflash")
        g.add("dflash.block_count", 3, "u32")
        g.add_raw("fc.weight", [32, 2], fc, b"\7" * (68 if fc == "Q8_0" else 128))
        g.add_f32("enc.output_norm.weight", np.arange(64, dtype=np.float32))
        return g.write(self.t / "dspark.gguf")

    def _tiny_dspark_preflight(self):
        # The small pack tests exercise section I/O. DSparkValidationTest uses the real tensor geometry.
        return patch.object(deepseek41, "check_dspark")

    def _convert_with_tiny_dspark(self, args):
        with self._tiny_dspark_preflight():
            convert.convert(args)

    def test_dspark_becomes_its_own_section(self):
        d = self.drafter()
        source = convert.source_record(d)
        self._convert_with_tiny_dspark(self.args(dspark=str(d)))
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
                self._convert_with_tiny_dspark(self.args(dspark=str(draft), force=True))
        self.assertEqual(out.read_bytes(), b"previous output")
        self.assertFalse(list(self.t.glob(f".{out.name}.*.partial")))

    def test_dspark_dry_run_plans_the_section_without_hashing_the_full_input(self):
        draft = self.drafter()
        before = set(self.t.iterdir())
        stdout = io.StringIO()
        with (patch.object(convert_splice.hashlib, "file_digest", side_effect=AssertionError("unexpected full digest")),
              patch.object(convert.S, "stage_pack", side_effect=AssertionError("unexpected staging")),
              contextlib.redirect_stdout(stdout)):
            self._convert_with_tiny_dspark(self.args(dspark=str(draft), dry_run=True))
        self.assertRegex(stdout.getvalue(), rf"(?m)^ +dspark/gguf +\d+ +{draft.stat().st_size}$")
        self.assertEqual(set(self.t.iterdir()), before)

    def test_no_dspark_means_no_section_and_no_meta(self):
        convert.convert(self.args())
        m = ModelFile(str(self.t / "out.basalt"))
        self.assertNotIn("dspark/gguf", m.names())
        self.assertNotIn("dspark", json.loads(m.read("meta")))

    def test_foreign_or_incomplete_dspark_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "architecture is not dflash"):
            convert.convert(self.args(dspark=str(self.gguf)))
        draft = self.drafter()
        with self.assertRaisesRegex(SystemExit, "dflash.embedding_length"):
            convert.convert(self.args(dspark=str(draft)))
        convert.convert(self.args())
        with self.assertRaisesRegex(SystemExit, "dflash.embedding_length"):
            convert.add_dspark(self.into_args(dspark=str(draft)))
        self.assertFalse((self.t / "undo").exists())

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
        pack = self.t / "out.basalt"
        original = pack.read_bytes()
        with patch.object(convert_splice, "dspark_source") as preflight:
            with self.assertRaisesRegex(SystemExit, "already has a dspark/gguf section"):
                convert.add_dspark(self.into_args(dspark=str(d)))
            preflight.assert_not_called()
        self.assertEqual(pack.read_bytes(), original)
        self.assertFalse((self.t / "undo").exists())

    def test_adding_refuses_corrupt_target_metadata_before_draft_preflight(self):
        convert.convert(self.args())
        pack = self.t / "out.basalt"
        offset, _ = ModelFile(str(pack)).section("meta")
        with pack.open("r+b") as f:
            f.seek(offset)
            f.write(b"[")
        with patch.object(convert_splice, "dspark_source") as preflight:
            with self.assertRaisesRegex(SystemExit, "section meta does not match its SHA-256"):
                convert.add_dspark(self.into_args(dspark=str(self.t / "draft.gguf")))
            preflight.assert_not_called()
        self.assertFalse((self.t / "undo").exists())

    def test_adding_reports_a_split_started_after_checking_the_journal(self):
        convert.convert(self.args())
        pack = self.t / "out.basalt"
        journal = Path(model_file.split_journal(str(pack)))

        def open_during_split(path, *, one_file):
            self.assertFalse(journal.exists())
            journal.touch()
            with pack.open("r+b") as f:
                f.truncate(SECTION_ALIGN)
            return ModelFile(path, one_file=one_file)

        with patch.object(convert_job, "ModelFile", side_effect=open_during_split):
            with self.assertRaisesRegex(SystemExit, "finish the active split"):
                convert.add_dspark(self.into_args(dspark=str(self.t / "draft.gguf")))
        self.assertFalse((self.t / "undo").exists())

    def test_append_detects_changed_drafter_before_committing(self):
        draft = self.drafter()
        pack = self.t / "out.basalt"
        convert.convert(self.args())
        initial = pack.read_bytes()
        original = draft.read_bytes()
        append = model_file.append_section
        for extra in (b"", b"more"):
            with self.subTest(extra=extra):
                pack.write_bytes(initial)
                replacement = self.t / "other.gguf"
                replacement.write_bytes(bytes(len(original)) + extra)
                draft.write_bytes(original)

                def change_input(*args, **kwargs):
                    replacement.replace(draft)
                    return append(*args, **kwargs)

                options = self.into_args(dspark=str(draft), undo_dir=str(self.t / f"undo-{len(extra)}"))
                with self._tiny_dspark_preflight(), patch.object(convert_splice, "append_section", change_input):
                    with self.assertRaisesRegex(SystemExit, "changed"):
                        convert_splice.add_dspark(options)
                self.assertEqual(pack.read_bytes(), initial)

    def test_append_refuses_a_different_base_after_preflight(self):
        draft = self.drafter()
        pack = self.t / "out.basalt"
        convert.convert(self.args())
        other = self.t / "other.basalt"
        convert.convert(self.args(out=str(other), name="other"))
        expected = other.read_bytes()
        self.assertNotEqual(pack.read_bytes(), expected)

        def replace_pack(*args, **kwargs):
            other.replace(pack)
            return model_file.append_section(*args, **kwargs)

        with self._tiny_dspark_preflight(), patch.object(convert_splice, "append_section", replace_pack):
            with self.assertRaisesRegex(SystemExit, "changed"):
                convert_splice.add_dspark(self.into_args(dspark=str(draft)))
        self.assertEqual(pack.read_bytes(), expected)
        self.assertFalse((self.t / "undo").exists())

    def test_append_reports_its_own_commit_if_another_drafter_takes_its_place(self):
        draft = self.drafter()
        pack = self.t / "out.basalt"
        convert.convert(self.args())
        replacement = self.t / "replacement.gguf"
        replacement.write_bytes(draft.read_bytes() + b"\0" * SECTION_ALIGN)
        original_meta = json.loads(ModelFile(str(pack)).read("meta"))
        output = io.StringIO()
        attached_bytes = None

        def append_then_replace(path, name, src, meta, undo, **kwargs):
            nonlocal attached_bytes
            committed = model_file.append_section(path, name, src, meta, undo, **kwargs)
            attached_bytes = pack.stat().st_size
            model_file.undo_append(path, undo)
            original_meta["dspark"] = convert_splice.dspark_record(replacement.stat().st_size)
            model_file.append_section(path, name, str(replacement), json.dumps(original_meta).encode(),
                                      str(self.t / "other-undo"))
            return committed

        with self._tiny_dspark_preflight(), patch.object(convert_splice, "append_section", append_then_replace), \
                contextlib.redirect_stdout(output):
            convert_splice.add_dspark(self.into_args(dspark=str(draft)))
        current = ModelFile(str(pack))
        self.assertEqual(current.read("dspark/gguf"), replacement.read_bytes())
        self.assertNotEqual(attached_bytes, current.total_bytes)
        self.assertIn(f"is {attached_bytes} bytes, {len(current.names())} sections", output.getvalue())

    def test_append_handles_missing_and_duplicate_source_records(self):
        draft = self.drafter()
        record = convert_splice.source_record(draft)
        for key, sources in (("absent", None), ("duplicate", [record]), ("malformed", [True])):
            with self.subTest(key=key):
                path = self.t / f"{key}.basalt"
                meta = {"arch": "deepseek41", "gguf_kv": {"tokenizer.ggml.tokens": TOKENS}}
                if sources is not None:
                    meta["sources"] = sources
                writer = model_file.ModelWriter(str(path))
                writer.add_bytes("meta", json.dumps(meta).encode())
                writer.close()
                options = self.into_args(into=str(path), dspark=str(draft), undo_dir=str(self.t / key))
                with self._tiny_dspark_preflight():
                    if key == "malformed":
                        with self.assertRaisesRegex(SystemExit, "sources"):
                            convert_splice.add_dspark(options)
                        self.assertFalse((self.t / key).exists())
                        continue
                    convert_splice.add_dspark(options)
                self.assertEqual(json.loads(ModelFile(str(path)).read("meta"))["sources"], [record])

    def test_error_zeroing_the_old_meta_restores_the_original_pack(self):
        draft = self.drafter()
        pack = self.t / "out.basalt"
        convert.convert(self.args())
        before = pack.read_bytes()
        old_meta = ModelFile(str(pack)).section("meta")
        write_zeros = model_file._write_zeros

        def fail_zeroing(f, n):
            if (f.tell(), n) == old_meta:
                f.write(b"\0")
                raise OSError("old metadata write failed")
            write_zeros(f, n)

        with self._tiny_dspark_preflight(), patch.object(model_file, "_write_zeros", fail_zeroing):
            with self.assertRaisesRegex(SystemExit, "old metadata write failed"):
                convert_splice.add_dspark(self.into_args(dspark=str(draft)))
        self.assertEqual(pack.read_bytes(), before)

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
        self._convert_with_tiny_dspark(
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
            DSparkValidationTest.write_fixture_header(draft, payload=True)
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
                            self.assertFalse(out.exists())
                        else:
                            convert.convert(args)
                            if not dry:
                                copied = ModelFile(str(out))
                                self.assertEqual(copied.read("dspark/gguf"), draft.read_bytes())
                                self.assertTrue(copied.verify("dspark/gguf"))
                                out.unlink()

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
        return self.write_fixture_header(self.draft, types, changes, metadata, duplicate)

    @staticmethod
    def write_fixture_header(path, types=("IQ2_XXS",) * 3, changes=None, metadata=None, duplicate=None, *, payload=False):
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

        def tensor_bytes(t):
            ty = gguf_writer.TYPE_IDS[t.type_name]
            info = TensorInfo(t.name, t.shape, ty, t.type_name, 0)
            block, size = deepseek41._dspark_geometry(info) or (1, 1)
            return max(1, info.elements // block) * size

        with patch.object(gguf_writer._Tensor, "nbytes", tensor_bytes):
            head = next(g.chunks())
            path.write_bytes(head)
            if payload:
                with path.open("r+b") as f:
                    f.truncate(len(head) + sum((tensor_bytes(t) + 31) // 32 * 32 for t in g.tensors))
        return GGUFFile(path)

    def test_preflight_reads_the_header_fingerprint_and_digest_from_one_open(self):
        header = self.write_header()
        payload = bytes(range(256))
        original = self.draft.read_bytes() + payload
        self.draft.write_bytes(original)
        edge = 64
        target = {"tokenizer.ggml.tokens": TOKENS}
        with (patch.object(Path, "open", autospec=True, side_effect=Path.open) as open_file,
              patch.object(deepseek41, "check_dspark_tensors") as validate,
              patch.object(convert_job, "FINGERPRINT_BYTES", edge)):
            record, digest = convert_splice.dspark_source(self.draft, target)
        open_file.assert_called_once_with(self.draft, "rb")
        validate.assert_called_once()
        parsed, target_kv = validate.call_args.args
        self.assertEqual(parsed.metadata, header.metadata)
        self.assertEqual(parsed.tensors, header.tensors)
        self.assertEqual(target_kv, target)
        self.assertEqual(validate.call_args.kwargs, {"available": len(payload)})
        self.assertEqual(record, {
            "path": self.draft.name,
            "size": len(original),
            "fingerprint_sha256_first_last_64mib_and_size": hashlib.sha256(
                original[:edge] + original[-edge:] + struct.pack("<Q", len(original))).hexdigest(),
        })
        self.assertEqual(digest, hashlib.sha256(original).digest())

    def test_accepts_mxfp4_iq2_and_per_stage_mixed_formats(self):
        for types in (("MXFP4",) * 3, ("IQ2_XXS",) * 3, ("MXFP4", "IQ2_XXS", "MXFP4")):
            with self.subTest(types=types):
                g = self.write_header(types)
                check_dspark_tensors(g, {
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
                with self.assertRaisesRegex(ConvertError, field):
                    check_dspark_tensors(g)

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
            with self.subTest(field=field), self.assertRaisesRegex(ConvertError, diagnostic):
                check_dspark_tensors(g, {field: value})

    def test_alignment_controls(self):
        for value in ((0, "u32"), (32, "i32")):
            with self.subTest(value=value):
                g = self.write_header(metadata={"general.alignment": value})
                self.assertEqual(g.alignment, 32)
                check_dspark_tensors(g)

    def test_matches_ordered_string_vocabularies(self):
        key = "tokenizer.ggml.tokens"
        pad = [*TOKENS[:2], "[PAD2]", "[PAD3]"]
        reserved = [*TOKENS[:2], "<|reserved_token_2|>", "<|reserved_token_3|>"]
        for draft, target in ((TOKENS, TOKENS), (pad, reserved), (reserved, pad)):
            with self.subTest(draft=draft, target=target):
                g = self.write_header(metadata={key: (draft, "array:string")})
                check_dspark_tensors(g, {key: target})

        for draft, target in (
            ([TOKENS[1], TOKENS[0], *TOKENS[2:]], TOKENS),
            ([*pad[:2], pad[3], pad[2]], reserved),
        ):
            with self.subTest(draft=draft, target=target):
                g = self.write_header(metadata={key: (draft, "array:string")})
                with self.assertRaisesRegex(ConvertError, "drafter vocabulary.*target vocabulary"):
                    check_dspark_tensors(g, {key: target})

        g = self.write_header(metadata={key: ([0, 1, 2, 3], "array:u32")})
        with self.assertRaisesRegex(ConvertError, "drafter vocabulary.*string"):
            check_dspark_tensors(g, {key: TOKENS})

    def test_pack_preflight_requires_a_target_vocabulary(self):
        key = "tokenizer.ggml.tokens"
        self.write_header()
        for kv in ({}, {key: []}, {key: [0, "b", "c", "d"]}, {key: "abcd"}):
            with self.subTest(kv=kv), self.assertRaisesRegex(ConvertError, "target vocabulary"):
                check_dspark(self.draft, deepseek41.dspark_target({"gguf_kv": kv}))
        with self.assertRaisesRegex(ConvertError, "truncated payload"):
            check_dspark(self.draft, deepseek41.dspark_target({"gguf_kv": {key: TOKENS}}))

    def test_pack_geometry_takes_precedence_over_the_gguf_header(self):
        kv = {"tokenizer.ggml.tokens": TOKENS, "deepseek41.block_count": 4, "deepseek41.embedding_length": 5120}
        for key, value, reason in (("block_count", 3, "block count"), ("embedding_length", 2048, "embedding_length")):
            target = deepseek41.dspark_target({"gguf_kv": kv, "geometry": {key: value}})
            with self.subTest(key=key), self.assertRaisesRegex(ConvertError, reason):
                check_dspark_tensors(self.write_header(), target)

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
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ConvertError, diagnostic):
                check_dspark_tensors(self.write_header(changes={name: value}))

    def test_rejects_duplicate_tensors_and_truncated_payload(self):
        g = self.write_header(duplicate="enc.output_norm.weight")
        with self.assertRaisesRegex(ConvertError, "duplicate tensor enc.output_norm.weight"):
            check_dspark_tensors(g)
        self.write_header()
        with self.assertRaisesRegex(ConvertError, "truncated payload"):
            check_dspark(self.draft)

    def test_tensors_may_be_out_of_order_but_must_not_overlap(self):
        g = self.write_header()
        available = max(t.offset + t.expected_bytes() for t in g.tensors) + 32
        g.tensors.reverse()
        check_dspark_tensors(g, available=available)
        gate = g.find("blk.0.ffn_gate_exps.weight")[0]
        up = g.find("blk.0.ffn_up_exps.weight")[0]
        for delta in (0, 32):
            with self.subTest(delta=delta):
                up.offset = gate.offset + delta
                with self.assertRaisesRegex(ConvertError, r"ffn_gate_exps\.weight overlaps tensor blk\.0\.ffn_up_exps\.weight"):
                    check_dspark_tensors(g, available=available)

    def test_embedded_header_and_payload_stay_within_the_section(self):
        prefix = b"x" * 123
        pack = self.draft.with_suffix(".basalt")
        with patch.object(deepseek41, "_dspark_geometry", side_effect=lambda t: (t.shape[0], 1)):
            g = self.write_fixture_header(self.draft, payload=True)
            data = self.draft.read_bytes()
            pack.write_bytes(prefix + data)
            check_dspark(pack, section=(len(prefix), len(data)))
            with self.assertRaisesRegex(ConvertError, "truncated GGUF header in section"):
                check_dspark(pack, section=(len(prefix), 25))
            with self.assertRaisesRegex(ConvertError, "truncated payload"):
                check_dspark(pack, section=(len(prefix), g.data_start))

    def test_rejects_duplicate_gguf_metadata_keys(self):
        duplicate = "dflash.block_extra"
        self.write_header(metadata={duplicate: (4, "u32")})
        head = self.draft.read_bytes().replace(duplicate.encode(), b"dflash.block_count", 1)
        self.draft.write_bytes(head)
        with self.assertRaisesRegex(ConvertError, "duplicate GGUF metadata key dflash.block_count"):
            check_dspark(self.draft)

    def test_gguf_metadata_array_length_boundary(self):
        key = b"test.array"
        prefix = struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, len(key)) + key + struct.pack("<II", 9, 0)
        limit = 1 << 24

        class ArrayHeader(io.BytesIO):
            def read(self, size=-1):
                if self.tell() == len(prefix) + 8:
                    raise EOFError("reading array payload")
                return super().read(size)

        with self.assertRaisesRegex(EOFError, "reading array payload"):
            GGUFFile(self.draft, stream=ArrayHeader(prefix + struct.pack("<Q", limit)))
        with self.assertRaisesRegex(ValueError, "implausible array length"):
            GGUFFile(self.draft, stream=ArrayHeader(prefix + struct.pack("<Q", limit + 1)))


if __name__ == "__main__":
    unittest.main()
