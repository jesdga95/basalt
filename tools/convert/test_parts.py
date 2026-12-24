"""Tests for packs in parts (tools/model_file.py, tools/resplit.py): the greedy plan, the reader (one part, two parts, a
missing, a mismatched, a truncated and a non-first part), the split of an existing pack (copy and in place, and an
interrupted in-place one resumed), and the round trip back to one file, byte for byte.

    python3 -m unittest discover -s tools/convert -p 'test_parts.py'"""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_file as M  # noqa: E402
import resplit  # noqa: E402

MIB = 1 << 20
LIMIT = 16 * MIB       # two parts of the fixture's sections


def sections(seed=0):
    """Name -> bytes, in the order a converter writes them, with meta naming the tensors' sections."""
    def blob(n, tag):
        return (hashlib.sha256(bytes([seed]) + tag.encode()).digest() * (n // 32 + 1))[:n]
    meta = json.dumps({"name": f"t{seed}", "tensors": {"a": {"section": "engram", "offset": 0}, "b": {"offset": 0}}}).encode()
    return {"tokenizer/vocab.json": b"{}", "experts": blob(5 * MIB + 17, "e"), "experts.layout": b"# experts v3\n",
            "engram": blob(3 * MIB + 5, "g"), "gguf": blob(2 * MIB + 9, "f"), "vision/mmproj": blob(MIB + 1, "v"),
            "meta": meta}


def write_pack(path, secs):
    w = M.ModelWriter(str(path))
    try:
        for name, data in secs.items():
            w.add_bytes(name, data)
        w.close()
    except BaseException:
        w.f.close()
        raise


class Parts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.secs = sections()
        self.one = self.dir / "one" / "T.basalt"
        self.one.parent.mkdir()
        write_pack(self.one, self.secs)

    def tearDown(self):
        self.tmp.cleanup()

    def cut(self, name="two", limit=LIMIT):
        out = self.dir / name
        out.mkdir()
        return M.resplit(str(self.one), str(out), limit)

    def check_sections(self, first):
        m = M.ModelFile(first)
        self.assertEqual(m.names(), list(self.secs))
        for n, data in self.secs.items():
            self.assertEqual(m.read(n), data, n)
            self.assertTrue(m.verify(n), n)
        return m

    def test_plan_is_greedy_and_names_an_oversized_section(self):
        sizes = [("a", 2 * MIB), ("b", 2 * MIB), ("c", 2 * MIB)]
        self.assertEqual(M.plan_parts(sizes, 6 * MIB), [["a", "b"], ["c"]])
        self.assertEqual(M.plan_parts(sizes, 100 * MIB), [["a", "b", "c"]])
        with self.assertRaisesRegex(ValueError, "section b: 9437184 bytes"):
            M.plan_parts([("a", MIB), ("b", 9 * MIB)], 5 * MIB)
        # a glued pair counts as one: a and c share a part though b lies between
        self.assertEqual(M.plan_parts(sizes, 6 * MIB, glue={"a", "c"}), [["a", "c"], ["b"]])

    def test_glue_keeps_the_gguf_view_in_one_part(self):
        meta = self.secs["meta"]
        self.assertEqual(M.glue_names(meta, self.secs), {"gguf", "engram"})
        parts = M.plan_parts([(n, len(d)) for n, d in self.secs.items()], 10 * MIB, M.glue_names(meta, self.secs))
        part_of = {n: k for k, names in enumerate(parts) for n in names}
        self.assertEqual(part_of["gguf"], part_of["engram"])

    def test_one_file_is_a_one_part_pack(self):
        m = self.check_sections(str(self.one))
        self.assertEqual(m.parts, [str(self.one)])
        self.assertEqual(m.total_bytes, self.one.stat().st_size)

    def test_two_parts_read_back(self):
        files = self.cut()
        self.assertEqual([Path(f).name for f in files], ["T-01.basalt", "T-02.basalt"])
        m = self.check_sections(files[0])
        self.assertEqual(len(m.parts), 2)
        self.assertEqual(m.total_bytes, sum(Path(f).stat().st_size for f in files))
        self.assertEqual(set(m.part_of.values()), {0, 1})
        for n, k in m.part_of.items():
            self.assertEqual(m.at(n)[0], files[k])
        self.assertEqual(M.verify_all(files[0]), [])

    def test_versions(self):
        files = self.cut()
        for f in files:
            self.assertEqual(M.HEADER.unpack_from(Path(f).read_bytes()[:M.HEADER_BYTES], 0)[1], 3)
        self.assertEqual(M.HEADER.unpack_from(self.one.read_bytes()[:M.HEADER_BYTES], 0)[1], 2)   # one file: version 2 (#2872)
        raw2 = bytearray(self.one.read_bytes())
        raw2[8:12] = (2).to_bytes(4, "little")           # an existing version 2 pack still reads
        v2 = self.dir / "v2.basalt"
        v2.write_bytes(bytes(raw2))
        self.assertEqual(M.ModelFile(str(v2)).names(), list(self.secs))
        raw = bytearray(Path(files[0]).read_bytes()[:M.HEADER_BYTES])
        raw[8:12] = (2).to_bytes(4, "little")           # parts under version 2
        old = self.dir / "old-01.basalt"
        old.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            M.ModelFile(str(old))

    def test_part_two_is_not_part_one(self):
        files = self.cut()
        with self.assertRaisesRegex(ValueError, r"^T-02\.basalt: not part 1$"):
            M.ModelFile(files[1])

    def test_missing_part(self):
        files = self.cut()
        os.remove(files[1])
        with self.assertRaisesRegex(ValueError, r"^T-02\.basalt: missing$"):
            M.ModelFile(files[0])

    def test_part_of_another_pack(self):
        files = self.cut()
        other = self.dir / "other"
        other.mkdir()
        write_pack(self.dir / "other.basalt", sections(seed=1))
        o = M.resplit(str(self.dir / "other.basalt"), str(other), LIMIT)
        os.replace(o[1], files[1])
        with self.assertRaisesRegex(ValueError, r"^T-02\.basalt: not this pack$"):
            M.ModelFile(files[0])

    def test_truncated_part(self):
        files = self.cut()
        os.truncate(files[1], os.path.getsize(files[1]) - 4096)
        with self.assertRaisesRegex(ValueError, r"^T-02\.basalt: truncated$"):
            M.ModelFile(files[0])

    def test_a_section_over_the_part_size_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "section experts"):
            M.resplit(str(self.one), str(self.dir), 4 * MIB)
        M.ModelWriter.section_limit = 4 * MIB
        try:
            with self.assertRaisesRegex(ValueError, "section experts"):
                write_pack(self.dir / "w.basalt", self.secs)
        finally:
            M.ModelWriter.section_limit = None

    def test_in_place_equals_the_copy(self):
        copy = self.cut()
        work = self.dir / "work"
        work.mkdir()
        mine = work / "T.basalt"
        mine.write_bytes(self.one.read_bytes())
        files = M.split_in_place(str(mine), LIMIT)
        self.assertEqual([Path(f).name for f in files], ["T-01.basalt", "T-02.basalt"])
        self.assertFalse(mine.exists())
        self.assertFalse((work / "T.split").exists())
        for a, b in zip(copy, files):
            self.assertEqual(Path(a).read_bytes(), Path(b).read_bytes())
        self.check_sections(files[0])

    def test_in_place_trailing_empty_section_matches_resplit(self):
        limit = 7 * MIB
        cases = (
            ("only_empty", {"big": b"x" * (4 * MIB + 1), "empty": b""}),
            ("tail_empty", {"big": b"x" * (4 * MIB + 1), "tail": b"hello", "empty": b""}),
        )
        for label, secs in cases:
            with self.subTest(case=label):
                case_dir = self.dir / label
                src_dir, copy_dir, work_dir = case_dir / "src", case_dir / "copy", case_dir / "work"
                src_dir.mkdir(parents=True)
                copy_dir.mkdir()
                work_dir.mkdir()
                one = src_dir / "T.basalt"
                write_pack(one, secs)
                copy = M.resplit(str(one), str(copy_dir), limit)
                mine = work_dir / "T.basalt"
                mine.write_bytes(one.read_bytes())
                files = M.split_in_place(str(mine), limit)
                self.assertEqual([Path(f).name for f in files], ["T-01.basalt", "T-02.basalt"])
                for a, b in zip(copy, files):
                    self.assertEqual(Path(a).read_bytes(), Path(b).read_bytes())
                m = M.ModelFile(files[0])
                for name, data in secs.items():
                    self.assertEqual(m.read(name), data)

    def test_in_place_small_chunks_and_resume_after_a_crash(self):
        copy = self.cut()
        mine = self.dir / "w" / "T.basalt"
        mine.parent.mkdir()
        mine.write_bytes(self.one.read_bytes())
        real = M._chunk_read_back
        calls = []

        def crash(*a):
            calls.append(a)
            if len(calls) == 3:
                raise OSError("power cut")
            return real(*a)

        with mock.patch.object(M, "_chunk_read_back", crash):
            with self.assertRaises(OSError):
                M.split_in_place(str(mine), LIMIT, chunk=MIB)
        self.assertTrue((mine.parent / "T.split").exists())
        files = M.split_in_place(str(mine), LIMIT, chunk=MIB)
        for a, b in zip(copy, files):
            self.assertEqual(Path(a).read_bytes(), Path(b).read_bytes())

    def test_in_place_excludes_append_and_undo_during_snapshot_and_copy(self):
        pack = str(self.one)
        layer = self.dir / "draft.raw"
        layer.write_bytes(b"draft")
        undo = str(self.dir / "undo")
        M.append_section(pack, "draft", str(layer), self.secs["meta"], undo)
        M.undo_append(pack, undo)
        original = self.one.read_bytes()
        competing_undo = self.dir / "competing-undo"
        read_at = M._read_at
        attempted = []

        def compete(f, offset, size):
            phase = "copy" if self.one.with_suffix(".split").exists() else "snapshot"
            if phase not in attempted:
                attempted.append(phase)
                with self.assertRaises(BlockingIOError):
                    M.append_section(pack, "draft", str(layer), b"{}", str(competing_undo))
                with self.assertRaises(BlockingIOError):
                    M.undo_append(pack, undo)
                self.assertFalse(competing_undo.exists())
                self.assertEqual(self.one.read_bytes(), original)
                self.assertEqual(M.verify_all(pack), [])
            return read_at(f, offset, size)

        with mock.patch.object(M, "_read_at", side_effect=compete):
            files = M.split_in_place(pack, LIMIT)
        self.assertEqual(attempted, ["snapshot", "copy"])
        self.check_sections(files[0])

    def test_append_and_undo_exclude_in_place_split(self):
        pack = str(self.one)
        layer = self.dir / "draft.raw"
        layer.write_bytes(b"draft")
        undo = str(self.dir / "undo")
        original = self.one.read_bytes()
        sync = M._sync
        attempted = []

        def compete(f):
            if f.name == pack and not attempted:
                attempted.append(True)
                with self.assertRaises(BlockingIOError):
                    M.split_in_place(pack, LIMIT)
                self.assertEqual(set(self.one.parent.iterdir()), {self.one})
            sync(f)

        with mock.patch.object(M, "_sync", side_effect=compete):
            M.append_section(pack, "draft", str(layer), self.secs["meta"], undo)
            self.assertTrue(attempted)
            self.assertEqual(M.verify_all(pack), [])
            attempted.clear()
            M.undo_append(pack, undo)
            self.assertTrue(attempted)
        self.assertEqual(self.one.read_bytes(), original)
        self.assertEqual(M.verify_all(pack), [])

    def test_in_place_resume_after_final_header_or_rename(self):
        pack = str(self.one)
        journal = self.one.with_suffix(".split")
        first = self.one.with_name("T-01.basalt")
        sync_dir = M._sync_dir

        def interrupt_after_rename(folder):
            if first.exists():
                raise OSError("interrupted after rename")
            sync_dir(folder)

        with mock.patch.object(M.os, "rename", side_effect=OSError("interrupted before rename")):
            with self.assertRaisesRegex(OSError, "before rename"):
                M.split_in_place(pack, LIMIT)
        self.assertTrue(self.one.exists())
        self.assertTrue(journal.exists())
        with mock.patch.object(M, "_sync_dir", side_effect=interrupt_after_rename):
            with self.assertRaisesRegex(OSError, "after rename"):
                M.split_in_place(pack, LIMIT)
        self.assertFalse(self.one.exists())
        self.assertTrue(journal.exists())
        original_journal = journal.read_text()
        other = self.dir / "other.basalt"
        write_pack(other, sections(seed=1))
        stale = json.loads(original_journal)
        stale["header"] = M._read_head(str(other)).hex()
        journal.write_text(json.dumps(stale))
        with self.assertRaisesRegex(ValueError, "belongs to another split"):
            M.split_in_place(pack, LIMIT)
        self.assertEqual(json.loads(journal.read_text()), stale)
        journal.write_text(original_journal)
        files = M.split_in_place(pack, LIMIT)
        self.assertFalse(journal.exists())
        self.check_sections(files[0])

    def test_in_place_refuses_to_move_part_one_sections(self):
        mine = self.dir / "appended.basalt"
        meta = json.dumps({"padding": "x" * (6 * MIB)}).encode()
        write_pack(mine, {"experts": b"e" * MIB, "meta": meta})
        layer = self.dir / "mtp.raw"
        layer.write_bytes(b"m" * (2 * MIB))
        M.append_section(str(mine), "mtp", str(layer), meta, str(self.dir / "undo"))
        original = mine.read_bytes()
        original_files = set(self.dir.iterdir())
        cases = ((9_500_000, r"part 1 would move section mtp.*--out", 2),
                 (13 * MIB, r"above the .*byte limit.*--out", 1))
        for limit, error, count in cases:
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, error):
                    M.split_in_place(str(mine), limit)
                self.assertEqual(set(self.dir.iterdir()), original_files)
                self.assertEqual(mine.read_bytes(), original)
                self.assertEqual(M.verify_all(str(mine)), [])

                with tempfile.TemporaryDirectory() as copied:
                    files = M.resplit(str(mine), copied, limit)
                    self.assertEqual(len(files), count)
                    self.assertTrue(all(Path(path).stat().st_size <= limit for path in files))
                    self.assertEqual(M.verify_all(files[0]), [])

    def test_in_place_refuses_a_mismatched_readback(self):
        mine = self.dir / "w" / "T.basalt"
        mine.parent.mkdir()
        mine.write_bytes(self.one.read_bytes())
        layer = self.dir / "draft.raw"
        layer.write_bytes(b"draft")
        undo = str(self.dir / "undo")
        M.append_section(str(mine), "draft", str(layer), self.secs["meta"], undo)
        M.undo_append(str(mine), undo)
        with mock.patch.object(M, "_chunk_read_back", lambda *a: b"x"):
            with self.assertRaisesRegex(IOError, "is not shortened"):
                M.split_in_place(str(mine), LIMIT)
        competing_undo = self.dir / "competing-undo"
        with self.assertRaisesRegex(ValueError, "resume the in-place split"):
            M.append_section(str(mine), "draft", str(layer), b"{}", str(competing_undo))
        with self.assertRaisesRegex(ValueError, "resume the in-place split"):
            M.undo_append(str(mine), undo)
        self.assertFalse(competing_undo.exists())
        self.assertEqual(mine.read_bytes(), self.one.read_bytes())
        self.assertEqual(M.verify_all(str(mine)), [])
        self.check_sections(M.split_in_place(str(mine), LIMIT)[0])

    def test_round_trip_is_byte_identical(self):
        files = self.cut()
        back = self.dir / "back"
        back.mkdir()
        joined = M.resplit(files[0], str(back), 10**12)
        self.assertEqual([Path(j).name for j in joined], ["T.basalt"])
        self.assertEqual(Path(joined[0]).read_bytes(), self.one.read_bytes())
        again = self.dir / "again"
        again.mkdir()
        files3 = M.resplit(joined[0], str(again), 9 * MIB)
        self.assertGreaterEqual(len(files3), 3)
        m = self.check_sections(files3[0])
        self.assertEqual({n: m.sections[n][2] for n in m.names()},
                         {n: hashlib.sha256(d).digest() for n, d in self.secs.items()})

    def test_command(self):
        out = self.dir / "cli"
        out.mkdir()
        self.assertEqual(resplit.main([str(self.one), "--out", str(out), "--max-part-gb", "1"]), 0)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["T.basalt"])
        out2 = self.dir / "cli2"
        out2.mkdir()
        self.assertEqual(resplit.main([str(self.one), "--out", str(out2), "--max-part-gb", "0.0168"]), 0)
        self.assertEqual(sorted(p.name for p in out2.iterdir()), ["T-01.basalt", "T-02.basalt"])

    def test_converter_cuts_its_output_over_max_part_gb(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import convert
        out = self.dir / "conv" / "T.basalt"
        out.parent.mkdir()
        out.write_bytes(self.one.read_bytes())
        try:
            convert._PART_CUT = (str(out), 10**12)
            self.assertEqual(convert.cut_into_parts(), [])
            self.assertTrue(out.exists())
            convert._PART_CUT = (str(out), LIMIT)
            files = convert.cut_into_parts()
        finally:
            convert._PART_CUT = None
        self.assertEqual([Path(f).name for f in files], ["T-01.basalt", "T-02.basalt"])
        self.check_sections(files[0])

    def test_append_refuses_parts(self):
        files = self.cut()
        with self.assertRaisesRegex(ValueError, "several parts"):
            M.append_section(files[0], "x", str(self.one), b"{}", str(self.dir / "undo"))

    def test_one_file_readers_refuse_parts(self):
        files = self.cut()
        with self.assertRaisesRegex(ValueError, "reads one file"):
            M.ModelFile(files[0], one_file=True)


if __name__ == "__main__":
    unittest.main()
