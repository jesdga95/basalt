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

    def test_split_and_append_exclude_each_other(self):
        path = str(self.one)
        with M._append_file(path), self.assertRaises(OSError):
            M.split_in_place(path, LIMIT, chunk=MIB)
        self.assertFalse(self.one.with_suffix(".split").exists())
        draft = self.dir / "draft"
        draft.write_bytes(b"draft")
        undo = self.dir / "undo"
        read_back = M._chunk_read_back

        def append():
            with self.assertRaises(OSError):
                M.append_section(path, "draft", str(draft), b"{}", str(undo))
            self.assertFalse(undo.exists())

        def interrupt(*args):
            read_back(*args)
            append()
            raise OSError("interrupted after readback")

        with mock.patch.object(M, "_chunk_read_back", interrupt), self.assertRaisesRegex(OSError, "interrupted after"):
            M.split_in_place(path, LIMIT, chunk=MIB)
        append()  # No writer is active, but a resumable split owns the original header.
        files = M.split_in_place(path, LIMIT, chunk=MIB)
        self.check_sections(files[0])

    def test_interruption_before_part_header_is_written(self):
        header = M.PartPlan.header

        def crash(plan, k):
            if k == 1:
                raise OSError("interrupted")
            return header(plan, k)

        with mock.patch.object(M.PartPlan, "header", crash), self.assertRaisesRegex(OSError, "interrupted"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.check_sections(str(self.one))
        self.assertFalse((self.one.parent / "T-02.basalt").exists())
        first = self.one.with_name("T-01.basalt")
        first.write_bytes(b"unrelated")
        with self.assertRaises(FileExistsError):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertEqual(first.read_bytes(), b"unrelated")
        self.check_sections(str(self.one))
        first.unlink()
        files = M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.check_sections(files[0])

    @unittest.skipUnless(sys.platform == "linux", "Linux rename fallback")
    def test_resume_after_link_before_unlink(self):
        import ctypes
        import errno
        unlink = os.unlink
        first = self.one.with_name("T-01.basalt")

        def crash(path):
            if Path(path) == self.one:
                raise OSError("interrupted")
            unlink(path)

        with mock.patch.object(ctypes, "CDLL") as libc, mock.patch.object(os, "unlink", crash):
            libc.return_value.renameat2.return_value = -1
            with mock.patch.object(ctypes, "get_errno", return_value=errno.EINVAL):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertTrue(self.one.samefile(first))
        self.check_sections(M.split_in_place(str(self.one), LIMIT)[0])
        self.assertFalse(self.one.exists())
        self.assertFalse(self.one.with_suffix(".split").exists())

    def limit_header_write(self, interrupt=False):
        def substitute(path, *args, **kwargs):
            f = open(path, *args, **kwargs)
            if Path(path) == self.one and f.mode == "rb+":
                write = f.write

                def limited(data):
                    n = write(data[:40])
                    if interrupt:
                        raise OSError("power cut")
                    return n

                f.write = limited
            return f

        return mock.patch.object(M, "open", substitute, create=True)

    def test_short_final_write(self):
        with self.limit_header_write():
            files = M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.check_sections(files[0])

    def test_failed_first_header_readback_keeps_journal(self):
        read = M._chunk_read_back

        def mismatch(path, off, size, buf):
            if Path(path) == self.one and off == 0:
                return b""
            return read(path, off, size, buf)

        with mock.patch.object(M, "_chunk_read_back", mismatch):
            for _ in range(2):
                with self.assertRaisesRegex(OSError, "read back"):
                    M.split_in_place(str(self.one), LIMIT, chunk=MIB)
                self.assertTrue(self.one.exists())
                self.assertTrue(self.one.with_suffix(".split").exists())
        self.check_sections(M.split_in_place(str(self.one), LIMIT, chunk=MIB)[0])

    def test_resume_retries_first_header_sync_before_readback(self):
        sync = M._sync
        original = M._read_head(str(self.one))

        def fail_header_sync(f):
            if Path(f.name) == self.one and M._read_head(f.name) != original:
                raise OSError("header sync failed")
            sync(f)

        with mock.patch.object(M, "_sync", fail_header_sync):
            with self.assertRaisesRegex(OSError, "header sync failed"):
                M.split_in_place(str(self.one), LIMIT, chunk=MIB)
            with mock.patch.object(M, "_check_first_header") as check:
                with self.assertRaisesRegex(OSError, "header sync failed"):
                    M.split_in_place(str(self.one), LIMIT, chunk=MIB)
                check.assert_not_called()
        self.assertTrue(self.one.exists())
        self.assertTrue(self.one.with_suffix(".split").exists())
        self.check_sections(M.split_in_place(str(self.one), LIMIT, chunk=MIB)[0])

    @unittest.skipUnless(os.name == "posix", "POSIX journal locking")
    def test_journal_locked_until_removal(self):
        import fcntl
        remove = os.remove

        def check_lock(path):
            with open(path, "rb") as other, self.assertRaises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            remove(path)

        with mock.patch.object(os, "remove", check_lock):
            self.check_sections(M.split_in_place(str(self.one), LIMIT, chunk=MIB)[0])
        self.assertFalse(self.one.with_suffix(".split").exists())

    def test_resume_out_of_order_header_sectors(self):
        old = M._read_head(str(self.one))
        with mock.patch.object(M, "_finish_header", side_effect=OSError("cut")) as finish:
            with self.assertRaisesRegex(OSError, "cut"):
                M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        expected = finish.call_args.args[1]
        self.assertNotEqual(old[512:], expected[512:])
        with self.one.open("r+b") as f:
            f.seek(512)
            f.write(expected[512:])
        self.check_sections(M.split_in_place(str(self.one), LIMIT, chunk=MIB)[0])

    def test_resume_torn_first_header(self):
        with self.limit_header_write(True), self.assertRaisesRegex(OSError, "power cut"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        journal = self.one.with_suffix(".split")
        self.assertTrue(journal.exists())
        torn = self.one.read_bytes()
        self.one.write_bytes(b"X" + torn[1:])
        with self.assertRaisesRegex(ValueError, "another split"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertEqual(self.one.read_bytes(), b"X" + torn[1:])
        self.one.write_bytes(torn[:-1] + bytes([torn[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "damaged section"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertEqual(M._read_head(str(self.one)), torn[:M.HEADER_BYTES])
        self.assertTrue(journal.exists())
        self.one.write_bytes(torn)
        self.check_sections(M.split_in_place(str(self.one), LIMIT, chunk=MIB)[0])
        self.assertFalse(journal.exists())

    def test_competing_resume_and_unrelated_journal_temp(self):
        tmp = self.one.with_suffix(".split.tmp")
        tmp.write_bytes(b"unrelated")
        real = M._chunk_read_back
        attempted = False

        def compete(*args):
            nonlocal attempted
            if not attempted:
                attempted = True
                with self.assertRaises(OSError):
                    M.split_in_place(str(self.one), LIMIT, chunk=MIB)
            return real(*args)

        with mock.patch.object(M, "_chunk_read_back", compete):
            files = M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertTrue(attempted)
        self.assertEqual(tmp.read_bytes(), b"unrelated")
        self.check_sections(files[0])

    def test_interruption_before_first_part_rename(self):
        first = self.one.with_name("T-01.basalt")
        rename = M._rename_part

        def collide(src, dst):
            if Path(dst) == first:
                first.write_bytes(b"unrelated")
            rename(src, dst)

        with mock.patch.object(M, "_rename_part", collide), self.assertRaises(FileExistsError):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        # Some mounts report zero inode numbers for unrelated files.
        unknown = os.stat_result((0, 0, 1, 1, 0, 0, 0, 0, 0, 0))
        lstat = os.lstat

        def unknown_part_inode(path, *args, **kwargs):
            if Path(path) in (self.one, first):
                return unknown
            return lstat(path, *args, **kwargs)

        with mock.patch.object(os, "lstat", unknown_part_inode), self.assertRaises(FileExistsError):
            M.split_in_place(str(self.one), LIMIT)
        self.assertTrue(self.one.exists())
        self.assertTrue(self.one.with_suffix(".split").exists())
        with self.assertRaises(FileExistsError):
            M.split_in_place(str(self.one), LIMIT)
        self.assertEqual(first.read_bytes(), b"unrelated")
        first.unlink()
        self.check_sections(M.split_in_place(str(self.one), LIMIT)[0])

    def test_missing_part_after_truncation(self):
        sync = M._sync
        size = self.one.stat().st_size

        def crash(f):
            sync(f)
            if Path(f.name) == self.one and self.one.stat().st_size < size:
                raise OSError("interrupted")

        with mock.patch.object(M, "_sync", crash), self.assertRaisesRegex(OSError, "interrupted"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        other = self.one.with_name("T-02.basalt")
        saved = other.read_bytes()
        shortened = self.one.read_bytes()
        self.one.write_bytes(shortened[:M.HEADER_BYTES])
        with self.assertRaisesRegex(ValueError, "shorter than part 1"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertEqual(self.one.read_bytes(), shortened[:M.HEADER_BYTES])
        self.assertEqual(other.read_bytes(), saved)
        self.assertTrue(self.one.with_suffix(".split").exists())
        self.one.write_bytes(shortened + bytes(size - len(shortened) + 1))
        with self.assertRaisesRegex(ValueError, "source grew"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertEqual(self.one.stat().st_size, size + 1)
        self.one.write_bytes(shortened)
        other.write_bytes(saved + b"unrelated")
        with self.assertRaisesRegex(ValueError, "not what this split wrote"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertEqual(other.read_bytes(), saved + b"unrelated")
        other.write_bytes(saved[:-1])
        with self.assertRaisesRegex(ValueError, "truncated after"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertEqual(self.one.read_bytes(), shortened)
        self.assertEqual(other.read_bytes(), saved[:-1])
        self.assertTrue(self.one.with_suffix(".split").exists())
        other.unlink()
        with self.assertRaisesRegex(ValueError, "missing after"):
            M.split_in_place(str(self.one), LIMIT)
        self.assertFalse(other.exists())
        other.write_bytes(saved)
        self.check_sections(M.split_in_place(str(self.one), LIMIT, chunk=MIB)[0])

    def test_interruption_after_first_part_rename(self):
        remove = os.remove
        journal = self.one.with_suffix(".split")

        def crash(path):
            if Path(path) == journal:
                raise OSError("interrupted")
            remove(path)

        with mock.patch.object(M.os, "remove", crash), self.assertRaisesRegex(OSError, "interrupted"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertFalse(self.one.exists())
        self.assertTrue(journal.exists())
        first = self.one.with_name("T-01.basalt")
        head = first.read_bytes()
        first.write_bytes(b"X" + head[1:])
        with self.assertRaisesRegex(ValueError, "another split"):
            M.split_in_place(str(self.one), LIMIT)
        first.write_bytes(head)
        with self.assertRaisesRegex(ValueError, "another split"):
            M.split_in_place(str(self.one), LIMIT + 1)
        other = self.one.with_name("T-02.basalt")
        data = other.read_bytes()
        other.write_bytes(data[:-1])
        with self.assertRaisesRegex(ValueError, "not what this split wrote"):
            M.split_in_place(str(self.one), LIMIT)
        self.assertTrue(journal.exists())
        other.write_bytes(data)
        self.assertEqual(resplit.main([str(self.one), "--in-place", "--max-part-gb", str(LIMIT / 1e9)]), 0)
        self.check_sections(str(self.one.with_name("T-01.basalt")))
        self.assertFalse(journal.exists())

    def test_interruption_while_syncing_part_header(self):
        sync = M._sync

        def crash(f):
            if "T-02.basalt" in str(f.name):
                raise OSError("interrupted")
            sync(f)

        with mock.patch.object(M, "_sync", crash), self.assertRaisesRegex(OSError, "interrupted"):
            M.split_in_place(str(self.one), LIMIT, chunk=MIB)
        self.assertFalse(self.one.with_name("T-02.basalt").exists())
        self.assertFalse(list(self.one.parent.glob("*.tmp")))
        self.check_sections(M.split_in_place(str(self.one), LIMIT, chunk=MIB)[0])

    def test_publish_does_not_replace_an_unrelated_file(self):
        existing = self.one.with_name("T-02.basalt")
        existing.write_bytes(b"unrelated")
        with self.assertRaises(FileExistsError):
            M._publish_part(str(existing), b"new header")
        self.assertEqual(existing.read_bytes(), b"unrelated")
        self.assertFalse(list(self.one.parent.glob("*.tmp")))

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
        with mock.patch.object(M, "_chunk_read_back", lambda *a: b"x"):
            with self.assertRaisesRegex(IOError, "is not shortened"):
                M.split_in_place(str(mine), LIMIT)
        self.assertEqual(mine.stat().st_size, self.one.stat().st_size)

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

    def test_command_in_place_without_final_readback(self):
        with mock.patch.object(M, "verify_all") as verify:
            self.assertEqual(resplit.main([str(self.one), "--in-place", "--max-part-gb", "0.0168", "--no-verify"]), 0)
            verify.assert_not_called()
        self.assertEqual(sorted(p.name for p in self.one.parent.iterdir()), ["T-01.basalt", "T-02.basalt"])
        self.check_sections(str(self.one.with_name("T-01.basalt")))

    def test_command_requires_exactly_one_destination(self):
        for args in ([], ["--in-place", "--out", str(self.dir)]):
            with self.assertRaises(SystemExit) as err:
                resplit.main([str(self.one), *args])
            self.assertEqual(err.exception.code, 2)
        self.check_sections(str(self.one))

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
