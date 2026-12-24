"""DSpark publication, rollback and in-place append with small, real pack files."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_convert_deepseek41 as fixtures  # noqa: E402
import convert_splice  # noqa: E402
import model_file  # noqa: E402
from model_file import SECTION_ALIGN, ModelFile  # noqa: E402

SPLIT_GB = fixtures.SPLIT_GB


class DSparkPublicationTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.DeepSeek41Test()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.t = self.fixture.t

    def test_force_preserves_a_recoverable_split_and_a_complete_numbered_pack(self):
        base = self.fixture.multipart_dspark_pack()
        draft = self.fixture.drafter(name="replacement.gguf", fill=29)
        original = (self.t / "base.basalt").read_bytes()
        limit = 4 * SECTION_ALIGN
        read_back = model_file._chunk_read_back

        def interrupt(*args):
            nonlocal reads
            reads += 1
            if reads == 2:
                raise OSError("second read-back failed")
            return read_back(*args)

        for recoverable in (True, False):
            for flags in ((), ("--max-part-gb", SPLIT_GB)):
                with self.subTest(recoverable=recoverable, flags=flags):
                    folder = Path(tempfile.mkdtemp(dir=self.t))
                    out = folder / "new.basalt"
                    out.write_bytes(original)
                    if recoverable:
                        reads = 0
                        with (patch.object(model_file, "_chunk_read_back", interrupt),
                              self.assertRaisesRegex(OSError, "second read-back")):
                            model_file.split_in_place(str(out), limit, chunk=SECTION_ALIGN)
                    else:
                        out = Path(model_file.split_in_place(str(out), limit, chunk=SECTION_ALIGN)[0])
                    previous = {path: path.read_bytes() for path in folder.iterdir()}
                    result = self.fixture._splice_with_tiny_dspark(base, draft, out, "--force", *flags)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("split journal" if recoverable else "fresh --out", result.stderr)
                    self.assertEqual({path: path.read_bytes() for path in folder.iterdir()}, previous)
                    if recoverable:
                        out = Path(model_file.split_in_place(str(out), limit, chunk=SECTION_ALIGN)[0])
                    pack = ModelFile(str(out))
                    self.assertTrue(all(pack.verify(name) for name in pack.names()))

    def test_splice_refuses_independent_journals_before_copy(self):
        base = self.fixture.multipart_dspark_pack()
        draft = self.fixture.drafter(name="replacement.gguf")
        for suffix in (".split", ".split.tmp"):
            journal = self.t / ("new" + suffix)
            journal.write_bytes(b"existing journal")
            for name in ("new.basalt", "new-01.basalt", journal.name):
                for flags in ((), ("--max-part-gb", SPLIT_GB)):
                    with self.subTest(suffix=suffix, name=name, flags=flags):
                        with patch.object(convert_splice.Job, "file", side_effect=AssertionError("unexpected copy")):
                            result = self.fixture._splice_with_tiny_dspark(base, draft, self.t / name, "--force", *flags)
                        self.assertNotEqual(result.returncode, 0, result.stdout)
                        self.assertIn(f"{journal}: existing split journal", result.stderr)
                        self.assertEqual(journal.read_bytes(), b"existing journal")
            journal.unlink()

    def test_splice_checks_late_changes_before_committing(self):
        base = self.fixture.multipart_dspark_pack()
        draft = self.fixture.drafter(name="replacement.gguf")
        split = model_file.split_in_place
        for late in ("new.basalt", "new.split", "new.split.tmp", "new-99.basalt", "new-01.basalt"):
            for occupied in (False, True) if late in ("new.basalt", "new-01.basalt") else (False,):
                with self.subTest(late=late, occupied=occupied):
                    folder = Path(tempfile.mkdtemp(dir=self.t))
                    out = folder / ("new-01.basalt" if late == "new-01.basalt" else "new.basalt")
                    other = folder / late
                    if occupied:
                        out.write_bytes(b"previous output")

                    def concurrent_writer(*args):
                        files = split(*args)
                        other.write_bytes(b"another writer")
                        return files

                    with patch.object(convert_splice, "split_in_place", concurrent_writer):
                        result = self.fixture._splice_with_tiny_dspark(base, draft, out, "--force", "--max-part-gb", SPLIT_GB)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn(str(other), result.stderr)
                    self.assertEqual(other.read_bytes(), b"another writer")
                    self.assertEqual(list(folder.iterdir()), [other])

    def test_splice_keeps_complete_pack_on_each_side_of_publication(self):
        base = self.fixture.multipart_dspark_pack()
        draft = self.fixture.drafter(name="replacement.gguf", fill=29)
        previous = (self.t / "base.basalt").read_bytes()
        publish = convert_splice.S.publish_pack
        unlink = Path.unlink
        for case in ("single", "numbered", "retirement"):
            for when in ("before", "after", "no interrupt") if case == "retirement" else ("before", "after"):
                with self.subTest(case=case, when=when):
                    folder = Path(tempfile.mkdtemp(dir=self.t))
                    out = folder / ("new-01.basalt" if case == "numbered" else "new.basalt")
                    out.write_bytes(previous)
                    flags = () if case == "single" else ("--max-part-gb", SPLIT_GB)

                    def interrupt_around(operation, *args, **kwargs):
                        if when == "before":
                            raise KeyboardInterrupt
                        operation(*args, **kwargs)
                        if when == "after":
                            raise KeyboardInterrupt

                    def publish_part(src, dst, force):
                        if case != "retirement" and dst == out:
                            interrupt_around(publish, src, dst, force)
                        else:
                            publish(src, dst, force)

                    def unlink_part(path, *args, **kwargs):
                        if case == "retirement" and path == out:
                            interrupt_around(unlink, path, *args, **kwargs)
                        else:
                            unlink(path, *args, **kwargs)

                    with patch.object(convert_splice.S, "publish_pack", publish_part), patch.object(Path, "unlink", unlink_part):
                        if when == "no interrupt":
                            result = self.fixture._splice_with_tiny_dspark(base, draft, out, "--force", *flags)
                            self.assertEqual(result.returncode, 0, result.stderr)
                        else:
                            with self.assertRaises(KeyboardInterrupt):
                                self.fixture._splice_with_tiny_dspark(base, draft, out, "--force", *flags)
                    first = out
                    if when == "before":
                        self.assertEqual(out.read_bytes(), previous)
                    elif case == "retirement":
                        self.assertFalse(out.exists())
                        first = folder / "new-01.basalt"
                    pack = ModelFile(str(first))
                    self.assertTrue(all(pack.verify(name) for name in pack.names()))
                    self.assertEqual(set(folder.iterdir()), {Path(path) for path in pack.parts})
                    if when != "before":
                        self.assertEqual(pack.read("dspark/gguf"), draft.read_bytes())

    def test_splice_cleanup_reports_collision_and_continues(self):
        base = self.fixture.multipart_dspark_pack()
        draft = self.fixture.drafter(name="replacement.gguf")
        out = self.t / "new.basalt"
        out.write_bytes(b"previous output")
        collision, failed_cleanup, later = (self.t / f"new-{i:02d}.basalt" for i in (2, 3, 4))
        publish = convert_splice.S.publish_pack
        unlink = Path.unlink

        def publish_part(src, dst, force):
            if dst == collision:
                self.assertTrue(failed_cleanup.is_file() and later.is_file())
                collision.write_bytes(b"another writer")
            publish(src, dst, force)

        def unlink_part(path, *args, **kwargs):
            if path == failed_cleanup:
                raise OSError("injected cleanup error")
            unlink(path, *args, **kwargs)

        with patch.object(convert_splice.S, "publish_pack", publish_part), patch.object(Path, "unlink", unlink_part):
            result = self.fixture._splice_with_tiny_dspark(base, draft, out, "--force", "--max-part-gb", SPLIT_GB)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(str(collision), result.stderr)
        self.assertIn("fresh --out", result.stderr)
        self.assertIn(str(failed_cleanup), result.stderr)
        self.assertIn("injected cleanup error", result.stderr)
        self.assertEqual(out.read_bytes(), b"previous output")
        self.assertEqual(collision.read_bytes(), b"another writer")
        self.assertTrue(failed_cleanup.is_file())
        self.assertFalse(later.exists())
        self.assertFalse((self.t / "new-01.basalt").exists())

    def test_splice_verifies_every_staged_section_before_publication(self):
        base = self.fixture.multipart_dspark_pack()
        draft = self.fixture.drafter(name="replacement.gguf")
        previous = (self.t / "base.basalt").read_bytes()
        split = model_file.split_in_place
        for section, part in (("dense", 0), ("experts", 1), ("vision/mmproj", 2), ("dspark/gguf", 3)):
            with self.subTest(section=section):
                folder = Path(tempfile.mkdtemp(dir=self.t))
                out = folder / "new.basalt"
                out.write_bytes(previous)

                def corrupt(path, limit):
                    off, size = ModelFile(path).section(section)
                    self.assertGreater(size, 0)
                    with open(path, "r+b") as f:
                        f.seek(off)
                        byte = f.read(1)
                        f.seek(off)
                        f.write(bytes([byte[0] ^ 1]))
                    files = split(path, limit, chunk=SECTION_ALIGN)
                    pack = ModelFile(files[0])
                    self.assertEqual(pack.part_of[section], part)
                    return files

                with patch.object(convert_splice, "split_in_place", corrupt):
                    result = self.fixture._splice_with_tiny_dspark(base, draft, out, "--force", "--max-part-gb", SPLIT_GB)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(f"section {section} did not read back", result.stderr)
                self.assertEqual(out.read_bytes(), previous)
                self.assertEqual(list(folder.iterdir()), [out])

    def test_splice_refuses_an_invalid_parent_before_hashing_the_drafter(self):
        base = self.fixture.multipart_dspark_pack()
        draft = self.fixture.drafter(name="replacement.gguf")
        for parent in (self.t / "missing", draft):
            with self.subTest(parent=parent):
                with patch.object(convert_splice.hashlib, "file_digest", side_effect=AssertionError("unexpected hash")):
                    result = self.fixture._splice_with_tiny_dspark(base, draft, parent / "new.basalt")
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(f"{parent}: DSpark splice output parent", result.stderr)

    def test_append_detects_changed_drafter_before_committing(self):
        draft = self.fixture.drafter()
        pack = self.t / "out.basalt"
        fixtures.convert.convert(self.fixture.args())
        initial = pack.read_bytes()
        original = draft.read_bytes()
        append = model_file.append_section
        for routed in (False, True):
            with self.subTest(different_size=routed):
                pack.write_bytes(initial)
                replacement = self.fixture.drafter(name="other.gguf", fill=18, routed=routed)
                draft.write_bytes(original)

                def change_input(*args, **kwargs):
                    replacement.replace(draft)
                    return append(*args, **kwargs)

                options = self.fixture.into_args(dspark=str(draft), undo_dir=str(self.t / f"undo-{routed}"))
                with self.fixture._tiny_dspark_preflight(), patch.object(convert_splice, "append_section", change_input):
                    with self.assertRaisesRegex(SystemExit, "changed"):
                        convert_splice.add_dspark(options)
                self.assertEqual(pack.read_bytes(), initial)

    def test_append_refuses_a_different_base_after_preflight(self):
        draft = self.fixture.drafter()
        pack = self.t / "out.basalt"
        fixtures.convert.convert(self.fixture.args())
        other = self.t / "other.basalt"
        fixtures.convert.convert(self.fixture.args(out=str(other), name="other"))
        expected = other.read_bytes()
        self.assertNotEqual(pack.read_bytes(), expected)

        def replace_pack(*args, **kwargs):
            other.replace(pack)
            return model_file.append_section(*args, **kwargs)

        with self.fixture._tiny_dspark_preflight(), patch.object(convert_splice, "append_section", replace_pack):
            with self.assertRaisesRegex(SystemExit, "changed"):
                convert_splice.add_dspark(self.fixture.into_args(dspark=str(draft)))
        self.assertEqual(pack.read_bytes(), expected)
        self.assertFalse((self.t / "undo").exists())

    def test_append_handles_missing_and_duplicate_source_records(self):
        draft = self.fixture.drafter()
        record = convert_splice.source_record(draft)
        for key, sources in (("absent", None), ("duplicate", [record]), ("malformed", [True])):
            with self.subTest(key=key):
                path = self.t / f"{key}.basalt"
                meta = {"arch": "deepseek41", "gguf_kv": {"tokenizer.ggml.tokens": fixtures.TOKENS}}
                if sources is not None:
                    meta["sources"] = sources
                writer = model_file.ModelWriter(str(path))
                writer.add_bytes("meta", json.dumps(meta).encode())
                writer.close()
                options = self.fixture.into_args(into=str(path), dspark=str(draft), undo_dir=str(self.t / key))
                with self.fixture._tiny_dspark_preflight():
                    if key == "malformed":
                        with self.assertRaisesRegex(SystemExit, "sources"):
                            convert_splice.add_dspark(options)
                        self.assertFalse((self.t / key).exists())
                        continue
                    convert_splice.add_dspark(options)
                self.assertEqual(json.loads(ModelFile(str(path)).read("meta"))["sources"], [record])

    def test_error_zeroing_the_old_meta_restores_the_original_pack(self):
        draft = self.fixture.drafter()
        pack = self.t / "out.basalt"
        fixtures.convert.convert(self.fixture.args())
        before = pack.read_bytes()
        old_meta = ModelFile(str(pack)).section("meta")
        write_zeros = model_file._write_zeros

        def fail_zeroing(f, n):
            if (f.tell(), n) == old_meta:
                f.write(b"\0")
                raise OSError("old metadata write failed")
            write_zeros(f, n)

        with self.fixture._tiny_dspark_preflight(), patch.object(model_file, "_write_zeros", fail_zeroing):
            with self.assertRaisesRegex(SystemExit, "old metadata write failed"):
                convert_splice.add_dspark(self.fixture.into_args(dspark=str(draft)))
        self.assertEqual(pack.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
