"""Tests for SourceModel tensor reads on a tiny synthetic split model, and for publishing a finished pack.

    python3 -m unittest discover -s tools/convert -p 'test_model_sections.py'"""
import errno
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_sections as S  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402


class SourceModelReadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        rng = np.random.default_rng(11)
        self.a = rng.standard_normal((8, 16)).astype(np.float32)
        self.b = rng.integers(0, 256, 512, dtype=np.uint8)     # [32, 4] F32: 512 stored bytes
        w1 = GGUFWriter()
        w1.add("general.architecture", "qwen4exp")
        w1.add("split.count", 2, "u16")
        w1.add("split.no", 0, "u16")
        w1.add_f32("blk.0.attn_norm.weight", self.a)
        self.s1 = w1.write(t / "m-00001-of-00002.gguf")
        w2 = GGUFWriter()
        w2.add("split.count", 2, "u16")
        w2.add("split.no", 1, "u16")
        w2.add_raw("blk.1.attn_norm.weight", [32, 4], "F32", self.b.tobytes())
        self.s2 = w2.write(t / "m-00002-of-00002.gguf")

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_four_axis_padding_is_removed_and_expert_axes_survive(self):
        w = GGUFWriter()
        w.add("general.architecture", "qwen4exp")
        shapes = [[1, 1, 1, 1], [8, 1, 1, 1], [2, 1, 3, 1], [2, 1, 1, 4], [8, 1], [4, 2, 1]]
        for i, shape in enumerate(shapes):
            w.add_f32(str(i), np.zeros(shape, dtype=np.float32))
        w.add_f32("blk.0.ffn_gate_inp.weight", np.ones((8, 1, 1, 1), dtype=np.float32))
        for role in ("gate", "up", "down"):
            w.add_f32(f"blk.0.ffn_{role}_exps.weight", np.ones((8, 2, 1, 1), dtype=np.float32))
        m = S.SourceModel([w.write(Path(self.tmp.name) / "padded.gguf")])
        self.assertEqual([m.where[str(i)][1].shape for i in range(len(shapes))],
                         [[1], [8], [2, 1, 3], [2, 1, 1, 4], [8, 1], [4, 2, 1]])
        self.assertEqual(S.Experts(m).n_expert, 1)

    def test_reads_match_the_shard_bytes(self):
        m = S.SourceModel([self.s1, self.s2])
        self.assertEqual(m.bytes("blk.0.attn_norm.weight").view(np.float32).tobytes(), self.a.tobytes())
        self.assertEqual(m.bytes("blk.1.attn_norm.weight").tobytes(), self.b.tobytes())

    def test_repeat_and_interleaved_reads_agree(self):
        m = S.SourceModel([self.s1, self.s2])
        first = m.bytes("blk.0.attn_norm.weight")
        m.bytes("blk.1.attn_norm.weight")                      # the shared handle moves between reads
        self.assertEqual(m.bytes("blk.0.attn_norm.weight").tobytes(), first.tobytes())

    def test_bytes_len_returns_the_prefix(self):
        m = S.SourceModel([self.s1, self.s2])
        self.assertEqual(m.bytes_len("blk.0.attn_norm.weight", 64).tobytes(),
                         m.bytes("blk.0.attn_norm.weight")[:64].tobytes())

    def test_reads_do_not_map_the_shards(self):
        with mock.patch.object(np, "memmap", side_effect=AssertionError("source read mapped a file")):
            m = S.SourceModel([self.s1, self.s2])
            self.assertEqual(m.bytes("blk.0.attn_norm.weight").view(np.float32).tobytes(), self.a.tobytes())
            self.assertEqual(m.bytes("blk.1.attn_norm.weight").tobytes(), self.b.tobytes())

    def test_returned_array_is_read_only(self):
        m = S.SourceModel([self.s1, self.s2])
        raw = m.bytes("blk.1.attn_norm.weight")
        self.assertFalse(raw.flags.writeable)
        with self.assertRaises(ValueError):
            raw[0] = 0

    def test_close_releases_the_handles(self):
        m = S.SourceModel([self.s1, self.s2])
        m.bytes("blk.0.attn_norm.weight")
        handles = list(m._handles.values())
        self.assertEqual(len(handles), 1)
        m.close()
        self.assertTrue(all(h.closed for h in handles))
        self.assertEqual(m._handles, {})
        m.close()                                              # idempotent

    def test_truncated_shard_names_the_file(self):
        m = S.SourceModel([self.s1, self.s2])                  # planned while the shard was whole
        data = self.s2.read_bytes()
        self.s2.write_bytes(data[:-64])                        # the file shrinks after the plan
        with self.assertRaises(S.ConvertError) as e:
            m.bytes("blk.1.attn_norm.weight")
        self.assertIn("m-00002-of-00002.gguf", str(e.exception))


class PublishPackTest(unittest.TestCase):
    # what link() reports where the filesystem has no hard links
    NO_LINKS = [OSError(e, os.strerror(e)) for e in (errno.EPERM, errno.EACCES, errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL)]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.partial, self.out = Path(self.tmp.name) / ".m.basalt.partial", Path(self.tmp.name) / "m.basalt"
        self.partial.write_bytes(b"pack")

    def publish(self, force=False, name="posix", **calls):
        """publish_pack with the os calls in `calls` replaced by what each raises or runs."""
        with mock.patch.multiple(S.os, name=name, **{k: mock.Mock(side_effect=v) for k, v in calls.items()}):
            S.publish_pack(self.partial, self.out, force)

    def assert_kept(self, why, **kw):
        with self.assertRaises(SystemExit) as e:
            self.publish(**kw)
        self.assertIn(why, str(e.exception))
        self.assertIn(str(self.partial), str(e.exception))
        self.assertEqual(self.partial.read_bytes(), b"pack")

    def test_hard_link_is_the_first_choice(self):
        self.publish(link=os.link, replace=OSError(errno.EIO, "not needed"))
        self.assertEqual(self.out.read_bytes(), b"pack")
        self.assertFalse(self.partial.exists())

    def test_publishes_without_hard_links(self):
        for error in self.NO_LINKS:
            with self.subTest(error=error):
                self.partial.write_bytes(b"pack")
                self.publish(link=error)
                self.assertEqual(self.out.read_bytes(), b"pack")
                self.assertFalse(self.partial.exists())
                self.out.unlink()

    def test_existing_file_is_refused_without_hard_links(self):
        for error in self.NO_LINKS:
            for held in (b"other", b""):
                with self.subTest(error=error, held=held):
                    self.partial.write_bytes(b"pack")
                    self.out.write_bytes(held)
                    with self.assertRaisesRegex(SystemExit, "exists"):
                        self.publish(link=error)
                    self.assertEqual(self.out.read_bytes(), held)

    def test_second_writer_is_refused_without_hard_links(self):
        second, move = self.partial.with_name(".second.partial"), os.replace
        second.write_bytes(b"other")

        def raced(partial, out):
            with mock.patch.object(S.os, "replace", move), self.assertRaisesRegex(SystemExit, "exists"):
                S.publish_pack(second, out, False)
            move(partial, out)
        self.publish(link=self.NO_LINKS[0], replace=raced)
        self.assertEqual(self.out.read_bytes(), b"pack")

    def test_waits_while_a_windows_scanner_holds_the_pack(self):
        held = OSError(errno.EACCES, "used by another process")
        held.winerror = 32
        for force, call in ((False, "rename"), (True, "replace")):
            with self.subTest(force=force), mock.patch.object(S.time, "sleep") as sleep:
                self.partial.write_bytes(b"pack")
                moves = iter([held, held])

                def move(partial, out, really=getattr(os, call)):
                    if (e := next(moves, None)) is not None:
                        raise e
                    really(partial, out)
                self.publish(force=force, name="nt", **{call: move})
                self.assertEqual(self.out.read_bytes(), b"pack")
                self.assertEqual(sleep.call_count, 2)
                self.out.unlink()
        self.partial.write_bytes(b"pack")
        with mock.patch.object(S.time, "sleep"):
            self.assert_kept("used by another process", name="nt", rename=held)

    def test_failed_move_keeps_the_pack_and_frees_the_name(self):
        for error in (OSError(errno.EIO, "disk error"), FileExistsError(errno.EEXIST, "no rename over a file")):
            with self.subTest(error=error):
                self.assert_kept(error.strerror, link=self.NO_LINKS[0], replace=error)
                self.assertFalse(self.out.exists())

    def test_failed_move_leaves_the_pack_another_writer_forced_in(self):
        def forced(_, out):
            out.write_bytes(b"other")
            raise OSError(errno.EIO, "disk error")
        self.assert_kept("disk error", link=self.NO_LINKS[0], replace=forced)
        self.assertEqual(self.out.read_bytes(), b"other")

    def test_unwritable_folder_keeps_the_pack(self):
        with mock.patch.object(S, "open", create=True, side_effect=OSError(errno.EROFS, "read-only")):
            self.assert_kept("read-only", link=OSError(errno.EROFS, "read-only"))
        self.assertFalse(self.out.exists())

    def test_failed_rename_and_failed_overwrite_keep_the_pack(self):
        self.out.write_bytes(b"old")
        in_use = PermissionError(errno.EACCES, "in use", "a", 32, "b")
        with mock.patch.object(S.time, "sleep"):   # on Windows 32 is the error the move waits out
            self.assert_kept(str(in_use), force=True, replace=in_use)
            self.assert_kept(str(in_use), name="nt", rename=in_use)
        self.assert_kept("no rename over a file", force=True, replace=FileExistsError(errno.EEXIST, "no rename over a file"))
        self.assertEqual(self.out.read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()
