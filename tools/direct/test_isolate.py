#!/usr/bin/env python3
"""Synthetic tests for isolate.py: map validation, view planning, and failed-create cleanup."""
import os
import stat
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolate


def pack_map(rows, size=None, paths=("/dev/sda", "/dev/sdb")):
    size = sum(r[1] for r in rows) if size is None else size
    out = bytearray(isolate.MAGIC) + struct.pack("<QQQ", len(rows), size, len(paths))
    for path in paths:
        out += path.encode("ascii").ljust(64, b"\0")
    for row in rows:
        out += struct.pack("<QQQQ", *row)
    return bytes(out)


class PureTest(unittest.TestCase):
    def test_parse_roundtrip(self):
        data = pack_map([[0, 1024, 0, 4096], [1024, 100, 1, 8192]], paths=("/dev/nvme0n1",))
        size, paths, rows = isolate.parse(data)
        self.assertEqual((size, paths), (1124, ["/dev/nvme0n1"]))
        self.assertEqual(rows[0], [0, 1024, 0, 4096])

    def test_check_rejects_bad_layouts(self):
        paths = ["/dev/sda", "/dev/sdb"]
        bad = [
            ([[0, 1024, 0, 0], [1025, 1, 0, 1024]], 1026, "gap"),
            ([[0, 512, 0, 0], [512, 1, 0, 512]], 512, "past EOF"),
            ([[0, 512, 0, 7]], 512, "raw offset unaligned"),
            ([[0, 512, 0, 0]], 600, "coverage short"),
            ([[0, 1024, 0, 0]], 1024, "unused drive"),
            ([[0, 1024, 0, 0], [1024, 1, 0, 5120], [1025, 24, 0, 5121]], 1049, "interior unaligned"),
        ]
        for rows, size, name in bad:
            with self.subTest(name):
                with self.assertRaises(SystemExit) as caught:
                    isolate.check(rows, size, paths)
                self.assertIsInstance(caught.exception.code, str)

    def test_check_rejects_more_than_eight_drives(self):
        paths = [f"/dev/sd{c}" for c in "abcdefghi"]
        with self.assertRaises(SystemExit) as caught:
            isolate.check([[0, 512, 0, 0]], 512, paths)
        self.assertIn("1 to 8 drives", caught.exception.code)

    def test_parse_rejects_bad_path_rows(self):
        base = pack_map([[0, 1024, 0, 4096], [1024, 100, 1, 8192]])
        bad = []

        zero = bytearray(base)
        struct.pack_into("<Q", zero, 24, 0)
        bad.append(("zero drives", bytes(zero), "size does not match"))

        nine = pack_map([[0, 512, 0, 0]], size=512, paths=tuple(f"/dev/sd{c}" for c in "abcdefghi"))
        bad.append(("nine drives", nine, "size does not match"))

        tail = bytearray(base)
        nul = tail.index(b"\0", 32, 96)
        tail[nul + 1] = ord("x")
        bad.append(("bytes after NUL", bytes(tail), "after its terminator"))

        unterminated = bytearray(base)
        unterminated[32:96] = b"A" * 64
        bad.append(("unterminated path", bytes(unterminated), "not terminated"))

        nonprintable = bytearray(base)
        nonprintable[37] = 0x01
        bad.append(("non-printable path", bytes(nonprintable), "non-printable"))

        for name, data, message in bad:
            with self.subTest(name):
                with self.assertRaises(SystemExit) as caught:
                    isolate.parse(data)
                self.assertIn(message, caught.exception.code)

    def test_parse_rejects_unsafe_drive_paths(self):
        rows = [[0, 512, 0, 0]]
        for path in ("/dev/.", "/dev/..", "/dev/../sda", "/dev//sda", "/dev/mapper/foo", "/dev/", "/dev/./sda"):
            with self.subTest(path):
                with self.assertRaises(SystemExit) as caught:
                    isolate.parse(pack_map(rows, size=512, paths=(path,)))
                self.assertIn("not a raw", caught.exception.code)

    def test_parse_accepts_a_strict_view_map(self):
        view = "/dev/mapper/basalt-0123456789abcdef-0"
        size, paths, rows = isolate.parse(pack_map([[0, 512, 0, 0]], size=512, paths=(view,)))
        self.assertEqual((size, paths, rows), (512, [view], [[0, 512, 0, 0]]))

    def test_plan_coalesces_and_compacts_views(self):
        rows = [[0, 1024, 0, 4096], [1024, 1024, 0, 5120], [2048, 100, 1, 8192]]
        views, offsets = isolate.plan(rows, ["/dev/sda", "/dev/sdb"], [1 << 30, 1 << 30])
        self.assertEqual(views, [(4, [{"raw": 4096, "len": 2048, "view": 0, "sectors": 4}]), (1, [{"raw": 8192, "len": 100, "view": 0, "sectors": 1}])])
        self.assertEqual(offsets, [0, 1024, 0])
        tables = isolate.tables(["/dev/sda", "/dev/sdb"], views)
        self.assertEqual(tables, ["0 4 linear /dev/sda 8\n", "0 1 linear /dev/sdb 16\n"])

    def test_plan_rejects_overlap_and_past_end(self):
        paths = ["/dev/sda", "/dev/sdb"]
        overlap = [[0, 2048, 0, 4096], [2048, 1024, 0, 4608], [3072, 100, 1, 8192]]
        with self.assertRaises(SystemExit) as caught:
            isolate.plan(overlap, paths, [1 << 30, 1 << 30])
        self.assertIn("overlap", caught.exception.code)
        past = [[0, 1024, 0, 8192], [1024, 100, 1, 8192]]
        with self.assertRaises(SystemExit) as caught:
            isolate.plan(past, paths, [8192, 1 << 30])
        self.assertIn("past the end", caught.exception.code)

    def test_names_are_deterministic_and_fit(self):
        names = isolate.names("/tmp/pack", "alice", 2)
        self.assertEqual(names, isolate.names("/tmp/pack", "alice", 2))
        self.assertNotEqual(names, isolate.names("/tmp/pack", "bob", 2))
        self.assertTrue(all(len(f"/dev/mapper/{name}".encode()) <= 63 for name in names))


class ApplyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.map = os.path.join(self.tmp.name, "pack.map")
        self.rows = [[0, 1024, 0, 4096], [1024, 1024, 0, 5120], [2048, 100, 1, 8192]]
        self.original = pack_map(self.rows, size=2148)
        with open(self.map, "wb") as f:
            f.write(self.original)
        self.pack = "/tmp/fixture-pack"
        self.view_names = isolate.names(self.pack, "alice", 2)
        self.view_paths = [f"/dev/mapper/{n}" for n in self.view_names]
        self.view_sizes = {self.view_paths[0]: 2048, self.view_paths[1]: 512}
        self.runs = []

    def tearDown(self):
        self.tmp.cleanup()

    def fake_run(self, argv, **kw):
        self.runs.append(list(argv))
        if argv[:2] == ["dmsetup", "info"]:
            return SimpleNamespace(returncode=1)   # no stale view
        if argv[:2] == ["dmsetup", "create"]:
            return SimpleNamespace(returncode=0, stderr="")
        return SimpleNamespace(returncode=0, stderr="")

    def fake_device_bytes(self, path):
        return self.view_sizes.get(path, 1 << 30)

    def patch_fs(self, exists=None, stat_mode=None):
        """Mock a block node at each view path after create."""
        real_exists, real_stat = os.path.exists, os.stat
        exists = set(self.view_paths) if exists is None else exists
        stat_mode = stat.S_IFBLK if stat_mode is None else stat_mode

        def fake_exists(path):
            if path in set(self.view_paths):
                return path in exists
            return real_exists(path)

        def fake_stat(path):
            if path in set(self.view_paths):
                return SimpleNamespace(st_mode=stat_mode)
            return real_stat(path)

        return mock.patch.multiple(
            isolate,
            run=self.fake_run,
            device_bytes=self.fake_device_bytes,
        ), mock.patch.object(os.path, "exists", fake_exists), mock.patch.object(os, "stat", fake_stat), mock.patch.object(isolate.time, "sleep", lambda _: None)

    def test_apply_rewrites_map_to_views(self):
        p_run, p_exists, p_stat, p_sleep = self.patch_fs()
        with p_run, p_exists, p_stat, p_sleep:
            isolate.apply(self.map, self.pack, "alice")
        with open(self.map, "rb") as f:
            size, paths, rows = isolate.parse(f.read())
        self.assertEqual(size, 2148)
        self.assertEqual(paths, self.view_paths)
        self.assertEqual(rows, [[0, 1024, 0, 0], [1024, 1024, 0, 1024], [2048, 100, 1, 0]])
        make = [r for r in self.runs if r[:2] == ["dmsetup", "create"]]
        self.assertEqual([r[2] for r in make], self.view_names)
        self.assertTrue(all("--readonly" in r for r in make))
        self.assertFalse(any(r[:2] == ["dmsetup", "remove"] for r in self.runs))
        self.assertEqual(os.listdir(self.tmp.name), ["pack.map"])

    def test_failed_create_removes_earlier_view_and_keeps_map(self):
        p_run, p_exists, p_stat, p_sleep = self.patch_fs()
        creates = 0

        def failing_run(argv, **kw):
            nonlocal creates
            self.runs.append(list(argv))
            if argv[:2] == ["dmsetup", "info"]:
                return SimpleNamespace(returncode=1)   # no stale view
            if argv[:2] == ["dmsetup", "create"]:
                creates += 1
                return SimpleNamespace(returncode=0 if creates == 1 else 1, stderr="" if creates == 1 else "no free minor")
            return SimpleNamespace(returncode=0, stderr="")

        p_run_override = mock.patch.object(isolate, "run", failing_run)
        with p_run, p_run_override, p_exists, p_stat, p_sleep:
            with self.assertRaises(SystemExit) as caught:
                isolate.apply(self.map, self.pack, "alice")
        self.assertIsInstance(caught.exception.code, str)
        removes = [r for r in self.runs if r[:2] == ["dmsetup", "remove"]]
        self.assertEqual(removes, [["dmsetup", "remove", self.view_names[0]]])
        with open(self.map, "rb") as f:
            self.assertEqual(f.read(), self.original)
        self.assertEqual(os.listdir(self.tmp.name), ["pack.map"])

    def test_apply_rejects_a_map_that_already_names_views(self):
        view = "/dev/mapper/basalt-0123456789abcdef-0"
        original = pack_map([[0, 1024, 0, 0]], size=1024, paths=(view,))
        with open(self.map, "wb") as f:
            f.write(original)
        with self.assertRaises(SystemExit) as caught:
            isolate.apply(self.map, self.pack, "alice")
        self.assertIn("read-only views", caught.exception.code)
        with open(self.map, "rb") as f:
            self.assertEqual(f.read(), original)
        self.assertEqual(os.listdir(self.tmp.name), ["pack.map"])

    def test_failed_create_restores_the_view_it_replaced(self):
        old_table = "0 4 linear /dev/sda 8\n"
        present = {self.view_names[0]: old_table}
        tables = {self.view_names[0]: old_table}
        created = []

        def fake_run(argv, **kw):
            self.runs.append(list(argv))
            if argv[:2] == ["dmsetup", "info"]:
                return SimpleNamespace(returncode=0 if argv[2] in present else 1, stderr="")
            if argv[:2] == ["dmsetup", "table"]:
                if argv[2] in tables:
                    return SimpleNamespace(returncode=0, stderr="", stdout=tables[argv[2]])
                return SimpleNamespace(returncode=1, stderr="no table", stdout="")
            if argv[:2] == ["dmsetup", "remove"]:
                if argv[2] in present:
                    del present[argv[2]]
                    del tables[argv[2]]
                    return SimpleNamespace(returncode=0, stderr="")
                return SimpleNamespace(returncode=1, stderr="")
            if argv[:2] == ["dmsetup", "create"]:
                if argv[2] == self.view_names[1]:
                    return SimpleNamespace(returncode=1, stderr="no free minor")
                table = kw.get("input", "")
                created.append((argv[2], table))
                present[argv[2]] = table
                tables[argv[2]] = table.rstrip("\n")
                return SimpleNamespace(returncode=0, stderr="")
            return SimpleNamespace(returncode=0, stderr="")

        p_run, p_exists, p_stat, p_sleep = self.patch_fs()
        p_run_override = mock.patch.object(isolate, "run", fake_run)
        with p_run, p_run_override, p_exists, p_stat, p_sleep:
            with self.assertRaises(SystemExit) as caught:
                isolate.apply(self.map, self.pack, "alice")
        self.assertIn("no free minor", caught.exception.code)
        self.assertEqual(present, {self.view_names[0]: old_table})
        self.assertNotIn(self.view_names[1], tables)
        self.assertEqual(created[-1], (self.view_names[0], old_table))
        self.assertTrue(all("--readonly" in call and "--addnodeoncreate" in call
                            for call in self.runs if call[:2] == ["dmsetup", "create"]))
        with open(self.map, "rb") as f:
            self.assertEqual(f.read(), self.original)
        self.assertEqual(os.listdir(self.tmp.name), ["pack.map"])

    def test_missing_view_node_rolls_back_the_created_view(self):
        p_run, p_exists, p_stat, p_sleep = self.patch_fs(exists=set())
        with p_run, p_exists, p_stat, p_sleep:
            with self.assertRaises(SystemExit) as caught:
                isolate.apply(self.map, self.pack, "alice")
        self.assertIn("did not appear", caught.exception.code)
        self.assertEqual([r for r in self.runs if r[:2] == ["dmsetup", "remove"]],
                         [["dmsetup", "remove", self.view_names[0]]])
        with open(self.map, "rb") as f:
            self.assertEqual(f.read(), self.original)
        self.assertEqual(os.listdir(self.tmp.name), ["pack.map"])


if __name__ == "__main__":
    unittest.main()
