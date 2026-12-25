#!/usr/bin/env python3
"""Synthetic tests for make_map.py's FIEMAP handling and map invariant checks."""
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_map

LAST, MERGED, ENCODED = 0x1, 0x1000, 0x8


def fiemap_mock(extents, got=None):
    """Return an ioctl replacement that reports fixed extents and captures requests."""
    calls = []

    def ioctl(fd, cmd, buf):
        at, length, flags, mapped, count, reserved = struct.unpack_from("=QQLLLL", buf, 0)
        calls.append((at, length, count))
        n = len(extents) if got is None else got
        struct.pack_into("=L", buf, 20, n)
        for i, extent in enumerate(extents[:n]):
            struct.pack_into("=QQQQQL", buf, 32 + 56 * i, *extent)
        return 0

    return ioctl, calls


class ExtentsTest(unittest.TestCase):
    def run_extents(self, size, extents, got=None):
        fake, calls = fiemap_mock(extents, got)
        with mock.patch.object(make_map.fcntl, "ioctl", fake):
            result = make_map.extents(99, size)
        return result, calls

    def test_aligned_extents_and_requests(self):
        result, calls = self.run_extents(4096, [(0, 4096, 1024, 0, 0, 0), (1024, 8192, 3072, 0, 0, LAST)])
        self.assertEqual(result, [(0, 4096, 1024), (1024, 8192, 3072)])
        self.assertEqual(calls, [(0, 4096, 512)])

    def test_ntfs3_overreported_tail_is_clamped(self):
        result, calls = self.run_extents(1000, [(0, 4096, 1500, 0, 0, LAST)])
        self.assertEqual(result, [(0, 4096, 1000)])
        self.assertEqual(calls, [(0, 1000, 512)])
        result, calls = self.run_extents(2500, [(0, 8192, 1024, 0, 0, 0), (1024, 9216, 2000, 0, 0, LAST)])
        self.assertEqual(result, [(0, 8192, 1024), (1024, 9216, 1476)])

    def test_merged_last_is_accepted(self):
        result, _ = self.run_extents(1024, [(0, 4096, 1024, 0, 0, LAST | MERGED)])
        self.assertEqual(result, [(0, 4096, 1024)])

    def test_rejections(self):
        cases = [
            ("hole", 4096, [(512, 0, 4096, 0, 0, 0)], None),
            ("zero length", 4096, [(0, 0, 0, 0, 0, 0)], None),
            ("encoded flag", 4096, [(0, 0, 4096, 0, 0, ENCODED)], None),
            ("too many extents", 4096, [(0, 0, 4096, 0, 0, 0)], 513),
            ("no extents", 4096, [], 0),
        ]
        for name, size, extents, got in cases:
            with self.subTest(name):
                fake, _ = fiemap_mock(extents, got)
                with mock.patch.object(make_map.fcntl, "ioctl", fake):
                    with self.assertRaises(SystemExit) as caught:
                        make_map.extents(99, size)
                    self.assertIsInstance(caught.exception.code, str)


class RowsTest(unittest.TestCase):
    def test_valid_rows_with_unaligned_final_piece(self):
        make_map.check_rows([[0, 1024, 0, 4096], [1024, 1024, 0, 5120], [2048, 100, 1, 8192]], 2148)
        make_map.check_rows([[0, 100, 0, 0]], 100)

    def test_rejections(self):
        bad = [
            ([[0, 1024, 0, 0], [1024, 100, 0, 1024], [1124, 24, 0, 2048]], 1148, "interior unaligned"),
            ([[0, 2048, 0, 0]], 4096, "hole"),
            ([[0, 4096, 0, 0], [4096, 2, 0, 4096]], 4097, "past EOF"),
            ([[0, 512, 0, 7]], 512, "unaligned raw offset"),
            ([[0, 512, 0, 0]] * 10, 5120, "too many rows"),
            ([], 4096, "empty map"),
        ]
        for rows, size, name in bad:
            with self.subTest(name):
                with self.assertRaises(SystemExit) as caught:
                    make_map.check_rows(rows, size)
                self.assertIsInstance(caught.exception.code, str)


if __name__ == "__main__":
    unittest.main()
