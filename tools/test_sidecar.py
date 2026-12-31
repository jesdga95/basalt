#!/usr/bin/env python3
"""Unit tests for tools/sidecar.py (BASALTPL and BASALTXS sidecar creation, staggering, and verification)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_file as M  # noqa: E402
import sidecar as S  # noqa: E402


def _make_pack(path: Path, *, experts_bytes: int = 12 * 4096, engram_rows: int = 16, row_bytes: int = 4096) -> None:
    experts = bytes((i * 131 + 17) & 0xFF for i in range(experts_bytes))
    engram = bytes((i * 73 + 29) & 0xFF for i in range(engram_rows * row_bytes))
    meta = json.dumps({"arch": "test", "engram": {"n_rows": engram_rows, "row_bytes": row_bytes}}).encode("utf-8")
    w = M.ModelWriter(str(path))
    w.add_bytes("meta", meta)
    w.add_bytes("experts", experts)
    w.add_bytes("engram", engram)
    w.close()


class SidecarTest(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_ple_roundtrip_and_corruption_detection(self) -> None:
        pack = self.tmp / "m.basalt"
        _make_pack(pack)
        out = self.tmp / "m.ple.basaltpl"
        nbytes, _ = S.write_ple(str(pack), str(out))
        self.assertEqual(nbytes, out.stat().st_size)
        S.verify_ple(str(pack), str(out))

        # Flip one payload byte and verify detection
        data = bytearray(out.read_bytes())
        data[S.ALIGN + 7] ^= 0xFF
        out.write_bytes(data)
        with self.assertRaises(ValueError):
            S.verify_ple(str(pack), str(out))

    def test_spill_roundtrip_and_corruption_detection(self) -> None:
        pack = self.tmp / "m.basalt"
        _make_pack(pack, experts_bytes=24 * 4096)
        out = self.tmp / "m.spill.basaltxs"
        nbytes, exts = S.write_spill(str(pack), str(out), ratio=0.5, extent_bytes=4096)
        self.assertEqual(nbytes, out.stat().st_size)
        self.assertGreater(len(exts), 0)
        n_ext, cov = S.verify_spill(str(pack), str(out))
        self.assertEqual(n_ext, len(exts))
        self.assertEqual(cov, 12 * 4096)

        # Flip one payload byte and verify detection
        data = bytearray(out.read_bytes())
        data[-1] ^= 0x01
        out.write_bytes(data)
        with self.assertRaises(ValueError):
            S.verify_spill(str(pack), str(out))

    def test_staggered_multi_drive_phases_cover_full_section(self) -> None:
        sec_bytes = 12 * (4 << 20)
        e0 = S.plan_extents(sec_bytes, 1.0 / 3.0, extent_bytes=4 << 20, phase_index=0, num_phases=3)
        e1 = S.plan_extents(sec_bytes, 1.0 / 3.0, extent_bytes=4 << 20, phase_index=1, num_phases=3)
        e2 = S.plan_extents(sec_bytes, 1.0 / 3.0, extent_bytes=4 << 20, phase_index=2, num_phases=3)
        s0, s1, s2 = {o for o, _ in e0}, {o for o, _ in e1}, {o for o, _ in e2}
        self.assertEqual(len(s0 & s1), 0)
        self.assertEqual(len(s1 & s2), 0)
        self.assertEqual(len(s0 & s2), 0)
        self.assertEqual(len(s0 | s1 | s2), 12)

    def test_uneven_phases_maximize_distinct_blocks(self) -> None:
        # Rounding 11 / 3 to four blocks per drive makes one duplicate unavoidable, not a whole phase.
        for blocks, extent, count in ((11, 4096, 4), (10, 4096, 3), (11, 16 * 4096, 3)):
            with self.subTest(blocks=blocks, extent=extent):
                phases = []
                for phase in range(3):
                    plan = S.plan_extents(blocks * 4096, 1 / 3, extent, phase, 3)
                    pages = [p for off, size in plan for p in range(off, off + size, 4096)]
                    self.assertEqual(pages, sorted(set(pages)))
                    self.assertEqual(len(pages), count)
                    self.assertTrue(all(0 <= p < blocks * 4096 for p in pages))
                    phases.extend(pages)
                self.assertEqual(len(set(phases)), min(blocks, count * 3))

    def test_small_section_wraps_the_last_phase_without_crossing_the_end(self) -> None:
        plan = S.plan_extents(11 * 4096 + 17, 0.6, 16 * 4096, 2, 3)
        self.assertEqual(plan, [(0, 2 * 4096), (7 * 4096, 4 * 4096)])

    def test_cli_inspect_ple_spill_verify(self) -> None:
        pack = self.tmp / "cli.basalt"
        _make_pack(pack, experts_bytes=16 * 4096)
        ple_out = self.tmp / "cli.basaltpl"
        sp0 = self.tmp / "cli.0.basaltxs"
        sp1 = self.tmp / "cli.1.basaltxs"
        self.assertEqual(S.main(["inspect", str(pack)]), 0)
        self.assertEqual(S.main(["ple", str(pack), "--out", str(ple_out)]), 0)
        self.assertEqual(S.main(["spill", str(pack), "--out", str(sp0), "--ratio", "0.5", "--extent-mib", "1", "--phase", "0/2"]), 0)
        self.assertEqual(S.main(["spill", str(pack), "--out", str(sp1), "--ratio", "0.5", "--extent-mib", "1", "--phase", "1/2"]), 0)
        self.assertEqual(S.main(["verify", str(pack), "--ple", str(ple_out), "--spill", str(sp0), "--spill", str(sp1)]), 0)

    def test_refuses_overwriting_source_pack_or_parts(self) -> None:
        pack = self.tmp / "m.basalt"
        _make_pack(pack)
        orig = pack.read_bytes()

        sub = self.tmp / "sub"
        sub.mkdir()
        rel_same = sub / ".." / "m.basalt"
        bad_targets = [pack, rel_same]

        link = self.tmp / "link.basalt"
        try:
            os.symlink(pack, link)
        except (OSError, NotImplementedError):
            pass
        else:
            bad_targets.append(link)

        for target in bad_targets:
            with self.subTest(target=str(target)):
                with self.assertRaises(ValueError):
                    S.write_ple(str(pack), str(target))
                with self.assertRaises(ValueError):
                    S.write_spill(str(pack), str(target))
                self.assertEqual(S.main(["ple", str(pack), "--out", str(target)]), 2)
                self.assertEqual(S.main(["spill", str(pack), "--out", str(target)]), 2)
                self.assertEqual(pack.read_bytes(), orig)

        # Multi-part pack: refuse overwriting any part (part 1 or later parts)
        parts_dir = self.tmp / "parts"
        parts_dir.mkdir()
        parts = M.resplit(str(pack), str(parts_dir), limit=4 << 20)
        self.assertGreater(len(parts), 1)
        part_bytes = {p: Path(p).read_bytes() for p in parts}
        for part in parts:
            with self.subTest(part=os.path.basename(part)):
                with self.assertRaises(ValueError):
                    S.write_ple(parts[0], part)
                with self.assertRaises(ValueError):
                    S.write_spill(parts[0], part)
                self.assertEqual(Path(part).read_bytes(), part_bytes[part])

        # Replacing an existing older sidecar still works
        ple_out = self.tmp / "m.basaltpl"
        sp_out = self.tmp / "m.basaltxs"
        ple_out.write_bytes(b"stale ple")
        sp_out.write_bytes(b"stale spill")
        S.write_ple(str(pack), str(ple_out))
        S.verify_ple(str(pack), str(ple_out))
        S.write_spill(str(pack), str(sp_out), ratio=0.5, extent_bytes=4096)
        S.verify_spill(str(pack), str(sp_out))

    def test_default_extent_size_is_64_mib(self) -> None:
        exts = S.plan_extents(4 << 30, 0.5)
        self.assertEqual(len(exts), 32)
        self.assertTrue(all(length == (64 << 20) for _, length in exts))
        self.assertEqual(sum(length for _, length in exts), 2 << 30)

        pack = self.tmp / "small.basalt"
        _make_pack(pack, experts_bytes=16 * 4096)
        sp_out = self.tmp / "small.basaltxs"
        self.assertEqual(S.main(["spill", str(pack), "--out", str(sp_out)]), 0)
        n_ext, cov = S.verify_spill(str(pack), str(sp_out))
        self.assertEqual(n_ext, 1)
        self.assertEqual(cov, 8 * 4096)

    def test_default_extent_boundary_phases_are_disjoint(self) -> None:
        # With the 64 MiB default extent size, 64 MiB and 96 MiB have total_blocks == 1 and must
        # fall through to the sub-extent phase split so --phase 0/2 and 1/2 stay disjoint (as at
        # the 60 MiB and 128 MiB controls).
        mib = 1 << 20
        for size_mib in (60, 64, 96, 128):
            with self.subTest(size_mib=size_mib):
                half = (size_mib // 2) * mib
                p0 = S.plan_extents(size_mib * mib, 0.5, phase_index=0, num_phases=2)
                p1 = S.plan_extents(size_mib * mib, 0.5, phase_index=1, num_phases=2)
                self.assertEqual(sum(length for _, length in p0), half)
                self.assertEqual(sum(length for _, length in p1), half)
                m0 = {b for off, length in p0 for b in range(off // mib, (off + length) // mib)}
                m1 = {b for off, length in p1 for b in range(off // mib, (off + length) // mib)}
                self.assertEqual(m0 & m1, set())
                self.assertEqual(m0 | m1, set(range(size_mib)))

                with tempfile.TemporaryDirectory() as td:
                    tdir = Path(td)
                    pack = tdir / f"m{size_mib}.basalt"
                    experts = b"".join(bytes([(i + 1) & 0xFF]) * mib for i in range(size_mib))
                    w = M.ModelWriter(str(pack))
                    w.add_bytes("meta", b'{"arch":"test"}')
                    w.add_bytes("experts", experts)
                    w.close()

                    sp0 = tdir / "p0.basaltxs"
                    sp1 = tdir / "p1.basaltxs"
                    self.assertEqual(S.main(["spill", str(pack), "--out", str(sp0), "--phase", "0/2"]), 0)
                    self.assertEqual(S.main(["spill", str(pack), "--out", str(sp1), "--phase", "1/2"]), 0)
                    _, cov0 = S.verify_spill(str(pack), str(sp0))
                    _, cov1 = S.verify_spill(str(pack), str(sp1))
                    self.assertEqual(cov0, half)
                    self.assertEqual(cov1, half)

                    def _payload_marks(path: Path) -> set[int]:
                        with open(path, "rb") as f:
                            _, _, n_ext, _, data_off, _ = S.XS_HEADER.unpack(f.read(S.XS_HEADER.size))
                            self.assertGreater(n_ext, 0)
                            f.seek(data_off)
                            marks: set[int] = set()
                            for _ in range(size_mib // 2):
                                chunk = f.read(mib)
                                self.assertEqual(len(chunk), mib)
                                self.assertEqual(chunk, bytes([chunk[0]]) * mib)
                                marks.add(chunk[0])
                            return marks

                    marks0 = _payload_marks(sp0)
                    marks1 = _payload_marks(sp1)
                    self.assertEqual(len(marks0), size_mib // 2)
                    self.assertEqual(len(marks1), size_mib // 2)
                    self.assertEqual(marks0 & marks1, set())
                    self.assertEqual(marks0 | marks1, set(range(1, size_mib + 1)))


if __name__ == "__main__":
    unittest.main()
