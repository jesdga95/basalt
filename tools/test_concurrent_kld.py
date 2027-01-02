"""tools/concurrent_kld.py: the suite is deterministic and windowed, and the report pairs
arms against the base run on common rows."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import concurrent_kld as ck  # noqa: E402
import ppl_gate  # noqa: E402


def row(chunk, pos, kld, same):
    f = ["1"] * 10
    f[0], f[1], f[5], f[6] = str(chunk), str(pos), str(kld), str(same)
    return "\t".join(f) + "\n"


class ConcurrentKld(unittest.TestCase):
    def test_suite_windows_and_kinds(self):
        suite = ck.build_suite(64, 7)
        self.assertTrue(suite)
        self.assertTrue(all(len(e["tokens"]) == 64 for e in suite))
        kinds = {e["kind"] for e in suite}
        self.assertIn("conv", kinds)
        self.assertIn("degenerate-shuffled", kinds)
        again = ck.build_suite(64, 7)
        self.assertEqual(suite, again)

    def test_median_of_even_count_averages_the_middle_pair(self):
        rows = {(0, 0): row(0, 0, 0.10, 1).rstrip("\n").split("\t"),
                (0, 1): row(0, 1, 0.20, 1).rstrip("\n").split("\t")}
        self.assertAlmostEqual(ck.stats(rows)["kld_median"], 0.15)

    def test_report_pairs_against_base(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "base"
            arm = Path(d) / "arm"
            base.mkdir(); arm.mkdir()
            (base / "rows.tsv").write_text(row(0, 0, 0.10, 1) + row(0, 1, 0.20, 0))
            (arm / "rows.tsv").write_text(row(0, 0, 0.13, 1) + row(0, 1, 0.20, 1))
            out = ck.report(str(base), [("arm", str(arm))])
            self.assertEqual(out["arms"]["arm"]["rows"], 2)
            self.assertAlmostEqual(out["arms"]["arm"]["paired_dkld_mean"], 0.015)
            self.assertEqual(out["arms"]["arm"]["identical_pct"], 0.0)

    # chunk 0 pos 256, target 1058: a whole row as ppl_gate writes it
    ROW = "0\t256\t1058\t0.053656\t1.000244\t0.0125\t1\t15226\t15226\t0.811649\n"

    def compare(self, base, arm, refused=False):
        """The report entry and the ppl_gate --diff line for one arm, or a check that both refuse it."""
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("base", base), ("arm", arm)):
                (Path(d) / name).mkdir()
                (Path(d) / name / "rows.tsv").write_text(text)
            report = lambda: ck.report(f"{d}/base", [("arm", f"{d}/arm")])["arms"]["arm"]  # noqa: E731
            line = lambda: ppl_gate.diff(f"{d}/base/rows.tsv", f"{d}/arm/rows.tsv")  # noqa: E731
            if not refused:
                return report(), line()
            for tool in (report, line):
                with self.assertRaisesRegex(SystemExit, "chunk 0 pos 256 pass 1: .*target or reference"):
                    tool()

    def test_other_target_or_reference_is_refused(self):
        for old, new in (("\t1058\t", "\t1059\t"), ("\t1.000244\t", "\t1.000700\t"),
                         ("\t15226\t0.8", "\t15227\t0.8")):
            with self.subTest(new=new):
                self.assertEqual(self.ROW.count(old), 1)
                self.compare(self.ROW, self.ROW.replace(old, new), refused=True)

    def test_float_rounding_of_the_reference_still_pairs(self):
        entry, _ = self.compare(self.ROW, self.ROW.replace("1.000244", "1.000245"))
        self.assertEqual(entry["paired_rows"], 1)

    def test_every_pass_is_counted(self):
        entry, line = self.compare(self.ROW * 2, self.ROW.replace("0.0125", "0.5125") + self.ROW)
        self.assertEqual((entry["rows"], entry["paired_rows"], entry["identical_pct"]), (2, 2, 50.0))
        self.assertAlmostEqual(entry["paired_dkld_mean"], 0.25)
        self.assertIn("rows 2: identical 1 (50.00%)", line)
        self.assertIn("first difference chunk 0 pos 256 pass 1", line)


if __name__ == "__main__":
    unittest.main()
