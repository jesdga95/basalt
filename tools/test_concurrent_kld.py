"""tools/concurrent_kld.py: the suite is deterministic and windowed, and the report pairs
arms against the base run on common rows."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import concurrent_kld as ck  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
