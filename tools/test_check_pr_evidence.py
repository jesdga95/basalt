"""Tests of the PR evidence check.

    python3 -m pytest tools/test_check_pr_evidence.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_pr_evidence as ev  # noqa: E402


class NoClaim(unittest.TestCase):
    def test_plain_body(self):
        r = ev.check("docs: fix a typo in the readme\n\nNo code changed.")
        self.assertFalse(r["perf_claim"])
        self.assertFalse(r["quality_claim"])
        self.assertEqual(r["missing"], [])

    def test_memory_footprint_number_is_not_a_claim(self):
        r = ev.check("serve: the RAM bar double-counted the page cache; 2.58 GiB is now reported as 0.16 GiB.")
        self.assertFalse(r["perf_claim"])
        self.assertEqual(r["missing"], [])


class PerfClaim(unittest.TestCase):
    PERF_BODY = ("ABBA on main20: tg struct 99.5 vs 83.2 t/s, pp16384 1,555 t/s, 340 tok/s conv.\n"
                 "RTX 5070 Ti at 300 W, expert slots pinned 4000/4000.\n")

    def test_tps_is_a_claim(self):
        self.assertTrue(ev.check(self.PERF_BODY)["perf_claim"])

    def test_missing_everything(self):
        r = ev.check("This makes decode much faster, 99.5 t/s vs 83.2 t/s.")
        self.assertTrue(r["perf_claim"])
        self.assertEqual(len(r["missing"]), 3)

    def test_revisions_pair(self):
        r = ev.check(self.PERF_BODY + "A = 7240c5f1e, N = 0610c4c2c, order A N N A.\n")
        self.assertFalse(any("revisions" in m for m in r["missing"]))

    def test_revisions_dotted(self):
        r = ev.check(self.PERF_BODY + "candidate 0123456789abcdef0123456789abcdef01234567 against 9f8e7d6.\n")
        self.assertFalse(any("revisions" in m for m in r["missing"]))

    def test_power_limit(self):
        r = ev.check(self.PERF_BODY + "measured at the 360W power limit.\n")
        self.assertFalse(any("power limit" in m for m in r["missing"]))

    def test_link_counts_as_artifact(self):
        r = ev.check(self.PERF_BODY + "raw output: https://github.com/jesdga95/basalt/actions/runs/123\n")
        self.assertFalse(any("artifact" in m for m in r["missing"]))

    def test_fenced_raw_output_counts(self):
        r = ev.check(self.PERF_BODY + "```\nrun 06406 A: 83.2 t/s\nrun 06406 B: 99.5 t/s\n```\n")
        self.assertFalse(any("artifact" in m for m in r["missing"]))

    def test_no_kernel_changes_is_not_a_claim(self):
        body = ("Host-side state hygiene only: no kernel and no numeric path moved, every change is a bound check. "
                "A decode-window measurement would measure nothing that moved.")
        r = ev.check(body)
        self.assertFalse(r["perf_claim"])  # no speed number in the body at all: nothing to demand
        self.assertEqual(r["missing"], [])

    def test_complete_evidence_has_nothing_missing(self):
        body = ("tg struct 99.5 vs 83.2 t/s, 340 tok/s.\n"
                "Candidate 0123456789abcdef0123456789abcdef01234567, baseline 7240c5f1e.\n"
                "RTX 5080 at 360 W, expert tiers pinned.\n"
                "Raw ABBA output: https://gist.github.com/example/abc\n")
        self.assertEqual(ev.check(body)["missing"], [])


class QualityClaim(unittest.TestCase):
    def test_bare_kld_word_with_a_result(self):
        body = "Quality: mean KLD 0.1518 ± 0.0004, top-1 88.56%, PPL ratio 1.0007.\n"
        self.assertTrue(ev.check(body)["quality_claim"])
        self.assertEqual(ev.check(body)["missing"], [])

    def test_kld_claim_without_result(self):
        body = "This format beats the published packs on KLD-100.\n"
        r = ev.check(body)
        self.assertTrue(r["quality_claim"])
        self.assertEqual(len(r["missing"]), 1)

    def test_quality_dataset_link_counts(self):
        body = ("KLD measured with the quality suite: https://huggingface.co/datasets/jesdga/basalt-quality-v2\n"
                "command: python3 -m tools.quality_suite --smoke\n")
        self.assertEqual(ev.check(body)["missing"], [])

    def test_no_numerics_is_not_a_claim(self):
        body = "Every change is host-side; no numerics; no KLD/PPL run (nothing numeric to pair).\n"
        self.assertEqual(ev.check(body)["missing"], [])


if __name__ == "__main__":
    unittest.main()