"""The production input thread compares and frees held prompts independently of slot commands."""
import subprocess
import sys
import unittest


ENGINE = None


class PromptProtocol(unittest.TestCase):
    def run_protocol(self, lines):
        result = subprocess.run([ENGINE, "--prompt-protocol"], input="\n".join(lines) + "\n",
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.splitlines()

    def test_exact_common_shorter_self_empty_and_missing_handles(self):
        lines = self.run_protocol(["PROMPTI 1,2,3,4", "PROMPTI 1,2,3,9", "PROMPTI 1,2",
                                   "PROMPTI", "PHEAD 1 1,2,3,4,999", "PHEAD 999 1,2", "PHEAD 1"])
        self.assertEqual(lines, ["PROMPT 1 4", "PROMPT 2 4", "PROMPT 3 2", "PROMPT ERR bad request: token list was empty",
                                 "PHEAD 1 1:0 2:3 3:2 4:0 999:0", "PHEAD 999 1:0 2:0", "PHEAD 1"])

    def test_malformed_queries_are_refused_without_consuming_control_lines(self):
        bad = ["PHEAD 0 1", "PHEAD -1 1", "PHEAD 1 -1", "PHEAD 1 2,", "PHEAD 1 ,2",
               "PHEAD 1 2,,3", "PHEAD 18446744073709551616 1", "PHEAD 1 18446744073709551616",
               "PHEAD 1 2 extra", "PHEAD 1 " + ",".join(str(i) for i in range(1, 90))]
        lines = self.run_protocol(["PROMPTI 1,2", *bad, "PHEAD 1 999"])
        self.assertEqual(lines[0], "PROMPT 1 2")
        self.assertEqual(lines[-1], "PHEAD 1 999:0")
        self.assertEqual(lines[1:-1],
                         ["PHEAD ERR bad request: expected a prompt handle and a bounded list of handles"] * len(bad))

    def test_free_precedes_the_next_hold_when_the_table_is_full(self):
        cap = 64 + 4 * 6
        setup = ["PROMPTI 1,2,3"] * cap
        lines = self.run_protocol([*setup, "PFREE 2", "PROMPTI 1,2,4", f"PHEAD {cap + 1} 1,2,{cap}"])
        self.assertEqual(lines[:cap], [f"PROMPT {i} 3" for i in range(1, cap + 1)])
        self.assertEqual(lines[cap:], [f"PROMPT {cap + 1} 3", f"PHEAD {cap + 1} 1:2 2:0 {cap}:2"])

    def test_stale_candidates_are_zero_after_bounded_table_eviction(self):
        cap = 64 + 4 * 6
        setup = ["PROMPTI 1,2,3"] * (cap + 1)
        candidates = ",".join(str(i) for i in range(1, cap + 1))
        lines = self.run_protocol([*setup, f"PHEAD {cap + 1} {candidates}"])
        self.assertEqual(lines[-1], f"PHEAD {cap + 1} 1:0 " + " ".join(f"{i}:3" for i in range(2, cap + 1)))


if __name__ == "__main__":
    ENGINE = sys.argv.pop(1)
    unittest.main()
