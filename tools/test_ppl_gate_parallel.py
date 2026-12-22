"""tools/ppl_gate.py --parallel: chunk waves group K chunks over K slots, in order."""

import io
import queue
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import ppl_gate  # noqa: E402


class Waves(unittest.TestCase):
    def test_wave_grouping(self):
        self.assertEqual(ppl_gate.chunk_waves(0, 4), [])
        self.assertEqual(ppl_gate.chunk_waves(4, 4), [[0, 1, 2, 3]])
        self.assertEqual(ppl_gate.chunk_waves(6, 4), [[0, 1, 2, 3], [4, 5]])
        self.assertEqual(ppl_gate.chunk_waves(3, 16), [[0, 1, 2]])


class WaveReplies(unittest.TestCase):
    @staticmethod
    def done(slot):
        return f"BDONE {slot} 252 length 30 0 0 84 5 7 2 0"

    def test_retry_only_waiters_after_other_slots_finish(self):
        # Two slots wait in reverse order. One waits again in the second round.
        replies = queue.Queue()
        sent = []
        rounds = [
            ["BADM 0 1", "BADM 2 2", "BWAIT 3", self.done(2), "BWAIT 1", self.done(0)],
            ["BADM 1 1", "BWAIT 3", self.done(1)],
            ["DONE 0 length 4 0", "BADM 3 1", self.done(3)],
        ]

        def send(lines):
            self.assertTrue(replies.empty())
            for line in rounds[len(sent)]:
                replies.put(line)
            sent.append(lines)

        totals = ppl_gate.run_wave(dict(enumerate("abcd")), send, replies)
        self.assertEqual(["abcd", "bd", "d"], sent)
        self.assertEqual((20, 28, 8, 4, 120), totals)

    def test_failed_or_incomplete_batch(self):
        for lines, error in [
            (["BWAIT 0"], "all slots waiting"),
            (["BADM 0 0"], "not admitted"),
            (["BDONE 0 0 cancel"], "ended early"),
            (["ERR room"], "ERR room"),
            (["BWAIT 2"], "unexpected slot"),
            ([], "engine exited"),
        ]:
            replies = ppl_gate.batch_replies(io.StringIO("\n".join(lines)))
            with self.subTest(lines=lines), self.assertRaisesRegex(RuntimeError, error):
                ppl_gate.run_wave({0: "a"}, lambda _: None, replies)

    def test_stalled_engine(self):
        replies = queue.Queue()
        replies.put("INFO running=0 preempted=1")
        with self.assertRaisesRegex(RuntimeError, "no batch progress"):
            ppl_gate.run_wave({0: "a"}, lambda _: None, replies, timeout=0.01)

    def test_repeated_and_incomplete_rows(self):
        def row(pos):
            return f"0 {pos} 0 0 0 0 0 0 0 0\n"

        with tempfile.TemporaryDirectory() as tmp:
            rows = Path(tmp) / "rows.tsv"
            rows.write_text((row(2) + row(3)) * 2)
            self.assertTrue(ppl_gate.complete_rows(rows, 1, 2, 4, 2))
            rows.write_text(row(2) * 2)
            self.assertFalse(ppl_gate.complete_rows(rows, 1, 2, 4, 1))
            rows.write_text(row(2))
            self.assertFalse(ppl_gate.complete_rows(rows, 1, 2, 4, 1))


if __name__ == "__main__":
    unittest.main()
