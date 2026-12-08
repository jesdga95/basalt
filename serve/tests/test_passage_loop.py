"""The passage-loop guard on synthetic thinking: loops of short and long passages end it; prose, a file written out
three times and a table of near-identical rows do not."""
import collections
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.passage_loop import COVERAGE, EVERY, SEEN_BEFORE, WINDOW, PassageLoop  # noqa: E402

RING = 8192
VOCAB = 150_000


def prose(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(VOCAB) for _ in range(n)]


def looping(period: int, lead: int = 3000, total: int = 20000) -> list[int]:
    """`lead` tokens of prose, then one `period`-token passage restated with a 0.3% drift per token, the rate at which
    a real loop writes a window it has not written before."""
    rng = random.Random(period)
    out, unit = prose(rng, lead), prose(rng, period)
    while len(out) < total:
        out += [rng.randrange(VOCAB) if rng.random() < 0.003 else t for t in unit]
    return out


def run(ids: list[int], ring: int = RING) -> tuple[int | None, float]:
    """The token at which the guard first fires, and the highest score of its checks."""
    guard, fired, peak = PassageLoop(ring), None, 0.0
    for i, t in enumerate(ids):
        if guard.push(t) is not None and fired is None:
            fired = i + 1
        if guard.since == 0 and 2 * len(guard.tokens) >= ring:
            peak = max(peak, guard.score())
    return fired, peak


def score_of(ids: list[int]) -> float:
    """The score from scratch: the share of windows whose window the ring already holds SEEN_BEFORE times."""
    seen, repeated = collections.Counter(), 0
    windows = [tuple(ids[k:k + WINDOW]) for k in range(len(ids) - WINDOW + 1)]
    for w in windows:
        repeated += seen[w] >= SEEN_BEFORE
        seen[w] += 1
    return 100.0 * repeated / len(windows)


class PassageLoopTest(unittest.TestCase):
    def test_loops_end_the_thinking(self):
        for period in (59, 100, 300, 650, 1500):
            with self.subTest(period=period):
                fired, peak = run(looping(period))
                self.assertIsNotNone(fired, f"peak {peak:.1f}")
                self.assertGreater(peak, COVERAGE + 15)

    def test_prose_and_rewritten_files_stay(self):
        rng = random.Random(7)
        self.assertEqual(run(prose(rng, 30000)), (None, 0.0))
        for size in (1300, 2700):          # a file written out in full three times between notes
            with self.subTest(file=size):
                f, ids = prose(rng, size), prose(rng, 800)
                for _ in range(3):
                    ids += f + prose(rng, 400)
                fired, peak = run(ids)
                self.assertIsNone(fired)
                self.assertLess(peak, COVERAGE - 15)

    def test_a_table_of_similar_rows_stays(self):
        rng = random.Random(8)
        ids = prose(rng, 800)
        for i in range(400):
            ids += [11, 22, 33, 44, 55, 66, 77, 88, 99, 1000 + i, 5, 6, 7, 8000 + i, 9, 10]
        self.assertIsNone(run(ids)[0])

    def test_the_kept_score_is_the_score_of_the_ring(self):
        rng = random.Random(9)
        ids = looping(300, lead=500, total=3000) + prose(rng, 700)
        guard = PassageLoop(1024)
        for i, t in enumerate(ids):
            guard.push(t)
            if i % 97 == 0 and len(guard.tokens) >= WINDOW:
                self.assertAlmostEqual(guard.score(), score_of(ids[max(0, i + 1 - 1024):i + 1]))

    def test_checks_every_interval_once_half_full(self):
        guard = PassageLoop(2 * EVERY)
        fired = [i + 1 for i in range(4 * EVERY) if guard.push(i % 4) is not None]
        self.assertEqual(fired[0], EVERY)
        self.assertTrue(all(i % EVERY == 0 for i in fired))
        small = PassageLoop(8 * EVERY)
        self.assertEqual([i for i in range(4 * EVERY - 1) if small.push(i % 4) is not None], [])


if __name__ == "__main__":
    unittest.main()
