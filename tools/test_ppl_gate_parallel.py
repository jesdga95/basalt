"""tools/ppl_gate.py --parallel: chunk waves group K chunks over K slots, in order."""

import sys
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


if __name__ == "__main__":
    unittest.main()
