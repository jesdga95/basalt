"""The `thinking_temperature` request key: the GEN line carries think_temp and think_close only as a pair."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.config import checked_sampling  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402


class ThinkingTemperatureKeys(unittest.TestCase):
    def keys(self, sampling):
        return ProcessEngine.sampling_keys(sampling).split()

    def test_pair_is_emitted(self):
        self.assertEqual(self.keys({"temperature": 0.6, "thinking_temperature": 0.9, "think_close": 100}),
                         ["temperature=0.6", "think_temp=0.9", "think_close=100"])

    def test_zero_thinking_temperature_is_a_value(self):
        # 0 is a real thinking temperature (greedy thinking), not a missing field
        self.assertIn("think_temp=0.0", self.keys({"thinking_temperature": 0, "think_close": 7}))

    def test_negative_or_missing_disables(self):
        self.assertNotIn("think_temp", self.keys({"thinking_temperature": -1, "think_close": 7}))
        self.assertNotIn("think_temp", self.keys({"thinking_temperature": 0.9}))
        self.assertNotIn("think_close", self.keys({"thinking_temperature": 0.9}))

    def test_out_of_range_is_refused(self):
        with self.assertRaises(ValueError):
            checked_sampling({"thinking_temperature": -1})
        checked_sampling({"thinking_temperature": 0})
        checked_sampling({"thinking_temperature": 0.9})

    def test_no_thinking_field_is_absent(self):
        self.assertEqual(self.keys({"temperature": 0.7}), ["temperature=0.7"])

    def test_think_close_seq_valid_and_invalid(self):
        checked_sampling({"think_close": -1})
        checked_sampling({"think_close": 0})
        checked_sampling({"think_close_seq": "623,411,30"})
        checked_sampling({"think_close_seq": "1,2,3,4"})
        self.assertIn(
            "think_close_seq=623,411,30",
            self.keys({"thinking_temperature": 0.9, "think_close": 100, "think_close_seq": "623,411,30"}),
        )
        for bad_tc in (-2, "100", True, 1.5):
            with self.subTest(think_close=bad_tc):
                with self.assertRaises(ValueError):
                    checked_sampling({"think_close": bad_tc})
        for bad_seq in ("100\nQUIT", "100\r\nSTOP", "100 200", "", "1,2,3,4,5", "-1", [100, 200], 100):
            with self.subTest(think_close_seq=bad_seq):
                with self.assertRaises(ValueError):
                    checked_sampling({"think_close_seq": bad_seq})
                emitted = ProcessEngine.sampling_keys(
                    {"thinking_temperature": 0.9, "think_close": 100, "think_close_seq": bad_seq}
                )
                self.assertNotIn("think_close_seq=", emitted)
                self.assertNotIn("\n", emitted)
                self.assertNotIn("\r", emitted)


if __name__ == "__main__":
    unittest.main()