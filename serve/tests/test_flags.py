"""Reading engine flags from words: a value that is not an integer is left for the engine to refuse by name."""
from __future__ import annotations

import unittest

from serve.engine.flags import flag_int, flag_value


class FlagIntTests(unittest.TestCase):
    def test_reads_the_last_whole_number(self):
        self.assertEqual(flag_int(["--max-context", "8192", "--max-context", "16384"], "--max-context"), 16384)

    def test_absent_flag_or_missing_value_is_none(self):
        self.assertIsNone(flag_int([], "--max-context"))
        self.assertIsNone(flag_int(["--max-context"], "--max-context"))

    def test_value_that_is_not_an_integer_is_none_not_an_exception(self):
        # `--max-context 8k` used to end the server in a traceback before the engine could name the flag
        for bad in ("8k", "abc", "1.5", ""):
            self.assertIsNone(flag_int(["--max-context", bad], "--max-context"), bad)
            self.assertEqual(flag_value(["--max-context", bad], "--max-context"), bad)


if __name__ == "__main__":
    unittest.main()
