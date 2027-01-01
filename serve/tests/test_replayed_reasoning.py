"""An earlier turn's thinking is read from a message's "reasoning_content" or "reasoning". No engine, no pack."""
from __future__ import annotations

import unittest

from serve.frontend import openai_to_messages


def replayed(**fields) -> dict:
    messages, _, _ = openai_to_messages({"messages": [
        {"role": "user", "content": "Pick a number."},
        {"role": "assistant", "content": "21", **fields},
        {"role": "user", "content": "Double it."}]})
    return messages[1]


class ReplayedReasoning(unittest.TestCase):
    def test_either_name_gives_the_same_message(self):
        want = replayed(reasoning_content="odd, small")
        self.assertEqual(want["reasoning_content"], "odd, small")
        self.assertEqual(replayed(reasoning="odd, small"), want)

    def test_reasoning_content_wins_over_reasoning(self):
        self.assertEqual(replayed(reasoning_content="a", reasoning="b")["reasoning_content"], "a")

    def test_null_reasoning_content_falls_to_reasoning(self):
        self.assertEqual(replayed(reasoning_content=None, reasoning="b")["reasoning_content"], "b")

    def test_no_thinking_adds_no_field(self):
        for fields in ({}, {"reasoning": None}, {"reasoning": ""}, {"reasoning_content": ""}):
            self.assertNotIn("reasoning_content", replayed(**fields), fields)

    def test_a_non_string_is_refused_by_its_name(self):
        for name in ("reasoning_content", "reasoning"):
            with self.assertRaisesRegex(ValueError, f"^{name} must be a string"):
                replayed(**{name: {"text": "odd"}})


if __name__ == "__main__":
    unittest.main()
