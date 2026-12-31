"""Whole-turn fitting uses the rendered prompt, without settling the engine's token count."""
import unittest
from unittest import mock

from serve.prompt import CTX_SLACK, FIT_PROMPT_RESERVE, PromptText, fit_turns
from serve.util.text import ByteTokenizer


def render(messages):
    return PromptText(ByteTokenizer(), "".join(m["content"] for m in messages))


class FitPrompt(unittest.TestCase):
    def test_keep_system_and_latest_tool_exchange_at_exact_boundary(self):
        messages = [{"role": "system", "content": "A"},
                    {"role": "user", "content": "old"},
                    {"role": "assistant", "content": "call"},
                    {"role": "tool", "content": "result"},
                    {"role": "system", "content": "B"},
                    {"role": "user", "content": "新"},
                    {"role": "assistant", "content": "use"},
                    {"role": "tool", "content": "data"}]
        expected = "AB新usedata"
        count = len(expected.encode())
        ctx = CTX_SLACK + FIT_PROMPT_RESERVE + count
        with mock.patch("builtins.print") as log:
            prompt = fit_turns(messages, ctx, render)
            self.assertEqual(prompt.text, expected)
            self.assertIsNone(prompt.n)
            log.assert_called_once()
            self.assertIn(f"dropped 3 oldest message(s); prompt {count} tokens", log.call_args.args[0])
        with mock.patch("builtins.print") as log:
            full = fit_turns(messages, ctx + len("oldcallresult"), render)
            self.assertEqual(full.text, render(messages).text)
            log.assert_not_called()

    def test_long_history_keeps_the_largest_fitting_suffix(self):
        messages = [{"role": "user", "content": f"{i:03}"} for i in range(256)]
        probe = mock.Mock(side_effect=render)
        prompt = fit_turns(messages, CTX_SLACK + FIT_PROMPT_RESERVE + 3 * 83, probe)
        self.assertEqual(prompt.text, render(messages[-83:]).text)
        self.assertLessEqual(probe.call_count, 18)

    def test_small_context_keeps_history_when_one_token_remains(self):
        messages = [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}]
        self.assertEqual(fit_turns(messages, CTX_SLACK + 7, render).text, "onetwo")
        self.assertEqual(fit_turns(messages, CTX_SLACK + 6, render).text, "two")
