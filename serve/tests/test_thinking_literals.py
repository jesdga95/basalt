"""A tag inside an assistant's thinking is text, not a marker.

A thinking model can write `<tool_call>` or `</think>` in its thinking, and the server replays that thinking into
the next prompt. As a special token it would teach the model that markup belongs there, so the thinking's tags are
encoded as text; the assistant's answer keeps the call markup a client may replay.
"""
from __future__ import annotations

import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CALL = "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"
MSGS = [{"role": "user", "content": "go"},
        {"role": "assistant", "content": "done: " + CALL, "reasoning_content": "plan\n" + CALL + "\nend"},
        {"role": "user", "content": "next"}]


class TagTokenizer(ByteTokenizer):
    """The byte tokenizer with the thinking and call markers as control tokens, as Qwen's tokenizer has them."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]


class ThinkingLiterals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = TagTokenizer()
        cls.svc = Service(MockEngine(cls.tok, "ok", max_context=4096), cls.tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.open, cls.close = (cls.tok.encode(t, parse_special=True)[0] for t in ("<tool_call>", "</tool_call>"))

    def ids(self, messages, **kw):
        return self.svc.prepare(messages, None, kw)[0]

    def test_the_thinking_s_tags_are_text(self):
        plain = [dict(m, reasoning_content="plan\nend") if "reasoning_content" in m else m for m in MSGS]
        ids, plain_ids = self.ids(MSGS), self.ids(plain)
        self.assertEqual(ids.count(self.open), plain_ids.count(self.open))     # the thinking adds no marker
        self.assertEqual(ids.count(self.close), plain_ids.count(self.close))
        self.assertIn(CALL, self.tok.decode(ids))                             # and the text is all there

    def test_the_answer_keeps_the_markup_it_wrote(self):
        msgs = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": CALL, "reasoning_content": "thinking"},
                {"role": "user", "content": "next"}]
        ids = self.ids(msgs)
        self.assertEqual(ids.count(self.open), 1)
        self.assertEqual(ids.count(self.close), 1)

    def test_a_user_message_keeps_every_tag_as_text(self):
        msgs = [{"role": "user", "content": "quote this: " + CALL}]
        ids = self.ids(msgs)
        self.assertEqual(ids.count(self.open), 0)
        self.assertEqual(ids.count(self.close), 0)
        self.assertIn(CALL, self.tok.decode(ids))

    def test_the_thinking_s_think_tags_stay_text_too(self):
        msgs = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": "ok", "reasoning_content": "it split on `</think>`"},
                {"role": "user", "content": "next"}]
        ids = self.ids(msgs)
        think_close = self.tok.encode("</think>", parse_special=True)[0]
        self.assertEqual(ids.count(think_close), 1)        # the template's own close of the assistant turn
        self.assertIn("it split on `</think>`", self.tok.decode(ids))


if __name__ == "__main__":
    unittest.main()
