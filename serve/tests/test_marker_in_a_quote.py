"""A turn-end marker the answer ends on inside a quote is the text the model writes about, not its turn's end.

A thinking model that is writing about the chat format (`... the parser extracts `<|im_end|>` ...`) emits the real
end-of-turn token while quoting it, and the engine ends the turn there: the answer reached the client cut in the
middle of a sentence. The marker is the text the model was writing, so the reply goes on with it as text.
"""
from __future__ import annotations

import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, OutputParser, ends_in_a_quote
from serve.service import QUOTE_CONTINUE_MAX, Service
from serve.util.text import ByteTokenizer, IM_END

ROOT = Path(__file__).resolve().parents[2]


class EndsInAQuote(unittest.TestCase):
    def test_what_the_answer_ends_on(self):
        for thought, want in (("it extracts `", True), ("it extracts `<|im_end|>", False), ("it extracts `x`", False),
                              ("a fence:\n```", False), ('he said "', True), ("he said \"yes\"", False),
                              ("it is '", True), ("it is 'x'", False), ("", False), ("plain answer", False),
                              # the closing quote alone on the last line: one on the line, two in the answer
                              ('"The plan.\n\nThe end.*\n\n"', False),
                              # a quote opened alone on its line, the answer's only one, is still open
                              ('The marker is:\n"', True)):
            with self.subTest(thought=thought[-20:]):
                p = OutputParser(thinking=False)
                p.feed(thought)
                self.assertEqual(ends_in_a_quote(p), want)


class ReplyOverHttp(unittest.TestCase):
    def run_reply(self, scripts, max_tokens=400):
        tok = ByteTokenizer()
        engine = MockEngine(tok, scripts, max_context=4096)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.answer_room = 0
        evs, done = [], {}
        for kind, x in svc.run(tok.encode("hi"), False, [], max_tokens, {}, threading.Event()):
            if kind == "event":
                evs.append(x)
            elif kind == "done":
                done = x
        text = "".join(e.text or "" for e in evs if e.kind == "content")
        self.last = done
        return engine, text, "".join(e.text or "" for e in evs if e.kind == "reasoning")

    def test_a_quote_that_closes_a_word_is_no_opening_quote(self):
        # "it's called 'strata'" ends in a quote with an odd count on its line, but that quote closes a word: a turn-end
        # marker there is the end of the turn, not a marker the model writes about
        for text in ("It's called 'strata'", "The file is James'", '他回答："', "He said \"yes\""):
            with self.subTest(text=text[-16:]):
                p = OutputParser(thinking=False)
                p.feed(text)
                self.assertFalse(ends_in_a_quote(p))

    def test_the_reply_goes_on_after_a_marker_in_a_quote(self):
        # the first pass ends where the model quotes the marker; the second one writes the rest of the sentence
        engine, text, _ = self.run_reply(["the answer is `", "` closes the mention. Done."])
        self.assertEqual(len(engine.requests), 2)
        self.assertIn("the answer is `<|im_end|>` closes the mention. Done.", text)
        # the prompt handed back carries the marker as text, not as the model's own turn-end token
        marker_as_text = engine.tok.encode(IM_END, parse_special=False)
        self.assertEqual(engine.requests[1][0][-len(marker_as_text) - 1:], engine.tok.encode("`", parse_special=False)
                         + marker_as_text)

    def test_a_plain_end_is_untouched(self):
        engine, text, _ = self.run_reply(["all done here."])
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual(text, "all done here.")

    def test_an_end_after_a_closed_quote_is_untouched(self):
        engine, text, _ = self.run_reply(["it is `x`."])
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual(text, "it is `x`.")

    def test_a_closing_quote_alone_on_the_last_line_ends_the_turn(self):
        # an answer quoted over several lines closes its quote alone on the last line: the turn ends there, once,
        # with no marker written as text (Qwen4-35B-A3B wrote such answers; each pass added a marker and went on)
        engine, text, _ = self.run_reply(['"The plan.\n\nThe end.*\n\n"'])
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual(text, '"The plan.\n\nThe end.*\n\n"')

    def test_each_marker_in_a_quote_is_continued(self):
        # a turn that quotes the marker twice: one continuation each, not one per pass
        engine, text, _ = self.run_reply(["the format is `", "` and `", "` closes it. Done."])
        self.assertEqual(len(engine.requests), 3)
        self.assertEqual(text, "the format is `<|im_end|>` and `<|im_end|>` closes it. Done.")

    def test_a_continuation_with_no_room_left_still_ends_the_turn(self):
        # the marker's pieces cost tokens: a reply at its cap ends there instead of going on
        engine, text, _ = self.run_reply(["it is `"], max_tokens=8)
        self.assertLessEqual(len(engine.requests), 2)
        self.assertEqual(self.last["finish"], "stop")

    def test_the_continuations_are_capped(self):
        # an engine whose every turn ends inside a quote cannot keep the reply going for ever
        tok = ByteTokenizer()
        engine = MockEngine(tok, "it is `", max_context=4096)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.answer_room = 0
        with mock.patch("serve.service.ends_in_a_quote", return_value=True):
            for kind, x in svc.run(tok.encode("hi"), False, [], 2000, {}, threading.Event()):
                if kind == "done":
                    self.last = x
        self.assertEqual(len(engine.requests), QUOTE_CONTINUE_MAX + 1)
        self.assertEqual(self.last["finish"], "stop")      # the cap ends the turn, it does not hang it


if __name__ == "__main__":
    unittest.main()
