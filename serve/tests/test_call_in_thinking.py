"""A `<tool_call>` the model writes inside its thinking is a call.

The turn's format puts the calls at the end of the turn and a thinking model may write one before closing it. The
call ends the thinking, so the reply needs no second pass to close it (a pass that injects `</think>` and lets the
model write the call again: the agent then saw the call as thinking text and made the call twice).
"""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import CALL_END, CALL_START, ChatTemplate, OutputParser
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
CALL = f"{CALL_START}\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n{CALL_END}"
WIDTHS = (1, 2, 3, 7, 100_000)


def parse(text, width, stream_tools=True):
    p = OutputParser(thinking=True, tools=TOOLS, stream_tools=stream_tools)
    evs = []
    for i in range(0, len(text), width):
        evs += p.feed(text[i:i + width])
    return p, evs + p.finish()


def joined(evs, kind):
    return "".join(e.text or "" for e in evs if e.kind == kind)


def calls(evs):
    return [e.call for e in evs if e.kind == "tool_call"]


class CallInsideTheThinking(unittest.TestCase):
    def test_the_call_is_a_call_and_ends_the_thinking(self):
        text = "let me look\n" + CALL
        for stream_tools in (False, True):
            for width in WIDTHS:
                with self.subTest(stream_tools=stream_tools, width=width):
                    p, evs = parse(text, width, stream_tools)
                    self.assertEqual(joined(evs, "reasoning"), "let me look\n")
                    self.assertEqual(joined(evs, "content"), "")
                    self.assertEqual([c.name for c in calls(evs)], ["bash"])
                    self.assertEqual(calls(evs)[0].arguments, {"command": "ls -la"})
                    self.assertEqual(p.state, "content")

    def test_the_thinking_after_the_call_is_thinking(self):
        # the model goes on thinking after its call: up to its </think> that is reasoning, and the tag is not the answer's
        text = "plan\n" + CALL + "\nmore\n</think>\n\nanswer"
        for stream_tools in (False, True):
            for width in WIDTHS:
                with self.subTest(stream_tools=stream_tools, width=width):
                    _, evs = parse(text, width, stream_tools)
                    self.assertEqual(joined(evs, "reasoning"), "plan\nmore\n")
                    self.assertEqual(joined(evs, "content"), "answer")
                    self.assertEqual([c.name for c in calls(evs)], ["bash"])

    def test_two_calls_written_inside_the_thinking(self):
        text = "plan\n" + CALL + "\n" + CALL
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual([c.arguments["command"] for c in calls(evs)], ["ls -la", "ls -la"])
                self.assertEqual(joined(evs, "reasoning"), "plan\n")

    def test_a_quoted_call_in_a_fence_stays_thinking(self):
        text = ("the format is:\n\n```\n" + CALL + "\n```\n\nthat is how I call it\n</think>\n\n" + CALL)
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual([c.name for c in calls(evs)], ["bash"])     # only the real one
                self.assertIn(CALL_START, joined(evs, "reasoning"))
                self.assertEqual(joined(evs, "reasoning"), text[:text.index("</think>")])

    def test_a_quoted_call_in_an_inline_span_stays_thinking(self):
        text = "a call starts with `<tool_call>` and a name\n</think>\n\nanswer"
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "reasoning"), "a call starts with `<tool_call>` and a name\n")

    def test_an_opener_split_across_tokens_is_not_thinking_text(self):
        p, evs = parse("plan\n<tool_cl", 1)
        self.assertEqual(joined(evs, "reasoning"), "plan\n<tool_cl")       # unfinished: the text it is
        self.assertEqual(calls(evs), [])

    def test_the_quote_state_is_the_line_the_tag_is_on(self):
        # A quote left open on an earlier line is no state at all: the mention test looks at the tag's own line, so a
        # call at the start of a later line is a call, and a call inside a quoted string on its own line is text.
        text = 'a thought with an open quote: " here\nthe next line is clean\n' + CALL
        for width in WIDTHS:
            with self.subTest(width=width, case="earlier line opened a quote"):
                _, evs = parse(text, width)
                self.assertEqual([c.name for c in calls(evs)], ["bash"])
        quoted = 'a quoted example: "plan\n' + CALL + '\nend of the quote"\n'
        for width in WIDTHS:
            with self.subTest(width=width, case="the call starts a line inside a string"):
                # the opening quote is on the previous line: the line-local rule reads this as a call
                _, evs = parse(quoted, width)
                self.assertEqual([c.name for c in calls(evs)], ["bash"])
        same_line = 'a quoted example: "plan ' + CALL + ' end"\n'
        for width in WIDTHS:
            with self.subTest(width=width, case="the call is mid-line inside the string"):
                _, evs = parse(same_line, width)
                self.assertEqual(calls(evs), [])

    def test_a_call_after_the_thinking_is_unchanged(self):
        text = "plan\n</think>\n\n" + CALL
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual(joined(evs, "reasoning"), "plan\n")
                self.assertEqual([c.name for c in calls(evs)], ["bash"])

    def test_a_mid_line_mention_stays_thinking(self):
        # the shape a run against a code-reading task produces: the thinking writes about the tag, mid-sentence
        thought = ("the template reads a `<tool_call>` before its own `</think>`; a call in the middle of"
                   " a sentence is the text it writes about")
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(thought + "\n</think>\n\nanswer", width)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "reasoning"), thought + "\n")
                self.assertEqual(joined(evs, "content"), "answer")

    def test_a_line_start_mention_without_a_name_stays_thinking(self):
        # a line of its own, but no `\n<function=` behind it: still what the thinking writes about
        text = "plan\n<tool_call> is how the turn ends\n</think>\n\nanswer"
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "reasoning"), "plan\n<tool_call> is how the turn ends\n")
                self.assertEqual(joined(evs, "content"), "answer")

    def test_a_mention_then_the_real_call_at_a_line_start(self):
        text = "I will use <tool_call> here\n" + CALL
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual([c.name for c in calls(evs)], ["bash"])
                self.assertEqual(joined(evs, "reasoning"), "I will use <tool_call> here\n")


class ReplyThatEndsInItsCall(unittest.TestCase):
    """The reply the log captured: thinking, its call, the turn's end. One pass, one call, no second generation."""

    def run_reply(self, script):
        tok = ByteTokenizer()
        engine = MockEngine(tok, script, max_context=4096)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.answer_room = 0                            # no thinking budget: its wrap is a pass of its own
        evs = [x for kind, x in svc.run(tok.encode("hi"), True, TOOLS, 400, {}, threading.Event()) if kind == "event"]
        return engine, evs

    def test_the_call_does_not_come_back_as_a_second_call(self):
        engine, evs = self.run_reply("let me look\n" + CALL)
        self.assertEqual([c.name for c in calls(evs)], ["bash"])
        self.assertEqual(joined(evs, "reasoning"), "let me look\n")
        self.assertNotIn(CALL_START, joined(evs, "reasoning"))
        self.assertEqual(len(engine.requests), 1)      # the turn ended in the call: no pass closed the thinking

    def test_a_thinking_only_turn_is_still_closed_by_the_server(self):
        engine, evs = self.run_reply("let me think about it\n")
        self.assertEqual(len(engine.requests), 2)      # ended while thinking: the server closes it and goes on
        self.assertEqual(calls(evs), [])


if __name__ == "__main__":
    unittest.main()
