"""A turn-end marker the answer ends on inside a quote is the text the model writes about, not its turn's end.

A thinking model that is writing about the chat format (`... the parser extracts `<|im_end|>` ...`) emits the real
end-of-turn token while quoting it, and the engine ends the turn there: the answer reached the client cut in the
middle of a sentence. The marker is the text the model was writing, so the reply goes on with it as text. A quote
that closes one, as at the end of an answer wrapped in quotes, opens nothing: the marker after it ends the turn.
"""
from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, OutputParser, ends_in_a_quote
from serve.handler import serve
from serve.service_core import QUOTE_CONTINUE_MAX
from serve.service import Service
from serve.util.text import ByteTokenizer, IM_END

ROOT = Path(__file__).resolve().parents[2]


class EndsInAQuote(unittest.TestCase):
    def test_what_the_answer_ends_on(self):
        for thought, want in (("it extracts `", True), ("it extracts `<|im_end|>", False), ("it extracts `x`", False),
                              ("a fence:\n```", False), ('he said "', True), ("he said \"yes\"", False),
                              ("it is '", True), ("it is 'x'", False), ("", False), ("plain answer", False),
                              # the quote that closes an answer wrapped in quotes, right after a sentence's end
                              ('"one line.\nthe last line."', False), ("'Ready?\nGo!'", False),
                              ('"I bought the 55" TV.\nIt fits the wall."', False), ("'Is it\nreally?'", False),
                              ("'Roses are red,\nviolets are blue.'", False),
                              ("Run it.`", True),                                      # a backtick there still opens
                              # a double quote after a word or alone on its line, pairing the answer's unescaped ones
                              ('"* one\n* two"', False), ('"* one\n* two\n"', False),
                              ('"Type \\" to quote\nand the end"', False), ('say "a\\"b"', False),
                              ('"Use rstrip("\\\\") here\nand the end"', False),
                              ("print(f'", True),                                      # single quotes are not paired
                              # a quote that opens one
                              ('it said "yes".\nthe marker is "', True), ('set stop="', True), ('{"eos_token":"', True),
                              ('print(f"', True),
                              # after a word, a stray quote earlier pairs an opening quote too: the cost of pairing
                              ('QUOTE = \'"\'\nprint(f"', False),
                              # a mark right after a digit is a measure, whatever else the line holds
                              ("LeBron James is 6'9\"", False), ('27"', False), ("It is 5'", False),
                              ("45\u00b0 30'", False),
                              ('a "small" one is 24"', False), ('- 24"\n- 27"\n- 32"', False),
                              ("the size is 27`", True), ('marker 2 "', True),   # these still open a quote
                              ('stop at v2"', False)):                 # one opened right after a digit: the rule's cost
            for width in (1, 3, 0):                                    # 0: the whole text at once
                with self.subTest(thought=thought[-20:], width=width):
                    p = OutputParser(thinking=False)
                    step = width or len(thought) or 1
                    for i in range(0, len(thought), step):
                        p.feed(thought[i:i + step])
                    self.assertEqual(ends_in_a_quote(p), want)

    def test_a_quote_after_a_space_or_bracket_opens_one_past_a_stray_quote(self):
        # with a stray quote earlier in the answer, as in code, the line's own count decides
        for before in (" ", "\t", "(", "[", "{", ":", "=", ","):
            with self.subTest(before=before):
                p = OutputParser(thinking=False)
                p.feed("QUOTE = '\"'\nx" + before + '"')
                self.assertTrue(ends_in_a_quote(p))

    def test_the_answer_counts_only_its_own_quotes(self):
        # a quote the thinking left unpaired, and text a call check looked ahead at, are not the answer's quotes
        for thinking, text in ((True, 'He said "hi.</think>\n\n"* one\n* two"'),
                               (False, '"* one\n* see the <tool_call> tag"')):
            with self.subTest(text=text[-20:]):
                p = OutputParser(thinking=thinking, tools=[{"name": "run"}])
                p.feed(text)
                self.assertFalse(ends_in_a_quote(p))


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

    def test_an_apostrophe_in_a_word_is_no_quote(self):
        # "it's called 'strata'" holds one pair of quotes and an apostrophe, so a turn-end marker after it ends the turn
        # rather than being read as a marker the model writes about (which forced another pass)
        for text in ("It's called 'strata'", "He said \"yes\"", "the value 'x^2'", "don't rewrite 'x'"):
            with self.subTest(text=text[-16:]):
                p = OutputParser(thinking=False)
                p.feed(text)
                self.assertFalse(ends_in_a_quote(p))
        # a single quote that opens one still does, after a space or a colon, and after a word as in `print(f'`
        for text in ("it is '", "He said: '", "print(f'", '\u4ed6\u56de\u7b54\uff1a"'):
            with self.subTest(text=text[-16:]):
                p = OutputParser(thinking=False)
                p.feed(text)
                self.assertTrue(ends_in_a_quote(p))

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

    def test_an_answer_wrapped_in_quotes_ends_at_its_closing_quote(self):
        # asked to wrap the whole reply in quotes, the model ends its last line with the closing one
        wrapped = '"* Rain feeds rivers.\n* Rain cools the air.'
        for reply in (wrapped + '"', wrapped + '\n"'):
            with self.subTest(reply=reply[-12:]):
                engine, text, _ = self.run_reply([reply])
                self.assertEqual(len(engine.requests), 1)
                self.assertEqual(text, reply)

    def test_an_answer_ending_on_a_measure_ends_there(self):
        # over HTTP, whole and streamed: no marker in the text and no second pass
        for reply in ("LeBron James is 6'9\"", '27"', "It is 5'"):
            for stream in (False, True):
                with self.subTest(reply=reply, stream=stream):
                    tok = ByteTokenizer()
                    engine = MockEngine(tok, [reply, " and more"], max_context=4096)
                    template = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
                    httpd = serve(Service(engine, tok, template), port=0)
                    body = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100,
                            "reasoning_effort": "none", "stream": stream}
                    try:
                        with urllib.request.urlopen(urllib.request.Request(
                                f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}),
                                timeout=30) as r:
                            raw = r.read().decode()
                    finally:
                        httpd.shutdown()
                        httpd.server_close()
                    if stream:
                        chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
                        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
                    else:
                        text = json.loads(raw)["choices"][0]["message"]["content"]
                    self.assertEqual(text, reply)
                    self.assertEqual(len(engine.requests), 1)

    def test_a_marker_quoted_after_a_stray_quote_is_continued(self):
        engine, text, _ = self.run_reply(['QUOTE = \'"\'\nEND = "', '"\nDone.'])
        self.assertEqual(len(engine.requests), 2)
        self.assertEqual(text, 'QUOTE = \'"\'\nEND = "<|im_end|>"\nDone.')

    def test_each_marker_in_double_quotes_is_continued(self):
        engine, text, _ = self.run_reply(['the format is "', '" and "', '" closes it. Done.'])
        self.assertEqual(len(engine.requests), 3)
        self.assertEqual(text, 'the format is "<|im_end|>" and "<|im_end|>" closes it. Done.')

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
