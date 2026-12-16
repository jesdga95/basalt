"""A `<tool_call>` inside a code fence (``` or ~~~) or inline code in the visible answer is text, not a call."""
from __future__ import annotations

import json
import random
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, OutputParser
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
THINK_END = "</think>"
CTX = 4096
CALL = "<tool_call>\n<function=write>\n<parameter=path>\nfile.txt\n</parameter>\n</function>\n</tool_call>"
RM = CALL.replace("file.txt", "rm -rf build")
PROPS = {"path": {"type": "string"}}
SCHEMA = [{"name": "write", "parameters": {"properties": PROPS}}]
WIDTHS = (1, 2, 3, 7, 0, 100_000)


def parse(text, width, tools=SCHEMA, stream_tools=True):
    """Events for `text` fed `width` characters at a time (0 = random 1-9, seeded)."""
    p = OutputParser(thinking=True, tools=tools, stream_tools=stream_tools)
    evs, rnd, i = [], random.Random(7), 0
    while i < len(text):
        k = width or rnd.randint(1, 9)
        evs += p.feed(text[i:i + k])
        i += k
    return evs + p.finish()


def calls(evs):
    return [e.call.name for e in evs if e.kind == "tool_call"]


class VisibleAnswer(unittest.TestCase):
    HEAD = "ok</think>\n\n"

    def run_all(self, text):
        res = set()
        for width in WIDTHS:
            for st in (True, False):
                evs = parse(text, width, SCHEMA, st)
                res.add((tuple(calls(evs)), "".join(e.text for e in evs if e.kind == "content")))
        self.assertEqual(len(res), 1, res)               # every chunking agrees
        return res.pop()

    def test_quoted_calls_stay_text(self):
        for body in ("Format:\n```xml\n" + RM + "\n```\nDone.", "Format:\n~~~\n" + RM + "\n~~~\nDone.",
                     "Use `" + RM + "` like this.", "Use `x`, then `\n" + RM + "`", "```\n" + RM,
                     "Text\n\n```python\nx = 1\n```\n```\n" + CALL):
            with self.subTest(body=body[:30]):
                got, text = self.run_all(self.HEAD + body)
                self.assertEqual(got, ())
                self.assertEqual(text, body)             # nothing lost

    def test_real_calls_still_fire(self):
        for body in (CALL, "Let me do it.\n\n" + CALL, "Let me do it. " + CALL, "```\ncode\n```\n" + CALL,
                     "`a` and `b` " + CALL, "~~~\nx\n~~~\n\n" + CALL):
            with self.subTest(body=body[:30]):
                self.assertEqual(self.run_all(self.HEAD + body)[0], ("write",))
        self.assertEqual(self.run_all(self.HEAD + CALL + "\n" + CALL)[0], ("write", "write"))

    def test_a_mentioned_tag_with_no_call_behind_it_is_text(self):
        # the answer writes about the tag: a mention in a sentence, a line of its own, or prose behind the opener
        for body in ("A tag like <tool_call> opens a call.", "plan\n<tool_call> is how the turn ends\nDone.",
                     "Doing it.\n<tool_call> ...", "<tool_call>\nnot a call\n"):
            with self.subTest(body=body[:30]):
                got, text = self.run_all(self.HEAD + body)
                self.assertEqual(got, ())
                self.assertEqual(text, body)             # nothing lost

    def test_an_opener_the_turn_ends_on_is_text(self):
        got, text = self.run_all(self.HEAD + "Doing it.\n<tool_call>")
        self.assertEqual(got, ())
        self.assertEqual(text, "Doing it.\n<tool_call>")

    def test_without_thinking(self):
        p = OutputParser(thinking=False, tools=SCHEMA)
        evs = p.feed("```\n" + RM + "\n```") + p.finish()
        self.assertEqual(calls(evs), [])


class FenceTheThinkingEndedInside(unittest.TestCase):
    """A fence the thinking ends inside still holds the answer, so the answer's fence lines pair up as written."""

    def test_an_inherited_fence_does_not_hide_the_answer_s_call(self):
        # the thinking left a fence open and the answer never closes it: that fence pairs the answer's fence lines,
        # but it does not turn a call the model wrote in its answer into text
        text = ("Let me sketch:\n```python\nx = 1\n" + THINK_END + "\nSure, running bash now:\n" + CALL)
        for width in WIDTHS:
            for st in (True, False):
                with self.subTest(width=width, stream_tools=st):
                    evs = parse(text, width, SCHEMA, st)
                    self.assertEqual(calls(evs), ["write"])

    def test_a_call_after_it_is_a_call(self):
        # the model ends its thinking inside a code block, then closes the block in its answer and makes a call
        text = ("looking at the loop\n```python\nif t in self.stop_ids:\n" + THINK_END + "\n    break\n```\n\n"
                "That is how it ends.\n\n" + CALL)
        for width in WIDTHS:
            for st in (True, False):
                with self.subTest(width=width, stream_tools=st):
                    evs = parse(text, width, SCHEMA, st)
                    self.assertEqual(calls(evs), ["write"])
                    self.assertNotIn(CALL, "".join(e.text or "" for e in evs if e.kind == "content"))

    def test_a_quoted_call_inside_it_stays_text(self):
        # and a call written inside that block is still an example
        text = "looking at it\n```\n" + CALL + "\n```\n" + THINK_END + "\n\nDone."
        for width in WIDTHS:
            with self.subTest(width=width):
                self.assertEqual(calls(parse(text, width)), [])


class TheAnswerSOwnBlock(unittest.TestCase):
    """A block the answer opens has an info string or not; the thinking's abandoned fence must not confuse the two."""

    def test_the_answer_s_own_block_replaces_the_fence_the_thinking_left_open(self):
        # ```python carries an info string, so it cannot close the thinking's fence: it opens the answer's own block,
        # whose closing ``` ends it, and a call after it is a call
        text = ("Let me sketch:\n```python\nx = 1\n" + THINK_END + "\nHere is the snippet:\n```python\n"
                "print('hi')\n```\nNow running bash:\n" + CALL)
        for width in WIDTHS:
            for st in (True, False):
                with self.subTest(width=width, stream_tools=st):
                    self.assertEqual(calls(parse(text, width, SCHEMA, st)), ["write"])

    def test_a_quoted_example_in_the_answer_s_own_block_stays_text(self):
        # the mirror: the answer's ```xml block quotes a call, and the thinking's stray fence must not turn it into one
        text = ("sketch:\n```python\nx = 1\n" + THINK_END + "\nformat example:\n```xml\n" + CALL + "\n```\nDone.")
        for width in WIDTHS:
            with self.subTest(width=width):
                self.assertEqual(calls(parse(text, width)), [])

    def test_a_call_right_after_it_is_a_call(self):
        # the thinking is cut inside a code block (its budget, or the model moving on) and the answer is the call,
        # alone or behind a sentence: the block the thinking left open quotes nothing
        cut = "the check becomes\n```python\nif is_scalar(other):\n   \n\nI have thought about this long enough."
        for lead in ("", "\n\n", "No network, so I build it by hand.", "A cleaner design:\n\n"):
            for width in WIDTHS:
                for st in (True, False):
                    with self.subTest(lead=lead, width=width, stream_tools=st):
                        evs = parse(cut + THINK_END + lead + CALL, width, SCHEMA, st)
                        self.assertEqual(calls(evs), ["write"])
                        self.assertNotIn("<tool_call>", "".join(e.text or "" for e in evs if e.kind == "content"))

    def test_a_block_of_the_answer_then_a_call(self):
        # the answer does not go on in the thinking's block: it writes one of its own, whole, then calls
        text = ("so far\n```python\nx = 1\n" + THINK_END + "\n\nThe plan:\n```\nstep one\n```\n\n" + CALL)
        for width in WIDTHS:
            with self.subTest(width=width):
                self.assertEqual(calls(parse(text, width)), ["write"])

    def test_a_closing_fence_on_the_last_line_closes_it(self):
        # the thinking's last line is its block's closing fence, with no newline before the tag: nothing is left
        # open, so a call the answer quotes in a block of its own is still an example
        thinking = "the loop\n```python\nbreak\n```"
        for width in WIDTHS:
            with self.subTest(width=width):
                self.assertEqual(calls(parse(thinking + THINK_END + "\n\n" + CALL, width)), ["write"])
                self.assertEqual(calls(parse(thinking + THINK_END + "\n\nFor example:\n```\n" + RM + "\n```\n", width)), [])

    def test_a_call_quoted_in_a_block_of_the_answer_stays_text(self):
        # the thinking ends inside a block it never closes; the answer opens a block of its own and quotes a call in
        # it: that call is an example, as it is when the thinking closed its block
        open_backticks = "so far\n```\nx = 1\n" + THINK_END + "\n\n"
        open_tildes = "so far\n~~~\nx = 1\n" + THINK_END + "\n\n"
        for text in (open_backticks + "Example:\n~~~text\n" + RM + "\n~~~\nDone.",
                     open_backticks + "Example:\n```\n" + RM + "\n```\nDone.",
                     open_backticks + "Example:\n\n```\n" + RM + "\n```\nok",
                     open_tildes + "```python\n" + RM + "\n```\nok"):
            for width in WIDTHS:
                for st in (True, False):
                    with self.subTest(text=text[-40:], width=width, stream_tools=st):
                        evs = parse(text, width, SCHEMA, st)
                        self.assertEqual(calls(evs), [])
                        self.assertIn(RM, "".join(e.text or "" for e in evs if e.kind == "content"))


class OverHttp(unittest.TestCase):
    """The same rules through the real server: OpenAI chat (whole and streamed), Anthropic and Responses."""

    def ask(self, script, max_tokens=800):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, script, max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        msgs = [{"role": "user", "content": "save my notes"}]
        reqs = {
            "openai": ("/v1/chat/completions", {"tools": [{"type": "function", "function": {
                "name": "write", "parameters": {"type": "object", "properties": PROPS}}}], "messages": msgs,
                "max_tokens": max_tokens}),
            "anthropic": ("/v1/messages", {"tools": [{"name": "write", "input_schema": {
                "type": "object", "properties": PROPS}}], "messages": msgs, "max_tokens": max_tokens}),
            "responses": ("/v1/responses", {"tools": [{"type": "function", "name": "write", "parameters": {
                "type": "object", "properties": PROPS}}], "input": "save my notes", "max_output_tokens": max_tokens}),
        }
        out = {}
        try:
            for api, (path, body) in reqs.items():
                for stream in (False, True):
                    req = urllib.request.Request(base + path, data=json.dumps(dict(body, model="basalt", stream=stream)).encode(),
                                                 headers={"Content-Type": "application/json",
                                                          "anthropic-version": "2023-06-01"})
                    with urllib.request.urlopen(req, timeout=30) as r:
                        raw = r.read().decode()
                    out[api, stream] = self.tool_uses(api, stream, raw)
        finally:
            httpd.shutdown()
            httpd.server_close()
        return out

    @staticmethod
    def tool_uses(api, stream, raw):
        """How many tool calls the answer carries."""
        if not stream:
            m = json.loads(raw)
            if api == "openai":
                return len(m["choices"][0]["message"].get("tool_calls") or [])
            if api == "anthropic":
                return sum(b["type"] == "tool_use" for b in m["content"])
            return sum(o["type"] == "function_call" for o in m["output"])
        evs = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        if api == "openai":
            return len({tc["index"] for e in evs for c in e["choices"] for tc in c["delta"].get("tool_calls") or []})
        if api == "anthropic":
            return sum(e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use" for e in evs)
        return sum(e["type"] == "response.output_item.added" and e["item"]["type"] == "function_call" for e in evs)

    def test_visible_answer_fences_on_all_three_apis(self):
        for name, body, want in (("fence", "Format:\n```xml\n" + RM + "\n```\nDone.", 0),
                                 ("inline", "Use `" + RM + "` here.", 0),
                                 ("real", "Doing it.\n\n" + CALL, 1)):
            with self.subTest(name):
                a = self.ask("ok</think>\n\n" + body)
                self.assertEqual(set(a.values()), {want}, a)


if __name__ == "__main__":
    unittest.main()
