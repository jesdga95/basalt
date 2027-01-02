"""A reply that ends in tool-call markup the parser read as no call: held back, reported, and written once more.

The shape this comes from (a live reply): the answer leaves a code fence open (a bare fence, a nested ```python block,
its closer, and one more) and then writes a real call at the start of a line.  The parser took the call for an example
inside the fence and sent it as text, so the agent's loop stopped with the markup in its answer.
"""
from __future__ import annotations

import itertools
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, Event
from serve.markup import ToolMarkupHold, dead_markup_tail, markup_names, tool_retry_note
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
CALL = ("<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n"
        "</tool_call>")
STRAY = ("the reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nso the call is read.\n\n" + CALL)
DSML = "\uff5cDSML\uff5c"
DSML_BLOCK = (f"<tool_call><{DSML}tool_calls>\n<{DSML}invoke name=\"bash\">\n"
              f"<{DSML}parameter name=\"command\" string=\"true\">ls</{DSML}parameter>\n"
              f"</{DSML}invoke>\n</{DSML}tool_calls>")


class Tail(unittest.TestCase):
    def test_what_a_text_ends_in(self):
        for text, want in ((CALL, (0, "unreadable")),
                           ("answer\n\n" + CALL, (8, "unreadable")),
                           ("answer\n\n" + CALL + "\nmore", None),
                           ("answer\n\n<tool_call>\n<function=bash>\n", (8, "cut_off")),
                           (STRAY, (83, "unreadable")),          # four fence marks: even, so not "fence"
                           ("x\n```\n" + CALL, (6, "fence")),   # one fence mark: the reply left a fence open
                           ("I will inspect." + DSML_BLOCK, (15, "cut_off")),
                           ("I will inspect." + DSML_BLOCK + "</tool_call>", (15, "unreadable")),
                           ("I wrote `" + DSML_BLOCK + "`", None),
                           ("I wrote ``" + DSML_BLOCK + "``", None),
                           ("I wrote `` `x` " + DSML_BLOCK + "``", None),
                           ("I wrote ``x`` " + DSML_BLOCK, (14, "cut_off"))):
            with self.subTest(text=text[:34]):
                self.assertEqual(dead_markup_tail(text), want)
        self.assertEqual(markup_names(STRAY), ["bash"])

    def test_the_note_says_why(self):
        for reason in ("rejected", "fence", "cut_off", "unreadable"):
            with self.subTest(reason=reason):
                note = tool_retry_note(reason, ["nosuch"], ["bash", "read"])
                self.assertIn("bash, read", note)
                self.assertIn("<function=TOOL_NAME>", note)
        self.assertIn("`nosuch`", tool_retry_note("rejected", ["nosuch"], ["bash"]))


class Hold(unittest.TestCase):
    def test_an_opener_at_a_line_start_is_held_until_the_reply_goes_on(self):
        hold = ToolMarkupHold(armed=True)
        self.assertEqual(hold.push([Event("content", "a `x` b\n")]), [Event("content", "a `x` b\n")])
        self.assertEqual(hold.push([Event("content", CALL)]), [])       # held: the reply may be writing a call
        self.assertEqual(hold.text, CALL)

    def test_a_fenced_example_is_not_held(self):
        hold = ToolMarkupHold(armed=True)
        out = hold.push([Event("content", "example:\n```xml\n" + CALL + "\n```\nDone.")])
        self.assertEqual(hold.held, [])
        self.assertIn(CALL, "".join(e.text or "" for e in out))

    def test_an_unarmed_hold_sends_everything(self):
        hold = ToolMarkupHold(armed=False)
        self.assertEqual(len(hold.push([Event("content", CALL)])), 1)
        self.assertEqual(hold.held, [])

    def test_midline_dsml_is_held_and_prose_mention_goes_out(self):
        for chunked in (False, True):
            with self.subTest(chunked=chunked):
                hold = ToolMarkupHold(armed=True)
                reply = "I will inspect." + DSML_BLOCK
                pieces = ["I will inspect.", "<tool_call>"] + list(DSML_BLOCK[len("<tool_call>"):]) if chunked else [reply]
                out = []
                for p in pieces:
                    out += hold.push([Event("content", p)])
                self.assertEqual("".join(e.text or "" for e in out), "I will inspect.")
                self.assertEqual(hold.text, DSML_BLOCK)
                self.assertEqual(dead_markup_tail(hold.text), (0, "cut_off"))

        for prose in ("Use <tool_call> to call a tool.",
                      "I wrote `" + DSML_BLOCK + "` as an example.",
                      "I wrote ``" + DSML_BLOCK + "`` as an example."):
            for chunked in (False, True):
                with self.subTest(prose=prose[:24], chunked=chunked):
                    hold = ToolMarkupHold(armed=True)
                    head, sep, tail = prose.partition("<tool_call>")
                    pieces = [head, sep] + list(tail) if chunked else [prose]
                    out = []
                    for p in pieces:
                        out += hold.push([Event("content", p)])
                    out += hold.release()
                    self.assertEqual("".join(e.text or "" for e in out), prose)
                    self.assertIsNone(dead_markup_tail(prose))

    def test_every_split_inside_tool_call_opener(self):
        reply = "I will inspect." + DSML_BLOCK
        start = len("I will inspect.")
        for cut in range(start + 1, start + len("<tool_call>")):
            with self.subTest(kind="dsml", cut=cut):
                hold = ToolMarkupHold(armed=True)
                out = hold.push([Event("content", reply[:cut])]) + hold.push([Event("content", reply[cut:])])
                self.assertEqual("".join(e.text or "" for e in out), "I will inspect.")
                self.assertEqual(hold.text, DSML_BLOCK)
                self.assertEqual(dead_markup_tail(hold.text), (0, "cut_off"))

        prose = "Use <tool_call> to call a tool."
        pstart = len("Use ")
        for cut in range(pstart + 1, pstart + len("<tool_call>")):
            with self.subTest(kind="prose", cut=cut):
                hold = ToolMarkupHold(armed=True)
                out = hold.push([Event("content", prose[:cut])]) + hold.push([Event("content", prose[cut:])])
                out += hold.release()
                self.assertEqual("".join(e.text or "" for e in out), prose)
                self.assertEqual(hold.held, [])

        # Double-backtick delimiter split across chunks still keeps the literal example visible.
        lit = "I wrote ``" + DSML_BLOCK + "``"
        hold = ToolMarkupHold(armed=True)
        out = hold.push([Event("content", lit[:9])]) + hold.push([Event("content", lit[9:])])
        self.assertEqual("".join(e.text or "" for e in out), lit)
        self.assertEqual(hold.held, [])
        self.assertIsNone(dead_markup_tail(lit))

        # A false-alarm prefix followed by a real DSML opener still holds the real opener.
        mixed = "Check <toolx" + DSML_BLOCK
        hold = ToolMarkupHold(armed=True)
        out = hold.push([Event("content", mixed[:11])]) + hold.push([Event("content", mixed[11:])])
        self.assertEqual("".join(e.text or "" for e in out), "Check <toolx")
        self.assertEqual(hold.text, DSML_BLOCK)


class Retry(unittest.TestCase):
    def run_reply(self, scripts, max_tokens=2000, tools=None, stream_tools=True):
        class Rec(MockEngine):
            def __init__(self, tok, sc):
                super().__init__(tok, sc, max_context=200000)
                self.prompts = []

            def generate(self, ids, *a, **k):
                self.prompts.append(list(ids))
                yield from super().generate(ids, *a, **k)

        tok = ByteTokenizer()
        engine = Rec(tok, scripts)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        evs, done = [], None
        for kind, x in svc.run(tok.encode("hi"), False, tools if tools is not None else TOOLS, max_tokens, {},
                               threading.Event(), stream_tools=stream_tools):
            if kind == "event":
                evs.append(x)
            elif kind == "done":
                done = x
        text = "".join(e.text or "" for e in evs if e.kind == "content")
        calls = [e.call.name for e in evs if e.kind == "tool_call"]
        return engine, text, calls, done, tok

    def test_a_reply_that_ends_in_stray_markup_is_written_again_once(self):
        engine, text, calls, done, tok = self.run_reply([STRAY, CALL])
        self.assertEqual(len(engine.prompts), 2)                    # one retry, no more
        self.assertEqual(calls, ["bash"])                           # the rewritten call came through
        self.assertNotIn("<function=", text)                        # the dead markup was held back
        self.assertIn(done["tool_markup_retry"]["reason"], ("fence", "unreadable"))
        self.assertIn("Your last reply ended with a tool call that was not run",
                      tok.decode(engine.prompts[1]))           # the note the retry read

    def test_the_prose_before_the_dead_markup_goes_out(self):
        # the hold keeps everything from the first opener, so the retry gives back the answer's own prose and drops
        # only the block that is no call
        reply = ("first part of the answer.\nthe reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\n"
                 "second part of the answer.\n\n" + CALL)
        engine, text, calls, done, _ = self.run_reply([reply, CALL])
        self.assertEqual(calls, ["bash"])
        self.assertIn("first part of the answer.", text)
        self.assertIn("second part of the answer.", text)
        self.assertIn(done["tool_markup_retry"]["reason"], ("fence", "unreadable"))
        self.assertLess(done["tool_markup_retry"]["chars"], len(CALL) + 40)
        self.assertTrue(text.rstrip().endswith("second part of the answer."))   # the dead block is gone

    def test_an_ordinary_call_is_untouched(self):
        engine, text, calls, done, _ = self.run_reply([CALL])
        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(calls, ["bash"])
        self.assertNotIn("tool_markup_retry", done)
        self.assertNotIn("unread_tool_markup", done)

    def test_a_call_that_lacks_only_its_closer_is_taken_as_it_is(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                engine, text, calls, done, _ = self.run_reply([CALL[:-len("\n</tool_call>")], "no call"], stream_tools=stream)
                self.assertEqual((len(engine.prompts), calls, text), (1, ["bash"], ""))
                self.assertNotIn("tool_markup_retry", done)

    def test_a_fenced_example_is_not_retried(self):
        example = "the format is:\n```xml\n" + CALL + "\n```\nDone."
        engine, text, calls, done, _ = self.run_reply([example])
        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(calls, [])
        self.assertIn("<tool_call>", text)
        self.assertNotIn("tool_markup_retry", done)

    def test_a_call_cut_at_max_tokens_is_no_answer_text(self):
        # the token cap ends the reply inside a call: no room to write it again, and its markup is no answer
        head = "answer text.\n\n"
        for tail, stream in itertools.product(("", "second call:\n" + CALL + "\n"), (False, True)):
            with self.subTest(earlier_call=bool(tail), stream=stream):
                reply = (CALL + "\n" + tail if tail else head) + CALL
                engine, text, calls, done, _ = self.run_reply([reply], max_tokens=len(reply) - 40,
                                                              stream_tools=stream)
                self.assertEqual(done["finish"], "length")
                self.assertEqual(len(engine.prompts), 1)
                self.assertNotIn("<function=", text)
                self.assertEqual(calls, ["bash", "bash"] if tail else [])
                if not tail:
                    self.assertEqual(text.strip(), "answer text.")

    def test_the_report_names_what_the_retry_could_not_fix(self):
        # no room for the note: the reply goes out as it is, and the done line says what it ends in
        engine, text, calls, done, _ = self.run_reply([STRAY], max_tokens=300)
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn("unread_tool_markup", done)
        self.assertIn(done["unread_tool_markup"]["reason"], ("fence", "unreadable"))

    def test_empty_retry_restores_dsml_as_text_once(self):
        for stream, prefix, closer in itertools.product((False, True), ("", "Checking."), ("", "</tool_call>")):
            with self.subTest(stream=stream, prefix=prefix, closer=closer):
                reply = prefix + DSML_BLOCK + closer
                engine, text, calls, done, _ = self.run_reply([reply, ""], stream_tools=stream)
                self.assertEqual(len(engine.prompts), 2)
                self.assertEqual((text, calls, done["finish"]), (reply, [], "stop"))

    def test_qwen4_dsml_after_prose_or_newline_is_retried_with_or_without_closer(self):
        from serve.models.qwen4 import MARK, Qwen4

        # Extend ByteTokenizer with Qwen4's marked control tokens so the full Service path sees real tokens.
        class MarkedTok(ByteTokenizer):
            def __init__(self):
                super().__init__()
                tags = list(Qwen4().marked_controls) + list(ByteTokenizer.SPECIALS)
                self._marks = {tag: 300 + i for i, tag in enumerate(dict.fromkeys(tags))}
                self._rev = {v: k for k, v in self._marks.items()}

            def encode(self, text, parse_special=False):
                if not parse_special:
                    return super().encode(text, parse_special=False)
                out, i = [], 0
                while i < len(text):
                    hit = next((m for m in self._marks if text.startswith(m, i)), None)
                    if hit is not None:
                        out.append(self._marks[hit])
                        i += len(hit)
                    else:
                        out.extend(super().encode(text[i], parse_special=False))
                        i += 1
                return out

            def decode(self, ids):
                out, run = [], []
                for tid in ids:
                    if tid in self._rev:
                        if run:
                            out.append(super().decode(run))
                            run.clear()
                        out.append(self._rev[tid])
                    else:
                        run.append(tid)
                if run:
                    out.append(super().decode(run))
                return "".join(out)

        mtok = MarkedTok()
        dsml = (f'<tool_call><{DSML}tool_calls>\n<{DSML}invoke name="bash">\n'
                f'<{DSML}parameter name="command" string="true">ls</{DSML}parameter>\n'
                f'</{DSML}invoke>\n</{DSML}tool_calls>')
        for sep in ("\n", ""):
            for close in (False, True):
                with self.subTest(sep=sep, close=close):
                    bad = "I will inspect." + sep + dsml + ("</tool_call>" if close else "")
                    engine = MockEngine(mtok, [bad, "Done."], max_context=200000)
                    calls_made = []
                    orig = engine.generate
                    def rec(ids, *a, **k):
                        calls_made.append(list(ids))
                        yield from orig(ids, *a, **k)
                    engine.generate = rec
                    svc = Service(engine, mtok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                                  dialect=Qwen4())
                    evs, done = [], None
                    for kind, x in svc.run(mtok.encode("hi"), False, TOOLS, 2000, {}, threading.Event()):
                        if kind == "event":
                            evs.append(x)
                        elif kind == "done":
                            done = x
                    text = "".join(e.text or "" for e in evs if e.kind == "content")
                    self.assertEqual(len(calls_made), 2)
                    self.assertNotIn("DSML", text)
                    self.assertIn("Done.", text)
                    self.assertEqual(done["tool_markup_retry"]["reason"], "unreadable" if close else "cut_off")


if __name__ == "__main__":
    unittest.main()
