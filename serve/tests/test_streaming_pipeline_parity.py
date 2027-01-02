"""Parity and edge-case tests for StopMatcher, CodeTracker and ToolMarkupHold/dead_markup_tail."""
from __future__ import annotations

import random
import re
import unittest

from serve.frontend import CALL_END, CALL_START, FUNC_END, FUNC_START, Event, OutputParser, ends_in_a_quote
from serve.markup import ToolMarkupHold, _line_start, dead_markup_tail
from serve.output_parser import CodeTracker
from serve.util.text import StopMatcher

CALL = (f"{CALL_START}\n{FUNC_START}bash>\n<parameter=command>\necho hi\n</parameter>\n{FUNC_END}\n{CALL_END}")
TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]


def _ref_stop_run(stops: list[str], chunks: list[str]) -> tuple[list[str], str, str | None]:
    """Reference StopMatcher behavior matching the straightforward linear scan."""
    held, hit = "", None
    out: list[str] = []
    for text in chunks:
        if hit is not None:
            out.append("")
            continue
        buf = held + text
        first = None
        for s in stops:
            i = buf.find(s)
            if i >= 0 and (first is None or i < first[0]):
                first = (i, s)
        if first is not None:
            held, hit = "", first[1]
            out.append(buf[:first[0]])
            continue
        keep = 0
        for s in stops:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        held = buf[len(buf) - keep:] if keep else ""
        out.append(buf[:len(buf) - keep])
    flushed = held
    return out, flushed, hit


def _ref_line_start(text: str, at: int) -> bool:
    head = text[:at].rstrip(" \t")
    return not head or head.endswith("\n")


def _ref_dead_markup_tail(text: str) -> tuple[int, str] | None:
    s = text.rstrip()
    start, reason, end = None, None, len(s)
    while True:
        part = s[:end]
        iw = max((m.start() for m in re.finditer(re.escape(CALL_START), part) if _ref_line_start(part, m.start())),
                 default=-1)
        ib = max((m.start() for m in re.finditer(re.escape(FUNC_START), part) if _ref_line_start(part, m.start())),
                 default=-1)
        bare = ib > iw and (iw < 0 or CALL_END in part[iw:ib])
        i = ib if bare else iw
        if i < 0:
            break
        body = part[i:]
        closer = FUNC_END if bare else CALL_END
        k = body.find(closer)
        if k >= 0 and body[k + len(closer):].strip():
            break
        closed = k >= 0
        if reason is None:
            reason = "unreadable" if closed or body.endswith(FUNC_END) else "cut_off"
        elif not closed:
            break
        start, end = i, len(part[:i].rstrip())
    if start is None:
        return None
    if s[:start].count("```") % 2:
        return start, "fence"
    return start, reason


class StopMatcherParity(unittest.TestCase):
    def _check(self, stops: list[str], chunks: list[str]) -> None:
        m = StopMatcher(stops)
        got = [m.push(c) for c in chunks]
        got_flush = m.flush()
        got_hit = m.hit
        ref_out, ref_flush, ref_hit = _ref_stop_run(stops, chunks)
        self.assertEqual((got, got_flush, got_hit), (ref_out, ref_flush, ref_hit))
        self.assertEqual(m.flush(), "")
        if got_hit is not None:
            self.assertEqual(m.push("trailing"), "")

    def test_overlapping_and_tie_breaking(self):
        stop_sets = [
            [],
            ["a"],
            ["a", "ab"],
            ["ab", "a"],
            ["ab", "abc"],
            ["abc", "ab"],
            ["b", "ab"],
            ["ab", "b"],
            ["aba", "bab"],
            ["abcd", "bcde"],
            ["ab", "ab", "abc"],
            [".*", "[a]+", "(x)?", r"\n", "^$", "a|b"],
            ["\n", "\n\n", "\n\nUser:"],
        ]
        texts = [
            "",
            "xabc",
            "xab",
            "ababa",
            "babab",
            "xabcdy",
            "xbcdey",
            "pre.*post",
            "pre[a]+post",
            "pre(x)?post",
            r"pre\npost",
            "pre^$post",
            "prea|bpost",
            "line1\nline2\n\nUser: hi",
            "no stop matches here at all",
        ]
        for stops in stop_sets:
            for text in texts:
                for width in (1, 2, 3, len(text) or 1):
                    chunks = [text[i:i + width] for i in range(0, len(text), width)] if text else [""]
                    with self.subTest(stops=stops, text=text, width=width):
                        self._check(stops, chunks)
                        self._check(stops, ["", *chunks, ""])

    def test_randomized_parity(self):
        rng = random.Random(17)
        alphabet = "abcde\n<>/ "
        for _ in range(80):
            n_stops = rng.randint(1, 10)
            stops = ["".join(rng.choices(alphabet, k=rng.randint(1, 6))) for _ in range(n_stops)]
            text = "".join(rng.choices(alphabet, k=rng.randint(0, 80)))
            chunks: list[str] = []
            pos = 0
            while pos < len(text):
                step = rng.randint(0, 5)
                chunks.append(text[pos:pos + step])
                pos += step
            self._check(stops, chunks)


class CodeTrackerParity(unittest.TestCase):
    def test_direct_instantiation_and_line_property(self):
        c = CodeTracker()
        self.assertEqual(c.line, "")
        c._track("abc")
        self.assertEqual(c.line, "abc")
        c._track("def")
        self.assertEqual(c.line, "abcdef")
        snap = c._snap()
        c._track("ghi\njkl")
        self.assertEqual(c.line, "jkl")
        c._restore(snap)
        self.assertEqual(c.line, "abcdef")
        c.line = ""
        self.assertEqual(c.line, "")
        c.line = "xyz"
        self.assertEqual(c.line, "xyz")
        self.assertEqual(CodeTracker().line, "")

    def test_scan_backticks_edge_cases(self):
        cases = [
            ("", (0, False)),
            ("plain text", (0, False)),
            ("`", (1, True)),
            ("```", (3, True)),
            ("a `b` c", (0, False)),
            ("``x``", (0, False)),
            ("``x", (2, False)),
            ("`a` ``b`` ```c```", (0, False)),
        ]
        for s, want in cases:
            with self.subTest(s=s):
                self.assertEqual(CodeTracker._scan_backticks(s), want)

    def test_large_single_line_stream(self):
        p = OutputParser(thinking=False, tools=TOOLS)
        tok = "abcd"
        n = 40_000
        out_len = 0
        for _ in range(n):
            for ev in p.feed(tok):
                if ev.kind == "content":
                    out_len += len(ev.text)
        for ev in p.finish():
            if ev.kind == "content":
                out_len += len(ev.text)
        self.assertEqual(out_len, n * len(tok))
        self.assertEqual(len(p.line), n * len(tok))
        self.assertFalse(ends_in_a_quote(p))
        p.feed('"')
        self.assertTrue(ends_in_a_quote(p))

    def test_large_multiline_code_fences_quotes_and_backticks(self):
        unit = (
            'Regular prose with "quoted text" and `inline` spans.\n'
            'Another line with escaped \\"quote\\" and plain words.\n'
            "```python\n"
            f"{CALL}\n"
            "```\n"
            "\n"
            f"    {CALL.splitlines()[0]}\n"
            "\n"
            "Stray `backtick in prose line.\n"
        )
        text = unit * 200 + CALL
        ref_parser = OutputParser(thinking=False, tools=TOOLS)
        ref_evs = ref_parser.feed(text) + ref_parser.finish()
        ref_content = "".join(e.text for e in ref_evs if e.kind == "content")
        ref_calls = [(e.call.name, e.call.arguments) for e in ref_evs if e.kind == "tool_call"]
        self.assertEqual(ref_calls, [("bash", {"command": "echo hi"})])

        chunked = OutputParser(thinking=False, tools=TOOLS)
        evs: list[Event] = []
        for i in range(0, len(text), 4):
            evs += chunked.feed(text[i:i + 4])
        evs += chunked.finish()
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), ref_content)
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], ref_calls)
        self.assertEqual(chunked._snap(), ref_parser._snap())


class MarkupParity(unittest.TestCase):
    def test_line_start_edge_cases(self):
        samples = [
            "",
            "abc",
            "  \tabc",
            "x  \tabc",
            "x\n  \tabc",
            "x\r\nabc",
            "x\r  abc",
            "x\n\r  abc",
            "x\n\v  abc",
            "a" * 500 + "   x",
            "a" * 500 + "\n   x",
        ]
        for text in samples:
            for at in range(len(text) + 2):
                with self.subTest(text=text[:16], at=at):
                    self.assertEqual(_line_start(text, at), _ref_line_start(text, at))

    def test_dead_markup_tail_parity(self):
        samples = [
            "",
            "   \n\t  ",
            "plain text without tags",
            CALL,
            CALL + "   \n\t ",
            "answer\n\n" + CALL,
            "answer\n\n" + CALL + "\nmore",
            "answer\n\n" + CALL + "\n" + CALL,
            "answer\n\n" + CALL + "\n" + CALL_END,
            "answer\n\n<tool_call>\n<function=bash>\n",
            "answer\n\n<tool_call>\n<function=bash>\n</function>",
            "answer\n\n<tool_call>\n<function=a>\n<tool_call>\n<function=b>\n</function>\n</tool_call>",
            f"{CALL}\n{FUNC_START}bash>\n<parameter=command>\nls\n</parameter>\n{FUNC_END}",
            f"midline {CALL_START}\n{FUNC_START}bash>\n{FUNC_END}",
            f"midline {CALL_START}\n{FUNC_START}bash>\n{FUNC_END}\ntrailing",
            "  \t" + CALL,
            "x\r" + CALL,
            "   \v  " + CALL,
            "```\n" + CALL,
            "```\n```\n" + CALL,
            f"prefix {CALL_START} inline {FUNC_START}x> text\n" * 30 + CALL,
            f"prefix {CALL_START} inline {FUNC_START}x> text\n" * 30 + CALL + "\ncontinued.",
        ]
        for text in samples:
            with self.subTest(text=text[:40]):
                self.assertEqual(dead_markup_tail(text), _ref_dead_markup_tail(text))

    def test_tool_markup_hold_split_closers_and_large_held_block(self):
        # Test closer split at every boundary across chunks, both releasing on prose and staying held at end
        for opener, closer_block in ((CALL_START, CALL),
                                     (FUNC_START, f"{FUNC_START}bash>\n<parameter=command>\nls\n</parameter>\n{FUNC_END}")):
            for split_at in range(len(opener), len(closer_block)):
                hold = ToolMarkupHold(armed=True)
                out = hold.push([Event("content", "lead\n")])
                self.assertEqual("".join(e.text for e in out), "lead\n")
                self.assertEqual(hold.push([Event("content", closer_block[:split_at])]), [])
                self.assertEqual(hold.push([Event("content", closer_block[split_at:])]), [])
                self.assertTrue(hold.closed)
                self.assertEqual(hold.text, closer_block)
                released = hold.push([Event("content", "\nafter")])
                self.assertEqual("".join(e.text for e in released), closer_block + "\nafter")
                self.assertEqual(hold.held, [])
                self.assertEqual(hold.text, "")
                self.assertFalse(hold.closed)

        # Large held block streamed token-by-token, then split and dropped
        hold = ToolMarkupHold(armed=True)
        self.assertEqual(hold.push([Event("content", "intro\n")]), [Event("content", "intro\n")])
        self.assertEqual(hold.push([Event("content", f"{CALL_START}\n{FUNC_START}bash>\n<parameter=command>\n")]), [])
        for _ in range(5000):
            self.assertEqual(hold.push([Event("content", "xxxx")]), [])
        self.assertFalse(hold.closed)
        self.assertEqual(hold.push([Event("content", f"\n</parameter>\n{FUNC_END}\n{CALL_END}")]), [])
        self.assertTrue(hold.closed)
        full = hold.text
        self.assertTrue(full.startswith(CALL_START) and full.endswith(CALL_END))
        prefix_out = hold.split(12)
        self.assertEqual("".join(e.text for e in prefix_out), full[:12])
        self.assertEqual(hold.text, full[12:])
        self.assertTrue(hold.closed)
        dropped = hold.drop()
        self.assertEqual(dropped, full[12:])
        self.assertEqual(hold.text, "")
        self.assertFalse(hold.closed)


if __name__ == "__main__":
    unittest.main()
