"""CommonMark inline backtick run-length matching must close equal-length spans without dispatching quoted examples."""
from __future__ import annotations

import random
import time
import unittest

from serve.frontend import OutputParser, ends_in_a_quote
from serve.output_parser import CodeTracker

CALL = "<tool_call>\n<function=write>\n<parameter=path>\nfile.txt\n</parameter>\n</function>\n</tool_call>"
SCHEMA = [{"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
HEAD = "ok</think>\n\n"
WIDTHS = (1, 3, 7, 0, 100_000)


def _feed_chunks(parser, text: str, width: int):
    evs, rnd, i = [], random.Random(7), 0
    while i < len(text):
        k = width or rnd.randint(1, 9)
        evs += parser.feed(text[i:i + k])
        i += k
    return evs + parser.finish()


def _calls(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


def _content(evs):
    return "".join(e.text or "" for e in evs if e.kind == "content")


class InlineBacktickRunLengths(unittest.TestCase):
    def assert_parsed(self, body: str, want_calls: list[tuple[str, dict]]):
        """Verify OutputParser agrees across chunk widths and stream_tools modes."""
        for width in WIDTHS:
            for stream_tools in (True, False):
                p = OutputParser(thinking=True, tools=SCHEMA, stream_tools=stream_tools)
                evs = _feed_chunks(p, HEAD + body, width)
                self.assertEqual(_calls(evs), want_calls, (width, stream_tools, body))
                if not want_calls:
                    self.assertFalse(any(e.kind in ("tool_start", "tool_args") for e in evs))
                    self.assertEqual(_content(evs), body)

    def test_mismatched_commonmark_run_lengths_keep_tool_call(self):
        """CommonMark matches closing backtick runs strictly by length: ``a ` b`` closes cleanly."""
        want = [("write", {"path": "file.txt"})]
        self.assert_parsed("Literal ``a ` b`` then call.\n" + CALL, want)
        self.assert_parsed("Literal ``a ` b`` " + CALL, want)
        self.assert_parsed("Triple ```x `` y ` z``` done.\n" + CALL, want)
        # Double-backtick wrapping an identifier containing a single backtick (CommonMark-valid)
        self.assert_parsed("Type ``Action`3<A,B,C>`` then call.\n" + CALL, want)

    def test_unclosed_double_backtick_with_inner_single_backtick_still_quotes_call(self):
        """A single backtick inside an open `` span must not close the `` span prematurely."""
        self.assert_parsed("Example ``\ninner ` tick\n" + CALL + "\n``\n", [])
        self.assert_parsed("Example ``inner ` tick " + CALL + "``", [])

    def test_ambiguous_quoted_examples_never_dispatch_tool_calls(self):
        """Ambiguous single-backtick quoted examples must stay quoted across all chunk widths and stream_tools modes."""
        self.assert_parsed("See`1. " + CALL + "`", [])
        self.assert_parsed("See`1<x && y>0 " + CALL + "`", [])
        self.assert_parsed("See `foo`1 and `" + CALL + "`", [])
        for prefix in ("Example`1<BR> ", "See`2<x,y> ", "System.Action`3<T1,T2,T3> "):
            self.assert_parsed(prefix + CALL + "`", [])

    def test_stray_backtick_does_not_change_next_line_delimiters(self):
        prefix = "Type System.Action`3<T>\nSee ``a ` b``"
        self.assert_parsed(prefix + "\n" + CALL, [("write", {"path": "file.txt"})])
        self.assert_parsed(prefix + " and `\n" + CALL + "\n`", [])
        self.assert_parsed("Type System.Action`3<T>\nExample ``\na ` b\n" + CALL + "\n``", [])

    def test_multiline_inline_code_spans(self):
        """Multiline spans opened at EOL stay open until matched by an equal-length run."""
        want = [("write", {"path": "file.txt"})]
        # Closed on a later line with matching length -> call fires
        self.assert_parsed("See ``\nline with ` single\nclose here``\n" + CALL, want)
        # Still open across lines -> call is quoted
        self.assert_parsed("See ``\nline with ` single\n" + CALL + "\n", [])
        # Line starting with inline ```...``` does not open a fence and still closes an open single-backtick span
        self.assert_parsed("See `\n```foo``` closing`\n" + CALL, want)
        # Blank line ends paragraph and resets open span -> call fires
        self.assert_parsed("See ``\nunclosed span\n\n" + CALL, want)

    def test_fenced_code_block_interactions(self):
        """Fenced code blocks quote calls and reset any unclosed inline backtick state."""
        want = [("write", {"path": "file.txt"})]
        self.assert_parsed("```csharp\n// System.Action`3<T1,T2,T3>\n" + CALL + "\n```\n\nDone.", [])
        self.assert_parsed("Use ``a ` b``:\n```python\nx = 1\n```\n" + CALL, want)
        # Unclosed inline backtick immediately before a fence must not leak past the fence
        self.assert_parsed("Look at `\n```\ncode\n```\n" + CALL, want)

    def test_ends_in_a_quote_with_trailing_backtick(self):
        cases = (
            ("it extracts `", True),
            ("Use ``a ` b``", False),
            ("Use ``a ` b`` and `", True),
            ("Use ``a `", False),
            ("look at `\nclosed`", False),
            ("look at ``\nstill open `", False),
        )
        for text, want in cases:
            for width in (1, 3, 0):
                with self.subTest(text=text, width=width):
                    p = OutputParser(thinking=False)
                    step = width or len(text) or 1
                    for i in range(0, len(text), step):
                        p.feed(text[i:i + step])
                    self.assertEqual(ends_in_a_quote(p), want)

    def test_scan_backticks_linear_time(self):
        """Scanning many backtick runs stays strictly O(N)."""
        line = "``" + "a ` " * 10_000 + "b``"
        t0 = time.monotonic()
        self.assertEqual(CodeTracker._scan_backticks(line), (0, False))
        self.assertLess(time.monotonic() - t0, 1.0)


if __name__ == "__main__":
    unittest.main()
