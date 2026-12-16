"""--quiet: the per-request lines skip stdout and go to the console's log page (the sink) instead."""
from __future__ import annotations

import contextlib
import io
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import serve.service_core as service_core  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096


class DoneLineEngine(MockEngine):
    """The mock engine whose `last` comes from a DONE line, parsed as ProcessEngine parses it."""

    def __init__(self, *a, done_lines=(), **kw):
        super().__init__(*a, **kw)
        self.done_lines = list(done_lines)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        try:
            yield from super().generate(ids, max_new, sampling, cancel, embeddings)
        finally:
            ProcessEngine._parse_done(self, self.done_lines.pop(0))


class InfoLineRouting(unittest.TestCase):
    """info_line prints by default; with QUIET the line goes to the sink and nowhere on stdout."""

    def setUp(self):
        self.saved = service_core.QUIET, service_core.QUIET_SINK
        self.addCleanup(lambda: setattr(service_core, "QUIET", self.saved[0]) or
                        setattr(service_core, "QUIET_SINK", self.saved[1]))

    def test_default_prints(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            service_core.info_line("[server] a line")
        self.assertIn("[server] a line", out.getvalue())

    def test_quiet_goes_to_the_sink(self):
        lines = []
        service_core.QUIET, service_core.QUIET_SINK = True, lines.append
        with contextlib.redirect_stdout(io.StringIO()) as out:
            service_core.info_line("[server] a line")
        self.assertNotIn("a line", out.getvalue())
        self.assertEqual(lines, ["[server] a line"])

    def test_quiet_without_a_sink_prints_nowhere(self):
        service_core.QUIET = True
        with contextlib.redirect_stdout(io.StringIO()) as out:
            service_core.info_line("[server] a line")
        self.assertEqual(out.getvalue(), "")


class QuietDoneLine(unittest.TestCase):
    """A request's done summary skips stdout with QUIET on and reaches the sink instead."""

    def run_request(self, quiet: bool):
        tok = ByteTokenizer()
        engine = DoneLineEngine(tok, "</think>\n\nok", max_context=CTX, done_lines=["DONE 4 20 40.0 30.0 stop"])
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        sink = []
        service_core.QUIET, service_core.QUIET_SINK = quiet, (sink.append if quiet else None)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                list(svc.run(tok.encode("hi"), False, None, 10, {}, threading.Event()))
        finally:
            service_core.QUIET, service_core.QUIET_SINK = False, None
        return out.getvalue(), sink

    def test_done_line_moves_to_the_sink(self):
        out, sink = self.run_request(True)
        self.assertNotIn(" done ", out)
        self.assertTrue(any(" done " in line for line in sink))

    def test_done_line_prints_without_quiet(self):
        out, sink = self.run_request(False)
        self.assertIn(" done ", out)
        self.assertEqual(sink, [])


if __name__ == "__main__":
    unittest.main()