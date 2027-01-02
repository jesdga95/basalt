"""Engine stdout lines the server does not parse (a device-side trap message) land in the engine log, unchanged.
A line whose bytes are not valid UTF-8 is replaced, not fatal: the reader thread keeps parsing after it."""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine, log_unparsed
from serve.util.loglevel import STAMP, WARN, LevelReader

TRAP = "mkb_hang: layer 34 never rang (k_mid wait timed out)"
FAKE = r'''
import sys
print("trap before ready: boot", flush=True)
print("basalt serve: warning: conversation cache: parking refused", file=sys.stderr, flush=True)
print("INFO engine=fake", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN"):
        print("T 65", flush=True)
        print("''' + TRAP + r'''", flush=True)
        print("DONE 1 3 1.0 1.0 length 0 0 0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''

BROKEN = r'''
import sys
sys.stdout.buffer.write(b"mkb_hang: layer 34 never rang \xff\xfe\x80 trap\n")   # bytes that are not UTF-8, mid-line
sys.stdout.buffer.flush()
print("INFO engine=fake", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN"):
        print("T 65", flush=True)
        print("DONE 1 3 1.0 1.0 length 0 0 0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class MissingLogDir(unittest.TestCase):
    """A log folder that is gone (its cache dir was cleaned) must not wedge a start: open() creates the file, not the folder."""

    def test_a_start_recreates_a_missing_log_directory(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "gone" / "engine.log"
            script.write_text(FAKE, encoding="utf-8")
            real = subprocess.Popen
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                    subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = ProcessEngine("basalt", [], log=str(log))
                self.addCleanup(engine.close)
            engine.close()
            self.assertIn("trap before ready: boot", log.read_text(encoding="utf-8"))


class UnparsedStdout(unittest.TestCase):
    def test_a_line_outside_the_protocol_goes_to_the_log_and_nowhere_else(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(FAKE, encoding="utf-8")
            real = subprocess.Popen
            out = io.StringIO()
            with contextlib.redirect_stdout(out), mock.patch.object(
                    subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = ProcessEngine("basalt", [], log=str(log))
                self.addCleanup(engine.close)
                list(engine.generate([1, 2, 3], 4, {}, threading.Event()))
            engine.close()
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines.count(TRAP), 1, lines)
            self.assertEqual(lines.count("trap before ready: boot"), 1, lines)
            for protocol in ("INFO engine=fake", "READY 4096 stop", "T 65"):   # the reply lines stay out of it
                self.assertNotIn(protocol, lines)
            self.assertNotIn(TRAP, out.getvalue())                                # no terminal noise

    def test_the_engines_stderr_lines_reach_the_log_with_their_time(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(FAKE, encoding="utf-8")
            real = subprocess.Popen
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                    subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = ProcessEngine("basalt", [], log=str(log))
                self.addCleanup(engine.close)
            engine.close()
            line = next(x for x in log.read_text(encoding="utf-8").splitlines() if "parking refused" in x)
            self.assertRegex(line, STAMP.pattern + r"basalt serve: warning: conversation cache: parking refused$")
            self.assertEqual(LevelReader().read(line), WARN)                      # the level reads through the stamp

    def test_the_helper_skips_protocol_and_blank_lines_and_a_missing_log(self):
        buf = io.StringIO()
        for line in ("T 5\n", "DONE 1 2 3 4 stop\n", "ERR x\n", "BT 0 1\n", "PROMPT 1 128\n",
                     "PROMPT ERR bad\n", "PMATCH 1 64:64 0:0\n", "auto flags: a 1\n",
                     "TRACE path=/tmp/x.json\n", "TRACE ERR off\n", "\n", "  \n"):
            log_unparsed(line, buf)
        self.assertEqual(buf.getvalue(), "")
        log_unparsed("trap", buf)
        self.assertEqual(buf.getvalue(), "trap\n")
        log_unparsed("trap", subprocess.DEVNULL)                                  # no log file: nothing to write
        log_unparsed("trap", None)
        closed = io.StringIO()
        closed.close()
        log_unparsed("trap", closed)                                              # a closed log is not an error


class BrokenUtf8(unittest.TestCase):
    """One unparseable byte sequence on the pipe (a kernel trap prints what it finds) may not end the reader:
    09f785308 made the engine pipe errors="replace" after a UnicodeDecodeError read as a closed pipe killed the
    pump and every protocol line after it."""

    def test_a_broken_utf8_line_does_not_stop_the_reader_thread(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(BROKEN, encoding="utf-8")
            real = subprocess.Popen
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                    subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = ProcessEngine("basalt", [], log=str(log))                # start reads up to READY through it
                self.addCleanup(engine.close)
                reply = list(engine.generate([1, 2, 3], 4, {}, threading.Event()))
            engine.close()
            self.assertTrue(reply, "the request after the broken line got nothing: the reader thread died")
            text = log.read_text(encoding="utf-8", errors="replace")
            self.assertIn("mkb_hang", text)                                       # the line still reached the log
            self.assertIn("\ufffd", text)                                         # the broken bytes, replaced


if __name__ == "__main__":
    unittest.main()
