"""A crash inside the server process leaves a Python traceback on stderr, not just a dead process.

`basalt serve` runs `python -m serve.server`; importing that module enables `faulthandler`, so a SIGSEGV in the
engine boundary or in a native extension dumps the Python stack of the process. Issue #956 is a crash report
with no traceback to attach to it.
"""
from __future__ import annotations

import signal
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# import the server the way the launcher does, then die of the signal a native crash raises
CRASH = """
import faulthandler
import os
import signal
import sys

import serve.server

if sys.platform == "win32":
    faulthandler._sigsegv()
else:
    os.kill(os.getpid(), signal.SIGSEGV)
"""


class CrashTraceback(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows terminates the process directly for os.kill(SIGSEGV)")
    def test_windows_server_enables_tracebacks(self):
        code = ("import faulthandler; faulthandler.disable(); import serve.server; "
                "assert faulthandler.is_enabled(); faulthandler.dump_traceback()")
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(0, proc.returncode, proc.stderr)
        self.assertIn("<string>", proc.stderr)

    @unittest.skipIf(sys.platform == "win32", "requires POSIX signal delivery and exit status")
    def test_a_segfault_after_the_server_is_imported_dumps_a_python_traceback(self):
        proc = subprocess.run([sys.executable, "-c", CRASH], cwd=ROOT, capture_output=True, text=True,
                              timeout=120)
        if sys.platform == "win32":
            self.assertNotEqual(0, proc.returncode, proc.stderr)
        else:
            self.assertEqual(-signal.SIGSEGV, proc.returncode, proc.stderr)
        self.assertIn("Fatal Python error: Segmentation fault", proc.stderr)
        self.assertIn("<string>", proc.stderr)   # the Python frame that was running, not only the signal name
