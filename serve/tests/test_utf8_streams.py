"""serve/server.py: UTF-8 stdout/stderr reconfiguration on startup for piped Windows wrappers."""
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from serve import server
from serve.config import slots_text

ROOT = Path(__file__).resolve().parents[2]


class Utf8Streams(unittest.TestCase):
    def test_main_reconfigures_cp1252_streams_to_utf8_before_wrapping(self):
        out_buf, err_buf = io.BytesIO(), io.BytesIO()
        out = io.TextIOWrapper(out_buf, encoding="cp1252", errors="strict")
        err = io.TextIOWrapper(err_buf, encoding="cp1252", errors="strict")
        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            with mock.patch.object(sys, "stdout", out), \
                 mock.patch.object(sys, "stderr", err), \
                 mock.patch.object(sys, "argv", ["server.py", "--model", "nonexistent_utf8_check.basalt"]):
                with self.assertRaises(SystemExit) as cm:
                    server.main()
                self.assertEqual(cm.exception.code, 2)
                print(slots_text(4, 1048576, True), flush=True)
        finally:
            out.flush()
            err.flush()
            sys.stdout, sys.stderr = orig_out, orig_err

        self.assertEqual((out.encoding.lower(), out.errors), ("utf-8", "replace"))
        self.assertEqual((err.encoding.lower(), err.errors), ("utf-8", "replace"))
        raw = out_buf.getvalue()
        self.assertIn("×".encode("utf-8"), raw)           # b"\xc3\x97"
        self.assertNotIn(b"\xd7", raw)                    # not cp1252 0xD7
        self.assertIn("slots 4 × up to 1048576 ctx", raw.decode("utf-8"))

    def test_streams_without_reconfigure_are_ignored(self):
        with mock.patch.object(sys, "stdout", io.StringIO()), \
             mock.patch.object(sys, "stderr", io.StringIO()):
            server._use_utf8_streams()

    def test_piped_subprocess_emits_utf8_for_multiplication_sign(self):
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
        code = (
            "from serve.server import _use_utf8_streams; "
            "from serve.config import slots_text; "
            "_use_utf8_streams(); "
            "print(slots_text(4, 1048576, True), flush=True)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        self.assertIn(b"\xc3\x97", proc.stdout)
        self.assertNotIn(b"\xd7", proc.stdout)
        self.assertEqual(proc.stdout.decode("utf-8").strip(), "slots 4 × up to 1048576 ctx")


if __name__ == "__main__":
    unittest.main()
