"""The zero-doorbell check launches the server with the slot flag it parses, and can print it without starting one.

    python3 -m unittest tools.test_zero_doorbell_check
"""
import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from tools.zero_doorbell_check import main, server_command


class ZeroDoorbellCommand(unittest.TestCase):
    def test_uses_max_running(self):
        a = SimpleNamespace(model="m.basalt", engine_bin="bin/basalt", port=18192, streams=4)
        cmd = server_command("python3", a, ["--max-context", "4096"])
        self.assertIn("--max-running", cmd)
        self.assertNotIn("--parallel", cmd)
        self.assertEqual(cmd[cmd.index("--max-running") + 1], "4")
        self.assertEqual(cmd[cmd.index("--port") + 1], "18192")
        self.assertEqual(cmd[-1], "--force-zero-doorbell")

    def test_print_command_does_not_start_the_server(self):
        argv = ["zero_doorbell_check.py", "--engine-bin", "bin/basalt", "--model", "m.basalt", "--print-command"]
        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
             mock.patch("tools.zero_doorbell_check.subprocess.Popen", side_effect=AssertionError("must not start")), \
             contextlib.redirect_stdout(out):
            self.assertEqual(main(), 0)
        line = out.getvalue().splitlines()[-1]
        self.assertIn("--max-running 4", line)
        self.assertNotIn("--parallel", line)


if __name__ == "__main__":
    unittest.main()
