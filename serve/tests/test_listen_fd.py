"""--listen-fd: the server takes a listening socket already open on a descriptor, as systemd socket activation passes
one, instead of binding its own."""
from __future__ import annotations

import errno
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import doctor
from serve.config import build_parser, load_config_file
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import listen_socket, serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
linux_only = unittest.skipUnless(sys.platform == "linux", "a listening socket on a descriptor is a Linux thing")


def listener(kind=socket.SOCK_STREAM, listen=True) -> socket.socket:
    s = socket.socket(socket.AF_INET, kind)
    s.bind(("127.0.0.1", 0))
    if listen:
        s.listen()
    return s


def free_port() -> int:
    with listener(listen=False) as s:
        return s.getsockname()[1]


def status(port: int, path: str) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path)
        return conn.getresponse().status
    finally:
        conn.close()


class Settings(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIsNone(build_parser().parse_args([]).listen_fd)

    def test_a_config_file_can_set_it(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "basalt.json"
            path.write_text(json.dumps({"version": 2, "server": {"listen-fd": 3}, "models": [{"model": "m.basalt"}]}),
                            encoding="utf-8")
            argv = load_config_file(str(path), build_parser()).server_argv
            self.assertEqual(argv[argv.index("--listen-fd") + 1], "3")

    def test_doctor_checks_no_port(self):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "m.basalt"
            model.write_bytes(b"x")
            checks = doctor.settings_checks(["--model", str(model), "--listen-fd", "3"])
        self.assertIn(("port", True, "--listen-fd 3: the socket is passed in, no port is bound"), checks)


@linux_only
class ListenSocket(unittest.TestCase):
    def test_a_listening_tcp_socket_is_taken(self):
        with listener() as s:
            got = listen_socket(os.dup(s.fileno()))
            try:
                self.assertEqual(got.getsockname(), s.getsockname())
            finally:
                got.close()

    def test_no_child_inherits_the_socket(self):
        # systemd passes the socket inheritable; even a child started with close_fds=False must not get it
        with listener() as s:
            fd = os.dup(s.fileno())
            os.set_inheritable(fd, True)
            got = listen_socket(fd)
            try:
                self.assertFalse(got.get_inheritable())
                child = subprocess.run([sys.executable, "-c", f"import os; os.fstat({fd})"], close_fds=False,
                                       capture_output=True, timeout=60)
                self.assertNotEqual(child.returncode, 0, "the child could use the listening socket")
            finally:
                got.close()

    def test_anything_else_is_refused(self):
        for sock in (listener(socket.SOCK_DGRAM, listen=False), listener(listen=False)):
            with sock:
                fd = os.dup(sock.fileno())
                try:
                    with self.assertRaisesRegex(ValueError, f"--listen-fd {fd}: not a listening TCP socket"):
                        listen_socket(fd)
                finally:
                    os.close(fd)
        r, w = os.pipe()
        try:
            with self.assertRaisesRegex(ValueError, f"--listen-fd {r}: not a socket"):
                listen_socket(r)
        finally:
            os.close(r)
            os.close(w)
        with self.assertRaisesRegex(ValueError, "--listen-fd -1: not a socket"):
            listen_socket(-1)

    def test_a_socket_whose_state_cannot_be_read_is_refused(self):
        unreadable = OSError(errno.ENOPROTOOPT, "Protocol not available")
        with listener() as s:
            fd = os.dup(s.fileno())
            try:
                with mock.patch.object(socket.socket, "getsockopt", side_effect=unreadable):
                    with self.assertRaisesRegex(ValueError, f"--listen-fd {fd}: not a listening TCP socket .Protocol not"):
                        listen_socket(fd)
            finally:
                os.close(fd)                            # the refusal leaves the caller's descriptor open


@linux_only
class SplitListeners(unittest.TestCase):
    def test_the_socket_serves_the_apis_and_the_page_binds_its_own_port(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok,
                      ChatTemplate.from_file(ROOT / "serve" / "chat_template.jinja"))
        web_port = free_port()
        with listener() as s:
            api_port = s.getsockname()[1]
            httpd = serve(svc, host="127.0.0.1", port=api_port, web_port=web_port, sock=listen_socket(os.dup(s.fileno())))
            try:
                self.assertEqual(status(api_port, "/v1/models"), 200)
                self.assertEqual(status(api_port, "/"), 404)
                self.assertEqual(status(web_port, "/"), 200)
            finally:
                httpd.shutdown()
                httpd.server_close()


@linux_only
class ServerOnAPassedSocket(unittest.TestCase):
    def serve_on(self, sock, *args, entry=("-m", "serve.server")):
        """Start a mock-engine server on `sock`; returns it and the lines it printed up to its ready line."""
        proc = subprocess.Popen([sys.executable, *entry, "--mock-engine", *args, "--listen-fd",
                                 str(sock.fileno())], cwd=ROOT, pass_fds=(sock.fileno(),),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.wait, 30)
        self.addCleanup(proc.terminate)
        ready, lines = threading.Event(), []

        def read():
            for line in proc.stdout:
                lines.append(line)
                if line.startswith("[server] ready"):
                    ready.set()
        threading.Thread(target=read, daemon=True).start()
        self.assertTrue(ready.wait(60), "".join(lines))
        return proc, lines

    def request_restart(self, sock):
        conn = http.client.HTTPConnection("127.0.0.1", sock.getsockname()[1], timeout=10)
        try:
            conn.request("POST", "/v1/restart", "{}", {"Content-Type": "application/json"})
            response = conn.getresponse()
            self.assertEqual((response.status, json.load(response)), (200, {"status": "restarting"}))
        finally:
            conn.close()

    def test_restart_waits_for_engine_quit_before_exec(self):
        # A child of the engine anchor loses its parent thread at exec, even though the server PID survives.
        stub = """import sys, time
from pathlib import Path
if sys.stdin.readline().strip() == 'QUIT':
    time.sleep(0.2)
    Path(sys.argv[1]).write_text('saved')
"""
        replacement = """import os, socket, sys
from pathlib import Path
sock = socket.socket(fileno=int(sys.argv[2]))
assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
assert Path(sys.argv[1]).read_text() == 'saved'
assert os.getpid() == int(sys.argv[3])
"""
        with tempfile.TemporaryDirectory() as tmp, listener() as sock:
            marker = str(Path(tmp) / "saved")
            entry = f"""import os, subprocess, sys
from serve import server
from serve.engine import lifeline
from serve.engine.mock import MockEngine
child = lifeline.popen([sys.executable, '-c', {stub!r}, {marker!r}], stdin=subprocess.PIPE, text=True)
MockEngine.close = lambda self: child.communicate('QUIT\\n', timeout=10)
server.restart_argv = lambda: [sys.executable, '-c', {replacement!r}, {marker!r}, str({sock.fileno()}), str(os.getpid())]
sys.exit(server.main())
"""
            proc, lines = self.serve_on(sock, entry=("-c", entry))
            self.request_restart(sock)
            self.assertEqual(proc.wait(30), 0, "".join(lines))

    def test_stop_during_restart_cancels_exec(self):
        # Deliver each signal inside close(), without racing a timer against server start-up.
        for signum, saved in (("SIGTERM", True), ("SIGINT", False)):
            with self.subTest(signal=signum), tempfile.TemporaryDirectory() as tmp, listener() as sock:
                marker = Path(tmp) / "close"
                entry = f"""import signal, sys
from pathlib import Path
from serve import server
from serve.engine.mock import MockEngine
def close(self):
    marker = Path({str(marker)!r})
    marker.write_text("started")
    signal.raise_signal(signal.{signum})
    marker.write_text("saved")
MockEngine.close = close
server.restart_argv = lambda: [sys.executable, "-c", "raise SystemExit(42)"]
sys.exit(server.main())
"""
                proc, lines = self.serve_on(sock, entry=("-c", entry))
                self.request_restart(sock)
                result = proc.wait(30)
                self.assertEqual(marker.read_text(), "saved" if saved else "started")
                self.assertEqual(result, 0, "".join(lines))

    def test_the_server_answers_on_the_socket_and_binds_nothing(self):
        with listener() as s, listener() as busy:
            port = busy.getsockname()[1]                # --port is taken: a server that binds would refuse it
            _, lines = self.serve_on(s, "--port", str(port))
            ready_line = next(x for x in lines if x.startswith("[server] ready"))
            self.assertIn(f"127.0.0.1:{s.getsockname()[1]}/v1", ready_line)
            self.assertIn(f"listen-fd={s.fileno()}", ready_line)
            self.assertIn(f"[server] warning  --port {port} not used: --listen-fd {s.fileno()} is on "
                          f"127.0.0.1:{s.getsockname()[1]}\n", lines)
            deadline = time.monotonic() + 30           # 503 while the models are checked, then 200
            while (got := status(s.getsockname()[1], "/health")) == 503 and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(got, 200)

    def test_a_host_and_port_that_match_the_socket_say_nothing(self):
        with listener() as s:
            _, lines = self.serve_on(s, "--host", "127.0.0.1", "--port", str(s.getsockname()[1]))
            self.assertFalse([x for x in lines if "not used" in x], "".join(lines))

    def test_a_descriptor_that_is_no_socket_stops_the_start(self):
        proc = subprocess.run([sys.executable, "-m", "serve.server", "--mock-engine", "--listen-fd", "0"], cwd=ROOT,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--listen-fd 0: not a socket", proc.stderr)


if __name__ == "__main__":
    unittest.main()
