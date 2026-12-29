"""POST /v1/restart and /models/restart: replace the server process in place, engines and all."""
import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import serve.router as router_mod
import serve.server as server_mod
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import _serves, serve
from serve.router import Router, _exec_restart
from serve.service import Service
from serve.startup import Shared
from serve.util.text import ByteTokenizer


class ResidentEngine(ProcessEngine):
    takes_text = False

    def __init__(self, tok):
        self.reply = MockEngine(tok, "Hello.", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.loaded, self.unloaded, self.progress = False, True, None

    def alive(self):
        return self.loaded

    def restart(self):
        self.loaded, self.unloaded = True, False

    def close(self):
        self.loaded = False

    def unload(self):
        self.close()
        self.unloaded = True

    def generate(self, *args, **kwargs):
        yield from self.reply.generate(*args, **kwargs)


class FakeTimer:
    """Records the delayed exec without running it, so the test process survives the restart."""

    def __init__(self, delay, fn, args):
        self.delay, self.fn, self.args = delay, fn, args
        self.started = False

    def start(self):
        self.started = True


class Restart(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(ResidentEngine(tok), tok,
                           ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.timers = []
        patcher = mock.patch.object(router_mod.threading, "Timer",
                                    lambda delay, fn, args: self.timers.append(FakeTimer(delay, fn, args))
                                    or self.timers[-1])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, json.loads(response.read().decode())

    def test_empty_body_restarts_through_the_running_interpreter(self):
        code, body = self.request("/v1/restart", {})
        self.assertEqual((code, body), (200, {"status": "restarting"}))
        self.assertEqual(len(self.timers), 1)
        timer = self.timers[0]
        self.assertTrue(timer.started)
        self.assertEqual(timer.delay, 0.5)
        router = self.httpd.router
        self.assertFalse(router.restart_requested.is_set())
        timer.fn(*timer.args)
        self.assertTrue(router.restart_requested.is_set())
        with mock.patch.object(router_mod, "_exec_restart") as execute:
            router.exec_restart()
        argv = execute.call_args.args[0]
        self.assertEqual(argv[:3], [sys.executable, "-m", "serve.server"])
        self.assertEqual(argv[3:], sys.argv[1:])   # the fallback replays the original flags, like server.py does

    def test_models_restart_alias_and_named_model(self):
        code, body = self.request("/models/restart", {"model": self.svc.model})
        self.assertEqual((code, body), (200, {"status": "restarting"}))
        self.assertEqual(len(self.timers), 1)

    def test_unknown_model_is_404_and_schedules_nothing(self):
        code, body = self.request("/v1/restart", {"model": "no-such-model"})
        self.assertEqual(code, 404)
        self.assertEqual(self.timers, [])

    def test_other_fields_are_refused(self):
        code, _ = self.request("/v1/restart", {"model": self.svc.model, "extra": 1})
        self.assertEqual(code, 400)
        self.assertEqual(self.timers, [])


class RestartServer(unittest.TestCase):
    def router_with(self, shared):
        svc = Service(ResidentEngine(ByteTokenizer()), ByteTokenizer(),
                      ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        return Router([svc], shared=shared)

    def test_shared_restart_argv_wins(self):
        shared = Shared(None)
        shared.restart_argv = ["/venv/python", "-m", "serve.server", "--port", "8021"]
        with mock.patch.object(router_mod, "_exec_restart") as execute:
            self.router_with(shared).exec_restart()
        execute.assert_called_once_with(shared.restart_argv)

    def test_restart_argv_prefers_the_venv_interpreter(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp) / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            venv.parent.mkdir(parents=True)
            venv.touch()
            with mock.patch.object(server_mod, "ROOT", Path(tmp)), \
                 mock.patch.object(sys, "argv", ["serve", "--port", "8021"]), \
                 mock.patch.object(sys, "prefix", "/base"), mock.patch.object(sys, "base_prefix", "/base"):
                self.assertEqual(server_mod.restart_argv(),
                                 [str(venv), "-m", "serve.server", "--port", "8021"])
        with mock.patch.object(server_mod, "ROOT", Path(tempfile.gettempdir())), \
             mock.patch.object(sys, "argv", ["serve"]), \
             mock.patch.object(sys, "prefix", "/base"), mock.patch.object(sys, "base_prefix", "/base"):
            self.assertEqual(server_mod.restart_argv()[:2], [sys.executable, "-m"])

    def test_restart_argv_keeps_a_venv_interpreter_already_running(self):
        with mock.patch.object(sys, "argv", ["serve", "--port", "8021"]), \
             mock.patch.object(sys, "prefix", "/venv"), mock.patch.object(sys, "base_prefix", "/base"):
            self.assertEqual(server_mod.restart_argv()[:2], [sys.executable, "-m"])

    def test_restart_argv_reruns_a_script_launch_as_a_script(self):
        with mock.patch.object(server_mod, "__package__", ""), \
             mock.patch.object(sys, "argv", ["/tree/serve/server.py", "--port", "8021"]), \
             mock.patch.object(sys, "prefix", "/venv"), mock.patch.object(sys, "base_prefix", "/base"):
            self.assertEqual(server_mod.restart_argv(),
                             [sys.executable, str(Path(server_mod.__file__).resolve()), "--port", "8021"])

    def test_restart_server_makes_the_listen_fd_socket_inheritable(self):
        import socket
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        sock.set_inheritable(False)
        self.addCleanup(sock.close)
        shared = Shared(None)
        shared.listen_socket = sock
        router = self.router_with(shared)
        with mock.patch.object(router_mod.threading, "Timer"):
            router.restart_server()
        self.assertFalse(sock.get_inheritable())
        with mock.patch.object(router_mod, "_exec_restart"):
            router.exec_restart()
        self.assertTrue(sock.get_inheritable())

    def test_restart_routes_live_on_the_web_listener(self):
        self.assertTrue(_serves("/v1/restart", "web"))
        self.assertTrue(_serves("/models/restart", "web"))
        self.assertFalse(_serves("/v1/restart", "api"))
        self.assertFalse(_serves("/models/restart", "api"))

    def test_exec_failure_ends_the_process(self):
        with mock.patch.object(router_mod.os, "execv", side_effect=OSError("gone")), \
             mock.patch.object(router_mod.os, "_exit") as exit_:
            _exec_restart(["/gone/python"])
        exit_.assert_called_once_with(3)


if __name__ == "__main__":
    unittest.main()
