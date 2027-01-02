"""HTTP startup rollback and UI worker lifetime."""
import socket
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.handler_server import Server
from serve.router import Router
from serve.service import Service
from serve.util.text import ByteTokenizer


class HTTPStartup(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        self.svc = Service(MockEngine(tok, "ok"), tok, template)
        self.router = Router([self.svc])
        self.addCleanup(self.router.stop_telemetry)

    def test_stop_during_sampler_construction_retires_the_new_sampler(self):
        from serve.util.telemetry import Telemetry
        created = []

        def construct(**kwargs):
            sampler = Telemetry(**kwargs)
            self.addCleanup(sampler.stop)
            sampler.stop = Mock(wraps=sampler.stop)
            created.append(sampler)
            self.router.stop()
            return sampler

        with patch("serve.util.telemetry.Telemetry", construct):
            self.router.start_telemetry()
            self.router.start_telemetry()
        self.assertEqual(len(created), 1)
        created[0].stop.assert_called_once_with(wait=True)
        self.assertTrue(created[0].stopped())
        self.assertIsNot(getattr(self.svc, "telemetry", None), created[0])

    def test_bind_failure_does_not_leave_a_sampler(self):
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            port = busy.getsockname()[1]
            for api, web in [(port, None), (0, port)]:
                with self.subTest(api=api), self.assertRaises(OSError):
                    serve(self.router, port=api, web_port=web)
                sampler = getattr(self.svc, "telemetry", None)
                self.assertTrue(sampler is None or sampler.stopped())

    def test_api_start_failure_closes_both_listeners(self):
        start = threading.Thread.start
        servers = []

        def fail_api(thread):
            target = getattr(thread, "_target", None)
            if isinstance(getattr(target, "__self__", None), Server):
                servers.append((target.__self__, thread))
                if len(servers) == 2:
                    raise RuntimeError("no API thread")
            start(thread)

        try:
            with patch.object(threading.Thread, "start", fail_api), self.assertRaisesRegex(RuntimeError, "no API"):
                serve(self.router, port=0, web_port=0)
            for server, thread in servers:
                self.assertEqual(server.fileno(), -1)
                if thread.ident is not None:
                    thread.join(2)
                self.assertFalse(thread.is_alive())
            self.assertTrue(self.svc.telemetry.stopped())
        finally:
            for server, thread in servers:
                if thread.is_alive():
                    server.shutdown()
                server.server_close()

    def test_web_start_failure_closes_without_shutdown(self):
        self.router.start_telemetry()
        closed = []
        close = Server.server_close

        def record_close(server):
            close(server)
            closed.append(server)

        with patch.object(Server, "server_close", record_close), \
                patch.object(Server, "shutdown", side_effect=AssertionError("listener never started")), \
                patch.object(threading.Thread, "start", side_effect=RuntimeError("no web thread")):
            with self.assertRaisesRegex(RuntimeError, "no web thread"):
                serve(self.router, port=0, web_port=0)
        self.assertEqual(len(set(closed)), 2)
        self.assertTrue(all(server.fileno() == -1 for server in closed))

    def test_failed_start_preserves_existing_sampler(self):
        self.router.start_telemetry()
        sampler = self.svc.telemetry
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("no thread")):
            with self.assertRaisesRegex(RuntimeError, "no thread"):
                serve(self.router, port=0)
        self.assertIs(self.svc.telemetry, sampler)
        self.assertFalse(sampler.stopped())

    def test_failed_worker_start_allows_shutdown(self):
        server = serve(self.router, port=0)
        state = server.ui_state
        try:
            with patch.object(threading.Thread, "start", side_effect=RuntimeError("no worker")):
                with self.assertRaisesRegex(RuntimeError, "no worker"):
                    state.start()
            server.shutdown()
            server.server_close()
            self.assertEqual(server.fileno(), -1)
            self.assertTrue(self.svc.telemetry.stopped())
        finally:
            if state.worker is not None and state.worker.ident is None:
                state.worker = None
            server.shutdown()
            server.server_close()
