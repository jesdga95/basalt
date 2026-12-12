"""--web-port apart from --port: the page and its data live on the web listener, the client APIs on the API
listener, each answering 404 for the other's routes; one socket, as before, when the ports are not split (#2347)."""
import json
import socket
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.config import build_parser, load_config_file
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve" / "chat_template.jinja"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _service(key=""):
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(TEMPLATE))
    svc.api_key = key
    return svc


def _request(port, path, key=None, method="GET", body=None, origin=None):
    url = f"http://127.0.0.1:{port}{path}"
    headers = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if origin:
        headers["Origin"] = origin
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        e.close()
        return e.code, b""


class ParserAndConfig(unittest.TestCase):
    def test_the_defaults_keep_one_socket(self):
        a = build_parser().parse_args([])
        self.assertEqual(a.web_host, "127.0.0.1")
        self.assertIsNone(a.web_port)

    def test_a_config_file_can_set_them(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "basalt.json"
            path.write_text(json.dumps({"version": 2, "server": {"web-host": "127.0.0.1", "web-port": 9001},
                                        "models": [{"model": "m.basalt"}]}), encoding="utf-8")
            cfg = load_config_file(str(path), build_parser())
            self.assertIn("--web-port", cfg.server_argv)
            self.assertEqual(cfg.server_argv[cfg.server_argv.index("--web-port") + 1], "9001")


class SplitListeners(unittest.TestCase):
    def setUp(self):
        self.api_port = _free_port()
        self.web_port = _free_port()

    def _start(self, key=""):
        self.httpd = serve(_service(key), host="127.0.0.1", port=self.api_port,
                           web_host="127.0.0.1", web_port=self.web_port)
        self.addCleanup(self._stop)

    def _stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_the_api_port_answers_only_the_client_apis(self):
        self._start("k3y")
        self.assertEqual(_request(self.api_port, "/")[0], 404)                     # no page through the tunnel
        self.assertEqual(_request(self.api_port, "/api-monitor", "k3y")[0], 404)
        self.assertEqual(_request(self.api_port, "/api/monitor", "k3y")[0], 404)   # the key does not bring them back
        self.assertEqual(_request(self.api_port, "/api/state/stream", "k3y")[0], 404)
        self.assertEqual(_request(self.api_port, "/v1/chat/completions", "k3y", "POST",
                                  {"messages": [{"role": "user", "content": "hi"}]})[0], 200)
        self.assertEqual(_request(self.api_port, "/metrics", "k3y")[0], 200)

    def test_the_web_port_answers_only_the_page_and_its_data(self):
        self._start("k3y")
        status, body = _request(self.web_port, "/")
        self.assertEqual(status, 200)
        self.assertIn(f"http://127.0.0.1:{self.api_port}/".encode(), body)         # the page is given the API origin
        self.assertEqual(_request(self.web_port, "/api/monitor", "k3y")[0], 200)
        self.assertEqual(_request(self.web_port, "/health")[0], 200)
        self.assertEqual(_request(self.web_port, "/v1/chat/completions", "k3y", "POST",
                                  {"messages": [{"role": "user", "content": "hi"}]})[0], 404)
        self.assertEqual(_request(self.web_port, "/metrics", "k3y")[0], 404)

    def test_the_web_port_needs_the_key_for_its_data(self):
        self._start("k3y")
        self.assertEqual(_request(self.web_port, "/api/monitor")[0], 401)
        self.assertEqual(_request(self.web_port, "/api/monitor", "k3y")[0], 200)

    def test_the_page_controls_stay_on_the_web_port(self):
        self._start("k3y")
        origin = f"http://127.0.0.1:{self.web_port}"
        code, _ = _request(self.web_port, "/api/totals-reset", "k3y", "POST", {}, origin)
        self.assertNotEqual(code, 404)
        self.assertEqual(_request(self.api_port, "/api/totals-reset", "k3y", "POST", {}, origin)[0], 404)

    def test_one_socket_serves_both_when_the_ports_are_not_split(self):
        self.httpd = serve(_service("k3y"), host="127.0.0.1", port=self.api_port,
                           web_host="127.0.0.1", web_port=self.api_port)           # equal: one socket
        self.addCleanup(self._stop)
        self.assertFalse(hasattr(self.httpd, "web"))
        port = self.api_port
        self.assertEqual(_request(port, "/")[0], 200)
        self.assertEqual(_request(port, "/api-monitor")[0], 200)
        self.assertEqual(_request(port, "/v1/chat/completions", "k3y", "POST",
                                  {"messages": [{"role": "user", "content": "hi"}]})[0], 200)

    def test_shutdown_takes_the_pair_with_it(self):
        self._start()
        self.httpd.shutdown()
        self.httpd.server_close()
        for port in (self.api_port, self.web_port):
            with self.assertRaises(OSError):
                socket.create_connection(("127.0.0.1", port), timeout=2).close()


if __name__ == "__main__":
    unittest.main()