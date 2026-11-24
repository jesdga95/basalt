"""--web-port apart from --port: the page and its data live on the web listener, the client APIs on the API
listener, each answering 404 for the other's routes; one socket, as before, when the ports are not split (#2347)."""
import json
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.config import build_parser, load_config_file
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import Server, api_origin_script, make_handler, serve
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


def _request(port, path, key=None, method="GET", body=None, origin=None, host=None, headers=None):
    url = f"http://127.0.0.1:{port}{path}"
    headers = dict(headers or {})
    if host:
        headers["Host"] = host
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


def _preflight(port, origin, host=None):
    """The Access-Control-Allow-Origin a preflight from `origin` gets on /v1/chat/completions, or None."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", method="OPTIONS",
                                 headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                          "Access-Control-Request-Headers": "authorization, content-type",
                                          **({"Host": host} if host else {})})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.headers.get("Access-Control-Allow-Origin")


class ParserAndConfig(unittest.TestCase):
    def test_the_defaults_keep_one_socket(self):
        a = build_parser().parse_args([])
        self.assertIsNone(a.web_host)
        self.assertIsNone(a.web_port)

    def test_a_config_file_can_set_them(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "basalt.json"
            path.write_text(json.dumps({"version": 2, "server": {"web-host": "127.0.0.1", "web-port": 9001},
                                        "models": [{"model": "m.basalt"}]}), encoding="utf-8")
            cfg = load_config_file(str(path), build_parser())
            self.assertIn("--web-port", cfg.server_argv)
            self.assertEqual(cfg.server_argv[cfg.server_argv.index("--web-port") + 1], "9001")


def _start_refused(*argv):
    """A mock-engine start with `argv`: its exit status and stderr."""
    r = subprocess.run([sys.executable, "-m", "serve.server", "--mock-engine", *argv], cwd=ROOT, capture_output=True,
                       text=True, timeout=60)
    return r.returncode, r.stderr


class Start(unittest.TestCase):
    def test_a_web_port_equal_to_the_port_is_refused(self):
        port = _free_port()
        code, err = _start_refused("--port", str(port), "--web-port", str(port))
        self.assertEqual(code, 2, err)
        self.assertIn("--web-port must differ from --port", err)

    def test_a_web_host_without_a_web_port_is_refused(self):
        code, err = _start_refused("--port", str(_free_port()), "--web-host", "127.0.0.1")
        self.assertEqual(code, 2, err)
        self.assertIn("--web-host needs --web-port N", err)

    def test_the_config_file_form_is_refused_the_same_way(self):
        port = _free_port()
        with tempfile.TemporaryDirectory() as d:
            for server, why in (({"port": port, "web-port": port}, "--web-port must differ from --port"),
                                ({"port": port, "web-host": "127.0.0.1"}, "--web-host needs --web-port N")):
                path = Path(d) / "basalt.json"
                path.write_text(json.dumps({"version": 2, "server": server, "models": [{"model": "m.basalt"}]}),
                                encoding="utf-8")
                code, err = _start_refused("--config", str(path))
                self.assertEqual(code, 2, err)
                self.assertIn(why, err)

    def test_a_web_port_in_use_stops_the_start_and_names_the_flag(self):
        api_port = _free_port()
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            web_port = taken.getsockname()[1]
            r = subprocess.run([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(api_port),
                                "--web-port", str(web_port)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn(f"port {web_port} is in use (--web-port N)", r.stderr)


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
        self.assertEqual(_request(self.api_port, "/status", "k3y")[0], 404)         # it shows the live answer's tail
        self.assertEqual(_request(self.api_port, "/v1/chat/completions", "k3y", "POST",
                                  {"messages": [{"role": "user", "content": "hi"}]})[0], 200)
        self.assertEqual(_request(self.api_port, "/metrics", "k3y")[0], 200)

    def test_the_web_port_answers_only_the_page_and_its_data(self):
        self._start("k3y")
        status, body = _request(self.web_port, "/")
        self.assertEqual(status, 200)
        self.assertEqual(_request(self.web_port, "/api/monitor", "k3y")[0], 200)
        self.assertEqual(_request(self.web_port, "/status")[0], 401)
        self.assertEqual(_request(self.web_port, "/status", "k3y")[0], 200)
        self.assertEqual(_request(self.web_port, "/v1/chat/completions", "k3y", "POST",
                                  {"messages": [{"role": "user", "content": "hi"}]})[0], 404)
        self.assertEqual(_request(self.web_port, "/metrics", "k3y")[0], 404)

    def test_health_answers_on_both(self):
        self._start("k3y")
        for port in (self.api_port, self.web_port):
            self.assertEqual(_request(port, "/health")[0], 200)
            self.assertEqual(_request(port, "/api/health")[0], 200)

    def test_the_page_finds_the_api_by_the_host_it_was_opened_by(self):
        self._start()
        body = _request(self.web_port, "/")[1]
        script = api_origin_script(None, self.api_port)
        self.assertIn(script + b"<script", body)                                    # before every script of the page
        self.assertIn(b"location.hostname", script)
        self.assertIn(f":{self.api_port}/".encode(), script)
        self.assertNotIn(b"127.0.0.1", script)
        self.assertIn(b'"10.0.0.5"', api_origin_script("10.0.0.5", self.api_port))  # an API on an address of its own
        self.assertNotIn(b"</script", api_origin_script("</script>", 1).split(b"</script>")[0])

    def test_one_page_origin_passes_the_api_cors_and_no_other(self):
        self._start("k3y")
        page = f"http://localhost:{self.web_port}"
        self.assertEqual(_preflight(self.api_port, page), page)
        self.assertEqual(_preflight(self.api_port, f"http://127.0.0.1:{self.web_port}"), f"http://127.0.0.1:{self.web_port}")
        lan = f"http://box.lan:{self.web_port}"                                    # opened by a name the API is reached by
        self.assertEqual(_preflight(self.api_port, lan, host=f"box.lan:{self.api_port}"), lan)
        self.assertIsNone(_preflight(self.api_port, f"http://evil.example:{self.web_port}"))
        self.assertIsNone(_preflight(self.api_port, f"http://localhost:{self.web_port + 1}"))
        self.assertIsNone(_preflight(self.api_port, "http://localhost:1" + str(self.web_port)))

    def test_split_page_cors_accepts_omitted_default_ports(self):
        huge = "9" * 5000
        cases = (
            (80, (("http://localhost", None), ("http://127.0.0.1", None), ("http://[::1]", None),
                  ("http://box.lan", "box.lan")),
             ("https://localhost", "http://localhost:8080", "http://localhost:080", f"http://localhost:{huge}")),
            (443, (("https://localhost", None), ("https://[::1]", None)),
             ("http://localhost", "https://localhost:8443", "https://localhost:0443")),
        )
        for web_port, allowed, refused in cases:
            httpd = Server(("127.0.0.1", 0), make_handler(_service("k3y"), surface="api", web_port=web_port))
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                for origin, host in allowed:
                    with self.subTest(web_port=web_port, origin=origin):
                        hdr_host = f"{host}:{port}" if host else None
                        self.assertEqual(_preflight(port, origin, host=hdr_host), origin)
                for origin in refused:
                    with self.subTest(web_port=web_port, refused=origin):
                        self.assertIsNone(_preflight(port, origin))
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_without_a_key_the_page_may_post_to_the_api_and_another_site_may_not(self):
        self._start()
        chat = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(_request(self.api_port, "/v1/chat/completions", None, "POST", chat,
                                  f"http://localhost:{self.web_port}")[0], 200)
        self.assertEqual(_request(self.api_port, "/v1/chat/completions", None, "POST", chat,
                                  f"http://evil.example:{self.web_port}")[0], 403)

    def test_a_web_port_in_use_closes_the_api_socket(self):
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", self.web_port))
            taken.listen()
            with self.assertRaises(OSError):
                serve(_service(), host="127.0.0.1", port=self.api_port, web_host="127.0.0.1", web_port=self.web_port)
        with socket.socket() as again:                                             # the API port is free again
            again.bind(("127.0.0.1", self.api_port))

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

    def test_the_config_and_salty_routes_stay_on_the_web_port(self):
        # they read and change the config file: a client with the key through a tunnel must not reach them, even
        # with an Origin that names the API's own address
        self._start("k3y")
        for path in ("/api/salty/propose", "/api/salty/save", "/api/config/read", "/api/config/check",
                     "/api/config/merge", "/api/config/save"):
            web = _request(self.web_port, path, "k3y", "POST", {}, f"http://127.0.0.1:{self.web_port}")[0]
            self.assertNotEqual(web, 404, path)
            api = _request(self.api_port, path, "k3y", "POST", {}, f"http://127.0.0.1:{self.api_port}")[0]
            self.assertEqual(api, 404, path)

    def test_llama_cpp_s_chat_app_routes_stay_on_the_api_port(self):
        # the app calls /props, /models/load, /tools and /v1 on one address: all of them are the API's
        self._start("k3y")
        for method, path, body in (("GET", "/props", None), ("POST", "/models/load", {"model": "basalt"}),
                                   ("POST", "/models/unload", {"model": "basalt"}),
                                   ("GET", "/tools", None), ("DELETE", "/v1/stream?conv_id=x", None)):
            self.assertNotEqual(_request(self.api_port, path, "k3y", method, body)[0], 404, path)
            self.assertEqual(_request(self.web_port, path, "k3y", method, body)[0], 404, path)

    def test_one_socket_serves_both_without_a_web_port(self):
        self.httpd = serve(_service("k3y"), host="127.0.0.1", port=self.api_port)
        self.addCleanup(self._stop)
        self.assertIsNone(self.httpd.web)
        port = self.api_port
        self.assertEqual(_request(port, "/")[0], 200)
        self.assertEqual(_request(port, "/api-monitor")[0], 200)
        self.assertEqual(_request(port, "/status", "k3y")[0], 200)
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
