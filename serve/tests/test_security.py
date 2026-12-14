"""The Host check (DNS rebinding) and Origin check for requests without an API key, against the mock engine."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.handler import CONTROL_BODY_MAX, POST_ONLY_PATHS, Server, make_handler, serve  # noqa: E402
from serve.handler_chat import HOSTED_TOOLS_NOTED_MAX  # noqa: E402
from serve.security import (allowed_hosts_of, api_key_from_file, api_key_of, host_allowed, host_name,  # noqa: E402
                            host_names_for, key_matches, origin_allowed, page_origin)
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOCAL = {"localhost", "127.0.0.1", "::1"}


class HostNames(unittest.TestCase):
    def test_host_name(self):
        self.assertEqual(host_name("Example.COM:8080"), "example.com")
        self.assertEqual(host_name("localhost"), "localhost")
        self.assertEqual(host_name("[::1]:8095"), "::1")
        self.assertEqual(host_name("[::1]"), "::1")
        self.assertEqual(host_name("host.example.com."), "host.example.com")
        self.assertEqual(host_name("localhost:" + "9" * 5000), "localhost")
        for bad in ("", "a:b", "[]", "[]:80", "[::1", "[::1]x", "[::1]:", "localhost:",
                    "localhost:\xb2", "[::1]:\xb2", "a b", "evil.com/x"):
            self.assertEqual(host_name(bad), "", bad)

    def test_allowed_hosts_of(self):
        self.assertEqual(allowed_hosts_of(None), [])
        self.assertEqual(allowed_hosts_of("host.Example.com"), ["host.example.com"])
        self.assertEqual(allowed_hosts_of(["https://a.example.com:8443/x", ".example.org", "*", "box", "nas.lan"]),
                         ["a.example.com", ".example.org", "*", "box", "nas.lan"])
        for bad in (["bad name"], 5, [3], "http://"):
            with self.assertRaises(ValueError):
                allowed_hosts_of(bad)

    def test_names_from_the_bind_address(self):
        with mock.patch("serve.security.lan_addresses", return_value=["192.168.1.20"]):
            self.assertEqual(host_names_for("127.0.0.1"), LOCAL)                 # this PC only: nothing else
            self.assertEqual(host_names_for("localhost"), LOCAL)
            names = host_names_for("0.0.0.0")                                    # other devices too
            self.assertIn(socket.gethostname().lower(), names)
            self.assertIn(socket.gethostname().lower() + ".local", names)
            self.assertIn("192.168.1.20", names)
            self.assertIn("10.0.0.7", host_names_for("10.0.0.7"))
            names = host_names_for("127.0.0.1", ["host.example.com", "*"], ["https://chat.example.net"])
            self.assertTrue({"host.example.com", "chat.example.net"} <= names)
            self.assertNotIn("*", names)


class HostCheck(unittest.TestCase):
    def test_accepted(self):
        for host in ("localhost:8095", "LOCALHOST", "127.0.0.1:1", "[::1]:8095", "192.168.1.20:8095", "[fe80::1]",
                     "app.localhost:8095", None, "", "box:8095", "a.example.org", "example.org:443"):
            self.assertTrue(host_allowed(host, LOCAL | {"box", ".example.org"}), host)

    def test_refused(self):
        # a rebinding page sends its own name; lookalikes of allowed names stay out
        for host in ("evil.example.com", "evil.example.com:8095", "localhost.evil.com", "127.0.0.1.nip.io",
                     "box.evil.com", "xexample.org", "bad host", "a:b:c:d:e:f:g:h:i"):
            self.assertFalse(host_allowed(host, LOCAL | {"box", ".example.org"}), host)

    def test_any_host(self):
        self.assertTrue(host_allowed("evil.example.com", LOCAL, any_host=True))


class OriginCheck(unittest.TestCase):
    def test_accepted(self):
        names = LOCAL | {"box"}
        self.assertTrue(origin_allowed("http://127.0.0.1:8095", "127.0.0.1:8095", names))      # the server's own page
        self.assertTrue(origin_allowed("http://192.168.1.20:8095", "192.168.1.20:8095", names))  # ... by LAN IP
        self.assertTrue(origin_allowed("http://localhost:3000", "127.0.0.1:8095", names))      # a local app
        self.assertTrue(origin_allowed("http://[::1]:3000/", "127.0.0.1:8095", names))
        self.assertTrue(origin_allowed("https://box", "127.0.0.1:8095", names))
        self.assertTrue(origin_allowed("https://chat.example.com", "x", names, ["https://chat.example.com"]))
        self.assertTrue(origin_allowed("https://any.example.com", "x", names, ["*"]))           # cors_origins ["*"]
        # browser extensions and desktop apps: no web site can send another scheme than http(s) (or "null")
        for origin in ("chrome-extension://abcdef", "moz-extension://1234-5678", "app://."):
            self.assertTrue(origin_allowed(origin, "127.0.0.1:8095", names), origin)

    def test_refused(self):
        names = LOCAL | {"box"}
        for origin in ("http://evil.example.com", "http://1.2.3.4", "http://192.168.1.99:8095", "null", "",
                       "http://localhost.evil.com", "https://box.evil.com", "://x"):
            self.assertFalse(origin_allowed(origin, "127.0.0.1:8095", names, ["https://chat.example.com"]), origin)


class PageOrigin(unittest.TestCase):
    def test_default_and_explicit_ports(self):
        names = LOCAL | {".example.org"}
        for origin, host, port in (
            ("http://localhost", "localhost:8095", 80),
            ("http://localhost:80", "localhost:8095", 80),
            ("https://localhost", "localhost:8095", 443),
            ("https://localhost:443", "localhost:8095", 443),
            ("http://127.0.0.1", "127.0.0.1:8095", 80),
            ("http://[::1]", "[::1]:8095", 80),
            ("https://[::1]", "[::1]:8095", 443),
            ("http://[::1]:8080", "[::1]:8095", 8080),
            ("http://box.lan", "box.lan:8095", 80),
            ("https://app.example.org", "127.0.0.1:8095", 443),
            ("http://LOCALHOST", "localhost:8095", 80),
            ("http://localhost.:80", "localhost:8095", 80),
            ("http://localhost:443", "localhost:8095", 443),
            ("https://localhost:80", "localhost:8095", 80),
        ):
            self.assertTrue(page_origin(origin, host, names, port), (origin, host, port))
        for origin, host, port in (
            ("https://localhost", "localhost:8095", 80),
            ("http://localhost", "localhost:8095", 443),
            ("http://localhost", "localhost:8095", 8080),
            ("http://localhost:8080", "localhost:8095", 80),
            ("http://localhost:080", "localhost:8095", 80),
            ("http://localhost:08080", "localhost:8095", 8080),
            ("http://evil.example.com", "localhost:8095", 80),
            ("http://::1", "[::1]:8095", 80),
            ("http://fe80::8080", "fe80::8080", 8080),
            ("http://localhost:" + "9" * 5000, "localhost:8095", 80),
        ):
            self.assertFalse(page_origin(origin, host, names, port), (origin, host, port))


class OverHttp(unittest.TestCase):
    """The checks in the running server, as a browser and as curl/the SDKs send their requests."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok", max_context=4096), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = None

    def start(self, host="127.0.0.1", **attrs):
        for k, v in attrs.items():
            setattr(self.svc, k, v)
        self.httpd = serve(self.svc, host=host, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()

    def req(self, method, path, body=None, headers=None, host=None):
        """(status, JSON, what the server printed); `host` replaces the Host header http.client sends."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = dict(headers or {})
        if host is not None:
            h["Host"] = host
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                c.request(method, path, body=data, headers=h)
                r = c.getresponse()
                raw = r.read()
            return r.status, json.loads(raw) if raw[:1] in (b"{", b"[") else raw, out.getvalue()
        finally:
            c.close()

    def chat_body(self):
        return {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}

    # --- the --open page's one-time token
    def test_bootstrap_exchanges_the_open_page_token_once(self):
        self.start(api_key="k3y")
        self.svc.bootstrap.arm("tok-once", 60)
        code, body, _ = self.req("GET", "/api/bootstrap?t=tok-once")
        self.assertEqual((code, body), (200, {"key": "k3y"}))
        for path in ("/api/bootstrap?t=tok-once", "/api/bootstrap?t=other", "/api/bootstrap"):
            self.assertEqual(self.req("GET", path)[0], 404, path)      # spent, wrong and absent: the key form
        self.svc.bootstrap.arm("tok-expired", -1)                      # past its deadline
        self.assertEqual(self.req("GET", "/api/bootstrap?t=tok-expired")[0], 404)
        self.svc.api_key = ""                                          # no key: nothing to exchange
        self.svc.bootstrap.arm("tok-naked", 60)
        self.assertEqual(self.req("GET", "/api/bootstrap?t=tok-naked")[0], 404)

    def test_bootstrap_refuses_a_peer_off_the_machine(self):
        lan = next((ip for ip in socket.gethostbyname_ex(socket.gethostname())[2] if not ip.startswith("127.")), None)
        if lan is None:
            self.skipTest("this machine has no non-loopback address")
        self.start(host="0.0.0.0", api_key="k3y")
        self.svc.bootstrap.arm("tok-lan", 60)
        try:
            c = http.client.HTTPConnection(lan, self.port, timeout=10)
            c.request("GET", "/api/bootstrap?t=tok-lan")
            r = c.getresponse()
            status = r.status
            r.read()
            c.close()
        except OSError as e:
            self.skipTest(f"cannot reach this machine's own address {lan}: {e}")
        self.assertEqual(status, 404)       # a peer off the machine gets nothing, and spends nothing
        self.assertEqual(self.req("GET", "/api/bootstrap?t=tok-lan")[0], 200)

    # --- Host
    def test_rebinding_name_is_refused_everywhere(self):
        self.start()
        for method, path in (("GET", "/status"), ("GET", "/metrics"), ("GET", "/"), ("GET", "/health"),
                             ("GET", "/api/logs"), ("POST", "/v1/chat/completions"), ("OPTIONS", "/v1/models")):
            code, body, log = self.req(method, path, {} if method == "POST" else None,
                                       {"Content-Type": "application/json"}, host=f"evil.example.com:{self.port}")
            self.assertEqual(code, 403, path)
            if method != "OPTIONS":
                self.assertIn("--allowed-host", body["error"]["message"])
            self.assertEqual(log.count("\n"), 1, path)                          # one log line each
            self.assertIn("evil.example.com", log)

    def test_local_names_and_ips_pass(self):
        self.start()
        for host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}",
                     f"192.168.1.20:{self.port}"):
            self.assertEqual(self.req("GET", "/status", host=host)[0], 200, host)

    def test_oversized_port_does_not_crash_handler(self):
        self.start()
        huge = "9" * 5000
        self.assertEqual(self.req("GET", "/status", host=f"localhost:{huge}")[0], 200)
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {"Content-Type": "application/json",
                                   "Origin": f"http://evil.example.com:{huge}"})[0], 403)

    def test_no_host_header_passes(self):
        self.start()
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:      # an HTTP/1.0 client
            s.sendall(b"GET /health HTTP/1.0\r\n\r\n")
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        self.assertTrue(raw.startswith(b"HTTP/1.0 200"), raw[:40])

    def test_allowed_hosts_and_wildcard(self):
        self.start(allowed_hosts=["host.example.com", ".home.arpa"])
        self.assertEqual(self.req("GET", "/status", host="host.example.com")[0], 200)
        self.assertEqual(self.req("GET", "/status", host="nas.home.arpa:8095")[0], 200)
        self.assertEqual(self.req("GET", "/status", host="evil.example.com")[0], 403)
        self.svc.allowed_hosts = ["*"]
        self.assertEqual(self.req("GET", "/status", host="evil.example.com")[0], 200)

    def test_refusal_names_both_ways_out(self):
        self.start()
        message = self.req("GET", "/status", host="evil.example.com")[1]["error"]["message"]
        self.assertIn("--allowed-host", message)
        self.assertIn("--api-key", message)

    def test_with_a_key_the_host_check_is_off(self):
        # a rebinding page cannot authenticate, so the check is skipped with a key
        self.start(api_key="s3cret")
        tunnel = "random-words.trycloudflare.com"
        self.assertEqual(self.req("GET", "/status", host=tunnel)[0], 401)
        self.assertEqual(self.req("GET", "/status", headers={"Authorization": "Bearer s3cret"}, host=tunnel)[0], 200)
        self.assertEqual(self.req("GET", "/health", host=tunnel)[0], 200)
        code, _, log = self.req("POST", "/v1/chat/completions", self.chat_body(),
                                {"Content-Type": "application/json", "Authorization": "Bearer s3cret"}, host=tunnel)
        self.assertEqual(code, 200)
        self.assertNotIn("refused", log)

    def test_a_trusted_origin_s_host_is_allowed(self):
        self.start(trusted_origins=["https://host.example.com"])
        self.assertEqual(self.req("GET", "/status", host="host.example.com")[0], 200)

    # --- Origin on /v1 without an API key
    def test_curl_and_sdks_without_origin(self):
        self.start()
        for ctype in ("application/json", "text/plain", None):              # curl -d sends a form type
            code, body, _ = self.req("POST", "/v1/chat/completions", self.chat_body(),
                                     {"Content-Type": ctype} if ctype else {})
            self.assertEqual(code, 200, ctype)
            self.assertEqual(body["choices"][0]["message"]["content"], "ok")

    def test_cross_site_page_is_refused(self):
        self.start()
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"):
            for ctype in ("text/plain", "application/json"):
                code, body, log = self.req("POST", path, self.chat_body(),
                                           {"Content-Type": ctype, "Origin": "http://evil.example.com"})
                self.assertEqual(code, 403, (path, ctype))
                self.assertIn("--api-key", body["error"]["message"])
                self.assertIn("evil.example.com", log)
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {"Content-Type": "text/plain", "Origin": "null"})[0], 403)

    def test_own_and_local_pages_pass(self):
        self.start()
        json_type = {"Content-Type": "application/json"}
        for origin in (f"http://127.0.0.1:{self.port}", "http://localhost:3000", "chrome-extension://abcdef"):
            self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                      {**json_type, "Origin": origin})[0], 200, origin)
        # a browser page sends JSON; text/plain from a page is the cross-site "simple request" shape
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {"Content-Type": "text/plain", "Origin": f"http://127.0.0.1:{self.port}"})[0], 415)

    def test_configured_origins_pass(self):
        self.start(cors_origins=["https://chat.example.com"], trusted_origins=["https://host.example.com"],
                   allowed_hosts=["webui.lan"])
        for origin in ("https://chat.example.com", "https://host.example.com", "http://webui.lan:3000"):
            self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                      {"Content-Type": "application/json", "Origin": origin})[0], 200, origin)

    def test_with_a_key_the_key_decides(self):
        self.start(api_key="s3cret")
        headers = {"Content-Type": "text/plain", "Origin": "http://evil.example.com"}
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(), headers)[0], 401)
        self.assertEqual(self.req("POST", "/v1/chat/completions", self.chat_body(),
                                  {**headers, "Authorization": "Bearer s3cret"})[0], 200)

    # --- /unload and /load
    def test_control_body_arrives_before_the_operation_and_reply(self):
        self.start()
        for body, expected in ((b"{}", 200), (b"{", 400)):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                with mock.patch.object(self.svc, "unload", return_value="unloaded") as unload:
                    c.putrequest("POST", "/unload")
                    c.putheader("Content-Type", "application/json")
                    c.putheader("Content-Length", "2")
                    c.endheaders()
                    c.sock.settimeout(0.1)
                    with self.assertRaises(socket.timeout):
                        c.sock.recv(1)
                    unload.assert_not_called()
                    c.sock.settimeout(5)
                    c.send(body)
                    if len(body) < 2:
                        c.sock.shutdown(socket.SHUT_WR)
                    r = c.getresponse()
                    self.assertEqual(r.status, expected)
                    r.read()
                    self.assertEqual(unload.call_count, int(expected == 200))
            finally:
                c.close()

    def test_unload_and_load_need_json_from_the_own_page(self):
        self.start()
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        for path in ("/unload", "/load"):
            self.assertEqual(self.req("POST", path, b"a=1", form)[0], 415, path)
            self.assertEqual(self.req("POST", path, b"", {})[0], 415, path)
            self.assertEqual(self.req("POST", path, {}, {"Content-Type": "application/json",
                                                         "Origin": "http://evil.example.com"})[0], 403, path)
        self.assertEqual(self.req("POST", "/unload", {}, {"Content-Type": "application/json"})[0], 200)
        self.assertEqual(self.req("POST", "/load", {}, {"Content-Type": "application/json",
                                                        "Origin": f"http://127.0.0.1:{self.port}"})[0], 200)

    def test_tokenize_and_detokenize_refuse_foreign_pages_and_non_json(self):
        self.start()
        for path, body in (("/tokenize", {"content": "hi"}), ("/detokenize", {"tokens": [65]})):
            self.assertEqual(self.req("POST", path, body,
                                      {"Content-Type": "application/json", "Origin": "http://evil.example.com"})[0], 403, path)
            self.assertEqual(self.req("POST", path, body,
                                      {"Content-Type": "text/plain", "Origin": f"http://127.0.0.1:{self.port}"})[0], 415, path)
            self.assertEqual(self.req("POST", path, body,
                                      {"Content-Type": "Application/JSON; charset=utf-8",
                                       "Origin": f"http://127.0.0.1:{self.port}"})[0], 200, path)

    def test_compat_routes_refuse_foreign_pages_and_non_json(self):
        # every POST route that reaches a model sits behind the same Origin and JSON check, whatever its prefix
        self.start()
        own = f"http://127.0.0.1:{self.port}"
        bodies = {"/api/v1/generate": {"prompt": "hi", "max_length": 4},
                  "/api/extra/generate/stream": {"prompt": "hi", "max_length": 4},
                  "/api/extra/tokencount": {"prompt": "hi"},
                  "/apply-template": {"messages": [{"role": "user", "content": "hi"}]}}
        for path in sorted(POST_ONLY_PATHS | set(bodies)):
            body = bodies.get(path, {})
            with self.subTest(path=path):
                for ctype in ("application/json", "text/plain"):
                    code, _, log = self.req("POST", path, body,
                                            {"Content-Type": ctype, "Origin": "http://evil.example.com"})
                    self.assertEqual(code, 403, ctype)
                    self.assertIn("evil.example.com", log)
                self.assertEqual(self.req("POST", path, body, {"Content-Type": "text/plain", "Origin": "null"})[0], 403)
        for path, body in bodies.items():
            with self.subTest(path=path, own_page=True):
                self.assertEqual(self.req("POST", path, body, {"Content-Type": "text/plain", "Origin": own})[0], 415)
                self.assertEqual(self.req("POST", path, body, {"Content-Type": "application/json", "Origin": own})[0], 200)
                # a client that sends no Origin (a Kobold horde worker, curl) is unchanged
                self.assertEqual(self.req("POST", path, body, {"Content-Type": "text/plain"})[0], 200)
                self.assertEqual(self.req("POST", path, body, {"Content-Type": "application/json"})[0], 200)

    def test_own_page_case_insensitive_and_scheme_checked(self):
        self.start(trusted_origins=["https://trusted.example.com"])
        # uppercase Content-Type and case-insensitive Host/Origin match
        self.assertEqual(self.req("POST", "/api/pricing", {},
                                  {"Content-Type": "APPLICATION/JSON; charset=utf-8",
                                   "Origin": f"HTTP://LOCALHOST:{self.port}"},
                                  host=f"localhost:{self.port}")[0], 200)
        self.assertEqual(self.req("POST", "/api/pricing", {},
                                  {"Content-Type": "Application/Json",
                                   "Origin": "HTTPS://TRUSTED.EXAMPLE.COM"})[0], 200)
        # non-http(s) schemes or schemeless Origin matching Host must be refused
        for bad_origin in (f"ftp://127.0.0.1:{self.port}", f"javascript://127.0.0.1:{self.port}",
                           f"127.0.0.1:{self.port}", "null"):
            self.assertEqual(self.req("POST", "/api/pricing", {},
                                      {"Content-Type": "application/json", "Origin": bad_origin},
                                      host=f"127.0.0.1:{self.port}")[0], 403, bad_origin)

    def test_control_routes_check_csrf_before_reading_body_and_cap_size(self):
        self.start()
        for path in ("/v1/load", "/v1/unload", "/models/load", "/models/unload",
                     "/api/pricing", "/api/totals-reset", "/v1/vram", "/v1/trace", "/v1/cache/clear"):
            # non-JSON form POST must get 415 (not 400 from JSON parse)
            self.assertEqual(self.req("POST", path, b"a=1",
                                      {"Content-Type": "application/x-www-form-urlencoded"})[0], 415, path)
            # foreign Origin with huge Content-Length is rejected before reading the body
            with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
                s.sendall((f"POST {path} HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\n"
                           f"Content-Type: application/json\r\nOrigin: http://evil.example.com\r\n"
                           f"Content-Length: 100000000\r\n\r\n").encode())
                head = s.recv(4096)
            self.assertTrue(head.startswith(b"HTTP/1.0 403"), (path, head[:80]))
            # oversized control body gets 413
            with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
                s.sendall((f"POST {path} HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\n"
                           f"Content-Type: application/json\r\n"
                           f"Content-Length: {CONTROL_BODY_MAX + 1}\r\n\r\n").encode())
                head = s.recv(4096)
            self.assertTrue(head.startswith(b"HTTP/1.0 413"), (path, head[:80]))

    def test_html_pages_name_who_may_frame_them(self):
        # a foreign site must not frame the page (its buttons load, unload and reset the server); the server's own
        # origin, local apps and the --trusted-origin pages may
        self.start(trusted_origins=["https://host.example.com"])
        for path in ("/", "/api-monitor", "/docs", "/redoc"):
            with self.subTest(path=path):
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
                try:
                    c.request("GET", path)
                    r = c.getresponse()
                    r.read()
                finally:
                    c.close()
                self.assertEqual(r.status, 200)
                policy = [d.split() for d in r.getheader("Content-Security-Policy", "").split(";")]
                ancestors = next((d[1:] for d in policy if d[:1] == ["frame-ancestors"]), None)
                self.assertIsNotNone(ancestors, "no frame-ancestors")
                self.assertEqual(sorted(ancestors), sorted(["'self'", "http://localhost:*", "http://127.0.0.1:*",
                                                            "https://localhost:*", "https://127.0.0.1:*",
                                                            "https://host.example.com"]))

    def _open_stream(self, path, headers=None, host=None):
        """Open an SSE stream and return (status, content_type, first_event_or_json_body), closing cleanly."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            c.putrequest("GET", path, skip_host=host is not None)
            if host is not None:
                c.putheader("Host", host)
            items = headers.items() if isinstance(headers, dict) else (headers or ())
            for k, v in items:
                c.putheader(k, v)
            c.endheaders()
            r = c.getresponse()
            ctype = r.getheader("Content-Type", "")
            if r.status == 200:
                first = r.fp.readline()
                return r.status, ctype, first
            raw = r.read()
            return r.status, ctype, json.loads(raw) if raw[:1] in (b"{", b"[") else raw
        finally:
            c.close()

    def test_sse_streams_refuse_cross_site_and_foreign_origins_without_acquiring_slots(self):
        self.start(cors_origins=["https://cors.example.com"], trusted_origins=["https://trusted.example.com"])
        own = f"http://127.0.0.1:{self.port}"
        cases = (
            ("sec-fetch-site cross-site", [("Sec-Fetch-Site", "cross-site")]),
            ("sec-fetch-site mixed case", [("Sec-Fetch-Site", " Cross-Site ")]),
            ("sec-fetch-site cross-site with own origin", [("Origin", own), ("Sec-Fetch-Site", "cross-site")]),
            ("sec-fetch-site cross-site with trusted origin",
             [("Origin", "https://trusted.example.com"), ("Sec-Fetch-Site", "cross-site")]),
            ("duplicate sec-fetch-site headers", [("Sec-Fetch-Site", "same-origin"), ("Sec-Fetch-Site", "cross-site")]),
            ("comma-folded sec-fetch-site", [("Sec-Fetch-Site", "same-origin, cross-site")]),
            ("foreign origin", [("Origin", "http://evil.example.com")]),
            ("null origin", [("Origin", "null")]),
            ("external ip origin", [("Origin", "http://1.2.3.4")]),
            ("cors-only origin not trusted", [("Origin", "https://cors.example.com")]),
            ("duplicate origin headers", [("Origin", own), ("Origin", "http://evil.example.com")]),
            ("same-origin sfs with foreign origin",
             [("Sec-Fetch-Site", "same-origin"), ("Origin", "http://evil.example.com")]),
        )
        for path in ("/api/logs/stream", "/api/state/stream"):
            for label, hdrs in cases:
                with self.subTest(path=path, case=label):
                    code, _, body = self._open_stream(path, hdrs)
                    self.assertEqual(code, 403, (path, label, body))
                    self.assertEqual(body["error"]["type"], "forbidden")
        # Refusals happen before entering stream_logs / stream_state: worker never started and all 8 slots remain free.
        self.assertIsNone(self.httpd.ui_state.worker)
        for sem in (self.svc.logs.clients, self.httpd.ui_state.clients):
            for _ in range(8):
                self.assertTrue(sem.acquire(blocking=False))
            for _ in range(8):
                sem.release()

    def test_sse_streams_allow_local_same_origin_and_trusted_clients(self):
        self.start(trusted_origins=["https://trusted.example.com"])
        own = f"http://127.0.0.1:{self.port}"
        cases = (
            ("no origin or sfs (curl/sdk)", {}),
            ("same-origin sfs without origin", {"Sec-Fetch-Site": "same-origin"}),
            ("none sfs without origin", {"Sec-Fetch-Site": "none"}),
            ("same-origin origin and sfs", {"Origin": own, "Sec-Fetch-Site": "same-origin"}),
            ("local app origin with same-site", {"Origin": "http://127.0.0.1:3000", "Sec-Fetch-Site": "same-site"}),
            ("trusted origin without cross-site", {"Origin": "https://trusted.example.com"}),
            ("trusted origin with same-site",
             {"Origin": "https://trusted.example.com", "Sec-Fetch-Site": "same-site"}),
        )
        for path, expected_event in (("/api/logs/stream", b"event: logs\n"), ("/api/state/stream", b"event: state\n")):
            for label, hdrs in cases:
                with self.subTest(path=path, case=label):
                    code, ctype, first = self._open_stream(path, hdrs)
                    self.assertEqual(code, 200, (path, label))
                    self.assertEqual(ctype, "text/event-stream", (path, label))
                    self.assertEqual(first, expected_event, (path, label))

    def test_sse_streams_check_auth_before_origin_and_still_block_cross_site_with_key(self):
        self.start(api_key="s3cret")
        auth = {"Authorization": "Bearer s3cret"}
        for path, expected_event in (("/api/logs/stream", b"event: logs\n"), ("/api/state/stream", b"event: state\n")):
            with self.subTest(path=path):
                # Missing key returns 401 before the stream origin check.
                self.assertEqual(self._open_stream(path, {"Sec-Fetch-Site": "cross-site"})[0], 401)
                self.assertEqual(self._open_stream(path, {"Origin": "http://evil.example.com"})[0], 401)
                # Valid key still refuses cross-site and foreign-origin browser requests.
                self.assertEqual(self._open_stream(path, {**auth, "Sec-Fetch-Site": "cross-site"})[0], 403)
                self.assertEqual(self._open_stream(path, {**auth, "Origin": "http://evil.example.com"})[0], 403)
                # Valid key from CLI or same-origin console succeeds.
                code, ctype, first = self._open_stream(path, auth)
                self.assertEqual((code, ctype, first), (200, "text/event-stream", expected_event))
                code, ctype, first = self._open_stream(
                    path, {**auth, "Sec-Fetch-Site": "same-origin", "Origin": f"http://127.0.0.1:{self.port}"})
                self.assertEqual((code, ctype, first), (200, "text/event-stream", expected_event))

    def test_cors_rejects_control_chars_in_requested_headers(self):
        self.start(cors_origins=["https://chat.example.com"])
        for bad in (b"X-Foo\x00Bar", b"X-Foo\x0bBar", b"X-Foo\x7fBar", b"X-Foo\r\n X-Bar"):
            with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
                s.sendall((f"OPTIONS /v1/chat/completions HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\n"
                           f"Origin: https://chat.example.com\r\n"
                           f"Access-Control-Request-Headers: ").encode() + bad + b"\r\n\r\n")
                raw = b""
                while chunk := s.recv(4096):
                    raw += chunk
            text = raw.decode("latin-1")
            self.assertIn("Access-Control-Allow-Headers: Authorization, Content-Type", text, bad)
            self.assertNotIn("X-Foo", text, bad)
        # Direct _cors() check for raw CR/LF in Access-Control-Request-Headers
        cls = make_handler(self.svc)
        h = cls.__new__(cls)
        h.path = "/v1/chat/completions"
        h.headers = {"Origin": "https://chat.example.com",
                     "Access-Control-Request-Headers": "X-Foo\r\nX-Injected: 1"}
        sent = []
        h.send_header = lambda k, v: sent.append((k, v))
        h._cors()
        allow_hdrs = dict(sent).get("Access-Control-Allow-Headers", "")
        self.assertTrue(allow_hdrs.startswith("Authorization, Content-Type"), allow_hdrs)
        self.assertNotIn("\r", allow_hdrs)
        self.assertNotIn("\n", allow_hdrs)
        self.assertNotIn("X-Injected", allow_hdrs)
        # Valid requested headers are still echoed
        h.headers = {"Origin": "https://chat.example.com",
                     "Access-Control-Request-Headers": "Authorization, X-Custom-Header"}
        sent.clear()
        h._cors()
        self.assertEqual(dict(sent).get("Access-Control-Allow-Headers"), "Authorization, X-Custom-Header")

    def test_api_pricing_is_atomic_on_validation_error(self):
        self.start()
        self.svc.cost_input_per_million = 1.25
        self.svc.cost_output_per_million = 2.5
        code, body, _ = self.req("POST", "/api/pricing",
                                 {"cost_input_per_million": 9.5, "cost_output_per_million": -1},
                                 {"Content-Type": "application/json"})
        self.assertEqual(code, 400, body)
        self.assertEqual(self.svc.cost_input_per_million, 1.25)
        self.assertEqual(self.svc.cost_output_per_million, 2.5)

    def test_api_totals_reset_locks_around_file_rename(self):
        self.start()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.totals.json"
            p.write_text('{"requests": 2}', encoding="utf-8")
            self.svc.totals_path = str(p)
            locked_during_reset = []
            from serve import totals as totals_mod
            real_reset = totals_mod.totals_reset_file

            def spy_reset(path):
                locked_during_reset.append(self.svc.status_lock.locked())
                return real_reset(path)

            with mock.patch.object(totals_mod, "totals_reset_file", side_effect=spy_reset):
                code, body, _ = self.req("POST", "/api/totals-reset", {}, {"Content-Type": "application/json"})
            self.assertEqual(code, 200, body)
            self.assertEqual(locked_during_reset, [True])

    def test_malformed_max_tokens_returns_400(self):
        self.start()
        for bad in ({"a": 1}, [1], True, False, 1.5, "50", -2):
            for field in ("max_tokens", "max_completion_tokens"):
                code, _, _ = self.req("POST", "/v1/chat/completions",
                                      {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], field: bad},
                                      {"Content-Type": "application/json"})
                self.assertEqual(code, 400, (field, bad))
            code, _, _ = self.req("POST", "/v1/messages",
                                  {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": bad},
                                  {"Content-Type": "application/json"})
            self.assertEqual(code, 400, ("anthropic", bad))

    def test_hosted_tools_noted_is_bounded_and_sanitized(self):
        self.start()
        code, _, log = self.req("POST", "/v1/responses",
                                {"model": "basalt", "input": "hi",
                                 "tools": [{"type": "evil\r\n[server] forged"}]},
                                {"Content-Type": "application/json"})
        self.assertEqual(code, 200)
        lines = [l for l in log.splitlines() if "ignores hosted tools" in l]
        self.assertEqual(len(lines), 1)
        self.assertNotIn("\n[server] forged", log)
        # flooding distinct unknown tool names never grows hosted_tools_noted unboundedly
        extra = [{"type": f"custom_unknown_{i}"} for i in range(HOSTED_TOOLS_NOTED_MAX + 20)]
        code, _, _ = self.req("POST", "/v1/responses", {"model": "basalt", "input": "hi", "tools": extra},
                              {"Content-Type": "application/json"})
        self.assertEqual(code, 200)
        self.assertLessEqual(len(self.svc.hosted_tools_noted), HOSTED_TOOLS_NOTED_MAX)
        # known hosted tools are still logged even after unknown cap is reached
        code, _, log = self.req("POST", "/v1/responses",
                                {"model": "basalt", "input": "hi", "tools": [{"type": "web_search"}]},
                                {"Content-Type": "application/json"})
        self.assertEqual(code, 200)
        self.assertIn("web_search", log)


class ServerBind(unittest.TestCase):
    def test_duplicate_bind_fails_and_rebind_after_close_succeeds(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.assertEqual(Server.allow_reuse_address, os.name != "nt")
        first = Server(("127.0.0.1", 0), make_handler(svc))
        port = first.server_address[1]
        try:
            with self.assertRaises(OSError):
                second = Server(("127.0.0.1", port), make_handler(svc))
                second.server_close()
        finally:
            first.server_close()
        rebound = Server(("127.0.0.1", port), make_handler(svc))
        try:
            self.assertEqual(rebound.server_address[1], port)
        finally:
            rebound.server_close()


class ApiKeyForms(unittest.TestCase):
    """A key no client could send (spaces or a line end around it), and a key outside ASCII."""

    def test_the_key_loses_what_a_header_cannot_carry(self):
        self.assertEqual(api_key_of(" s3cret "), "s3cret")
        self.assertEqual(api_key_of("s3cret\r\n"), "s3cret")
        self.assertEqual(api_key_of("two words"), "two words")
        self.assertEqual(api_key_of(12345), "12345")
        self.assertEqual(api_key_of(""), "")
        self.assertEqual(api_key_of(None), "")

    def test_a_blank_key_is_an_error_not_no_key(self):
        for blank in (" ", "\r\n", "\t "):
            with self.assertRaises(ValueError):
                api_key_of(blank)

    def test_a_key_file_gives_its_first_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "key.txt"
            path.write_text("s3cret\nnotes\n", encoding="utf-8")
            self.assertEqual(api_key_of(api_key_from_file(str(path))), "s3cret")
            path.write_text("\ns3cret\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no key in its first line"):
                api_key_from_file(str(path))
            with self.assertRaisesRegex(ValueError, "--api-key-file"):
                api_key_from_file(str(path) + ".missing")

    def test_a_key_file_with_utf8_bom(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "key-bom.txt"
            path.write_bytes(b"\xef\xbb\xbfs3cret\r\nnotes\r\n")
            key = api_key_of(api_key_from_file(str(path)))
            self.assertEqual(key, "s3cret")
            self.assertTrue(key_matches("s3cret", key))
            path.write_bytes(b"\xef\xbb\xbf" + "clé".encode("utf-8"))
            key = api_key_of(api_key_from_file(str(path)))
            self.assertEqual(key, "clé")
            self.assertTrue(key_matches("clé".encode("utf-8").decode("latin-1"), key))
            for blank in (b"\xef\xbb\xbf\r\ns3cret\n", b"\xef\xbb\xbf \t \r\ns3cret\n", b"\xef\xbb\xbf"):
                path.write_bytes(blank)
                with self.assertRaisesRegex(ValueError, "no key in its first line"):
                    api_key_from_file(str(path))

    def test_a_key_outside_ascii_matches_as_utf8_and_as_latin1(self):
        def as_read(key, enc):                                    # what http.server hands the handler
            return key.encode(enc).decode("latin-1")
        self.assertTrue(key_matches("s3cret", "s3cret"))
        self.assertFalse(key_matches("s3cret ", "s3cret"))
        self.assertFalse(key_matches("", "s3cret"))
        self.assertTrue(key_matches(as_read("clé", "utf-8"), "clé"))
        self.assertTrue(key_matches(as_read("clé", "latin-1"), "clé"))
        self.assertTrue(key_matches(as_read("ключ", "utf-8"), "ключ"))
        self.assertFalse(key_matches(as_read("ключ", "utf-8"), "ключx"))

    def test_a_utf8_key_over_http(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.api_key = "ключ"
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        try:
            for token, want in (("Bearer " + svc.api_key, 200), ("Bearer ???", 401)):
                sent = token.encode().decode("latin-1")             # UTF-8 bytes, as curl and the web app send
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    conn.request("GET", "/v1/models", headers={"Authorization": sent.encode("latin-1")})
                    self.assertEqual(conn.getresponse().status, want)
                finally:
                    conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
