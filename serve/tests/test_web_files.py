"""The console's files: gzip and identity, versioned and plain caching, 304, edits, 404s, and the keep-alive of a static
answer on a reused connection (a later route on it still answers HTTP/1.0 and closes)."""
from __future__ import annotations

import gzip
import hashlib
import json
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve import web_files  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402
from serve.tests.test_server import CTX, ROOT, RecordingEngine  # noqa: E402

INDEX = (b'<!doctype html><html><head><link rel="stylesheet" href="web/app.css">'
         b'<link rel="icon" href="web/missing.svg"></head><body><script src="web/app.js"></script>'
         b'<script src="web/app.js"></script></body></html>')
JS = b"console.log('basalt web console');\n" * 40
CSS = b"body { margin: 0; }\n" * 40


def digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()[:10]


def read_response(f):
    """One HTTP response off a socket file: (status line, headers, body), the body by Content-Length."""
    status = f.readline().decode().rstrip("\r\n")
    headers = {}
    while True:
        line = f.readline().decode().rstrip("\r\n")
        if not line:
            break
        k, _, v = line.partition(":")
        headers[k.strip().lower()] = v.strip()
    n = int(headers.get("content-length", 0))
    body = f.read(n) if n else b""
    return status, headers, body


class WebFiles(unittest.TestCase):
    """A server over a temporary web directory, so tests can edit the files."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.web = Path(self.dir.name)
        (self.web / "fonts").mkdir()
        (self.web / "index.html").write_bytes(INDEX)
        (self.web / "app.js").write_bytes(JS)
        (self.web / "app.css").write_bytes(CSS)
        (self.web / "logo.png").write_bytes(b"\x89PNG\r\n")
        (self.web / "fonts" / "f.woff2").write_bytes(b"wOF2 font")
        self.saved = web_files.WEB
        web_files.WEB = self.web
        tok = ByteTokenizer()
        self.svc = Service(RecordingEngine(tok, "</think>\n\nhello", max_context=CTX), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        web_files.WEB = self.saved
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def sock(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        self.addCleanup(s.close)
        return s

    def get(self, path, headers=None, version="HTTP/1.1"):
        """One GET on a fresh connection that is then closed by the client."""
        s = self.sock()
        extra = "".join(f"{k}: {v}\r\n" for k, v in (headers or {}).items())
        s.sendall(f"GET {path} {version}\r\nHost: 127.0.0.1\r\nConnection: close\r\n{extra}\r\n".encode())
        return read_response(s.makefile("rb"))

    def test_gzip_and_identity(self):
        status, h, body = self.get("/web/app.js", {"Accept-Encoding": "gzip, deflate"})
        self.assertIn("200", status)
        self.assertEqual(h["content-encoding"], "gzip")
        self.assertEqual(h["vary"], "Accept-Encoding")
        self.assertEqual(gzip.decompress(body), JS)
        self.assertNotEqual(h["etag"], self.get("/web/app.js")[1]["etag"])
        status, h, body = self.get("/web/app.js")
        self.assertNotIn("content-encoding", h)
        self.assertEqual(h["vary"], "Accept-Encoding")
        self.assertEqual(body, JS)

    def test_q0_refuses_gzip(self):
        for accept in ("gzip;q=0", "gzip;q=0.0, identity", "*;q=0, gzip;q=0"):
            with self.subTest(accept=accept):
                _, h, body = self.get("/web/app.js", {"Accept-Encoding": accept})
                self.assertNotIn("content-encoding", h)
                self.assertEqual(body, JS)
        _, h, _ = self.get("/web/app.js", {"Accept-Encoding": "*"})
        self.assertEqual(h["content-encoding"], "gzip")

    def test_binary_files_are_not_gzipped(self):
        _, h, body = self.get("/web/logo.png", {"Accept-Encoding": "gzip"})
        self.assertNotIn("content-encoding", h)
        self.assertEqual(body, b"\x89PNG\r\n")

    def test_versioned_is_immutable_and_plain_is_not(self):
        v = digest(JS)
        _, h, _ = self.get(f"/web/app.js?v={v}")
        self.assertEqual(h["cache-control"], "max-age=31536000, immutable")
        _, h, _ = self.get("/web/app.js")
        self.assertEqual(h["cache-control"], "no-cache")

    def test_stale_version_is_not_immutable(self):
        _, h, body = self.get("/web/app.js?v=0123456789")
        self.assertEqual(h["cache-control"], "no-cache")
        self.assertEqual(body, JS)

    def test_304_with_matching_etag(self):
        _, h, _ = self.get("/web/app.css")
        s = self.sock()
        s.sendall(f"GET /web/app.css HTTP/1.1\r\nHost: 127.0.0.1\r\nIf-None-Match: {h['etag']}\r\n\r\n".encode())
        status, h2, body = read_response(s.makefile("rb"))
        self.assertIn("304", status)
        self.assertEqual(body, b"")
        self.assertEqual(h2["etag"], h["etag"])
        status, h3, body = self.get("/web/app.css", {"If-None-Match": '"nope"'})
        self.assertIn("200", status)
        self.assertEqual(body, CSS)

    def test_304_has_no_length_or_type_and_the_socket_lives(self):
        _, h, _ = self.get("/web/app.css")
        s = self.sock()
        f = s.makefile("rb")
        s.sendall(f"GET /web/app.css HTTP/1.1\r\nHost: 127.0.0.1\r\nIf-None-Match: {h['etag']}\r\n\r\n".encode())
        status, h2, body = read_response(f)
        self.assertIn("304", status)
        self.assertNotIn("content-length", h2)              # the 200's length would be a lie for a 304
        self.assertNotIn("content-type", h2)
        self.assertEqual(body, b"")
        s.sendall(b"GET /web/app.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        status, h3, body = read_response(f)
        self.assertEqual(status, "HTTP/1.1 200 OK")
        self.assertEqual(body, JS)
        self.assertEqual(int(h3["content-length"]), len(JS))
        self.assertIn("content-type", h3)

    def test_edited_file_changes_hash_and_page(self):
        before = self.get("/")[2]
        self.assertIn(f'"web/app.js?v={digest(JS)}"'.encode(), before)
        new = b"console.log('edited');\n"
        (self.web / "app.js").write_bytes(new)
        _, h, body = self.get("/web/app.js")
        self.assertEqual(body, new)
        after = self.get("/")[2]
        self.assertIn(f'"web/app.js?v={digest(new)}"'.encode(), after)
        self.assertNotIn(digest(JS).encode(), after)

    def test_page_versions_known_files_only(self):
        status, h, body = self.get("/")
        self.assertIn("200", status)
        self.assertEqual(h["content-type"], "text/html; charset=utf-8")
        self.assertIn(f'"web/app.css?v={digest(CSS)}"'.encode(), body)
        self.assertIn(b'"web/missing.svg"', body)
        self.assertEqual(body.count(f'"web/app.js?v={digest(JS)}"'.encode()), 2)
        self.assertIn("frame-ancestors", h["content-security-policy"])
        self.assertEqual(self.get("/api-monitor")[2], body)

    def test_page_and_api_script(self):
        page = web_files.page(b'<script>window.BT_API_ORIGIN = "x";</script>\n')
        self.assertTrue(page.body.startswith(b"<!doctype html><html><head>"))
        self.assertIn(b'<script>window.BT_API_ORIGIN = "x";</script>\n<script src=', page.body)
        self.assertEqual(page.body.count(b"<script>window.BT_API_ORIGIN"), 1)

    def test_fonts(self):
        _, h, body = self.get("/fonts/f.woff2")
        self.assertEqual(h["content-type"], "font/woff2")
        self.assertEqual(h["cache-control"], "max-age=86400")
        self.assertEqual(body, b"wOF2 font")

    def test_404s(self):
        for path in ("/web/../secret.js", "/web/fonts/f.woff2", "/web/index.html", "/web/missing.js",
                     "/web/app.exe", "/fonts/missing.woff2", "/fonts/fonts", "/fonts/f.ttf", "/fonts/../app.js",
                     "/web/\x00app.js", "/fonts/\x00f.woff2"):
            with self.subTest(path=path):
                self.assertIn("404", self.get(path)[0])

    def test_two_static_gets_then_post_on_one_socket(self):
        s = self.sock()
        f = s.makefile("rb")
        for path in ("/web/app.js", "/web/app.css"):
            s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
            status, h, body = read_response(f)
            self.assertEqual(status, "HTTP/1.1 200 OK")
            self.assertEqual(h["connection"], "keep-alive")
            self.assertEqual(h["keep-alive"], "timeout=4")
            self.assertEqual(int(h["content-length"]), len(body))
        payload = json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                              "max_tokens": 3}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  + f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)
        status, h, body = read_response(f)
        self.assertEqual(status, "HTTP/1.0 200 OK")
        self.assertNotIn("connection", h)
        self.assertEqual(f.read(), b"")                 # closed after the answer
        self.assertEqual(json.loads(body)["model"], "basalt")

    def test_static_get_on_http_1_0_closes(self):
        s = self.sock()
        s.sendall(b"GET /web/app.js HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
        f = s.makefile("rb")
        status, h, body = read_response(f)
        self.assertEqual(status, "HTTP/1.0 200 OK")
        self.assertNotIn("keep-alive", h)
        self.assertEqual(f.read(), b"")

    def test_connection_close_and_body_close(self):
        s = self.sock()
        s.sendall(b"GET /web/app.js HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        f = s.makefile("rb")
        status, h, _ = read_response(f)
        self.assertEqual(status, "HTTP/1.0 200 OK")
        self.assertEqual(f.read(), b"")
        s = self.sock()
        s.sendall(b"GET /web/app.js HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4\r\n\r\nabcd")
        f = s.makefile("rb")
        status, h, _ = read_response(f)
        self.assertEqual(status, "HTTP/1.0 200 OK")
        self.assertEqual(f.read(), b"")

    def test_idle_connection_closes(self):
        s = self.sock()
        s.sendall(b"GET /web/app.css HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        f = s.makefile("rb")
        self.assertEqual(read_response(f)[0], "HTTP/1.1 200 OK")
        s.settimeout(15)
        self.assertEqual(f.read(), b"")                 # the server gives up after the 5 s idle wait

    def test_dripped_request_line_on_reused_connection_hits_the_total_deadline(self):
        with mock.patch("serve.handler.HTTP_HEAD_S", 1.0):
            s = self.sock()
            f = s.makefile("rb")
            s.sendall(b"GET /web/app.css HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            self.assertEqual(read_response(f)[0], "HTTP/1.1 200 OK")
            s.settimeout(0.2)
            t0 = time.monotonic()
            while True:                                 # a byte every 0.2 s: each read is in time, the line never ends
                try:
                    s.sendall(b"x")
                except OSError:
                    break
                try:
                    if s.recv(1) == b"":                # the server closed the connection
                        break
                except TimeoutError:
                    pass
                except OSError:
                    break
                if time.monotonic() - t0 > 4:
                    self.fail("a dripped request line outlived the total deadline")
                time.sleep(0.2)
            self.assertLess(time.monotonic() - t0, 4)

    def test_no_request_state_carries_over(self):
        s = self.sock()
        f = s.makefile("rb")
        s.sendall(b"GET /web/app.css HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        read_response(f)
        s.sendall(b"GET /web/nope.css HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")      # a 404 on the same socket closes
        status, h, _ = read_response(f)
        self.assertIn("404", status)
        self.assertEqual(f.read(), b"")

    def test_post_after_static_gets_the_normal_timeout(self):
        s = self.sock()
        f = s.makefile("rb")
        s.sendall(b"GET /web/app.css HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        self.assertEqual(read_response(f)[0], "HTTP/1.1 200 OK")
        payload = json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                              "max_tokens": 3}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  + f"Content-Length: {len(payload)}\r\n\r\n".encode())
        time.sleep(6)                                   # past the 5 s static idle wait, before the body
        s.sendall(payload)
        status, h, body = read_response(f)
        self.assertEqual(status, "HTTP/1.0 200 OK")
        self.assertEqual(json.loads(body)["model"], "basalt")

    def test_stray_cr_header_block_on_reused_connection_closes(self):
        second = b"GET /web/app.css HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
        for head in (b"X-Foo: a\r\r\nContent-Length: %d\r\n" % len(second),
                     b"X-Foo: a\r\r\nTransfer-Encoding: chunked\r\n"):
            with self.subTest(head=head):
                s = self.sock()
                f = s.makefile("rb")
                s.sendall(b"GET /web/app.css HTTP/1.1\r\nHost: 127.0.0.1\r\n" + head + b"\r\n" + second)
                status, h, first = read_response(f)
                self.assertEqual(status, "HTTP/1.0 200 OK")
                self.assertNotIn("keep-alive", h)
                try:
                    rest = f.read()
                except ConnectionResetError:
                    rest = b""
                self.assertNotIn(b"HTTP/", rest)

    def test_malformed_header_block_on_reused_connection_closes(self):
        body = b"GET /web/app.css HTTP/1.1\r\n\r\n\r\n"          # 31 bytes: a request the server must not read
        self.assertEqual(len(body), 31)
        for head in (b"Content-Length : 31\r\n", b"X-Foo\r\nContent-Length: 31\r\n"):
            with self.subTest(head=head):
                s = self.sock()
                f = s.makefile("rb")
                s.sendall(b"GET /web/app.css HTTP/1.1\r\nHost: 127.0.0.1\r\n" + head + b"\r\n" + body)
                status, h, first = read_response(f)
                self.assertEqual(status, "HTTP/1.0 200 OK")
                self.assertNotIn("keep-alive", h)
                self.assertEqual(first, CSS)
                try:
                    rest = f.read()
                except ConnectionResetError:                # closed with the body unread
                    rest = b""
                self.assertNotIn(b"HTTP/", rest)


class GzipHeader(unittest.TestCase):
    def test_accepts_gzip(self):
        self.assertTrue(web_files.accepts_gzip("gzip"))
        self.assertTrue(web_files.accepts_gzip("br, GZIP;q=0.5"))
        self.assertTrue(web_files.accepts_gzip("*"))
        self.assertFalse(web_files.accepts_gzip("identity"))
        self.assertFalse(web_files.accepts_gzip("gzip;q=0"))
        self.assertFalse(web_files.accepts_gzip("gzip;q=0, *"))
        self.assertFalse(web_files.accepts_gzip(""))

    def test_not_modified(self):
        self.assertTrue(web_files.not_modified('"a", "b"', '"b"'))
        self.assertTrue(web_files.not_modified('W/"a"', '"a"'))
        self.assertTrue(web_files.not_modified("*", '"a"'))
        self.assertFalse(web_files.not_modified('"a"', '"a-gz"'))
        self.assertFalse(web_files.not_modified(None, '"a"'))


if __name__ == "__main__":
    unittest.main()
