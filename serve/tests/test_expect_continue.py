"""A client that keeps its body back until the server answers its Expect: 100-continue is asked for it at once, on every
route that reads a body. A request that its headers alone refuse gets the refusal, and an HTTP/1.0 client never a 100."""
from __future__ import annotations

import json
import select
import socket
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CRLF = b"\r\n"
CHAT = json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode()
LINES = b'{"max_tokens": 4}\n{"prompt": "hi"}\n'
CONTINUE = b"HTTP/1.1 100 Continue" + CRLF + CRLF


class ExpectContinue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "hello there", max_context=4096), tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def ask(self, path: str, headers: list[str], version: str = "HTTP/1.1") -> socket.socket:
        """The connection after the request's headers alone; its reads give up after a time no answer should need."""
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        self.addCleanup(s.close)
        s.sendall("\r\n".join([f"POST {path} {version}", "Host: 127.0.0.1", *headers, "", ""]).encode())
        return s

    @staticmethod
    def answer(s: socket.socket) -> bytes:
        data = b""
        while piece := s.recv(65536):
            data += piece
        return data

    def test_the_body_is_asked_for_before_it_is_read(self):
        for path, ctype, body in (("/v1/chat/completions", "application/json", CHAT),
                                  ("/v1/completions/stream", "application/x-ndjson", LINES),
                                  ("/api/monitor/clear", "application/json", b"{}")):
            for framing, sent in ((f"Content-Length: {len(body)}", body),
                                  ("Transfer-Encoding: chunked", b"%x\r\n" % len(body) + body + b"\r\n0\r\n\r\n")):
                with self.subTest(path=path, framing=framing):
                    s = self.ask(path, [f"Content-Type: {ctype}", framing, "Expect: 100-continue"])
                    asked = b""
                    while len(asked) < len(CONTINUE) and (piece := s.recv(len(CONTINUE) - len(asked))):      # or a timeout
                        asked += piece
                    self.assertEqual(asked, CONTINUE)
                    s.sendall(sent)
                    self.assertTrue(self.answer(s).startswith(b"HTTP/1.0 200 "))

    def test_a_request_refused_by_its_headers_is_not_asked_for_its_body(self):
        big, small, chunked = f"Content-Length: {1 << 40}", "Content-Length: 2", "Transfer-Encoding: chunked"
        foreign = "Origin: http://other.example"
        for path, status, headers in (("/v1/chat/completions", 413, [big]), ("/v1/completions/stream", 413, [big]),
                                      ("/api/monitor/clear", 413, [big]), ("/v1/chat/completions", 403, [small, foreign]),
                                      ("/v1/chat/completions", 403, [chunked, foreign]), ("/api/monitor/clear", 403, [small, foreign])):
            with self.subTest(path=path, headers=headers):
                answer = self.answer(self.ask(path, ["Content-Type: application/json", *headers, "Expect: 100-continue"]))
                self.assertTrue(answer.startswith(b"HTTP/1.0 %d " % status), answer[:40])
                self.assertNotIn(CONTINUE, answer)

    def test_a_body_that_came_with_the_headers_is_not_asked_for(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        self.addCleanup(s.close)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Expect: 100-continue\r\nContent-Length: %d\r\n\r\n" % len(CHAT) + CHAT)
        self.assertTrue(self.answer(s).startswith(b"HTTP/1.0 200 "))

    def test_other_clients_get_the_answer_alone(self):
        for version, headers in (("HTTP/1.0", ["Expect: 100-continue"]), ("HTTP/1.1", ["Expect: something"]), ("HTTP/1.1", [])):
            with self.subTest(version=version, headers=headers):
                s = self.ask("/v1/chat/completions", ["Content-Type: application/json", f"Content-Length: {len(CHAT)}", *headers], version)
                self.assertEqual(select.select([s], [], [], 0.2)[0], [])                 # nothing comes before the body is sent
                s.sendall(CHAT)
                self.assertTrue(self.answer(s).startswith(b"HTTP/1.0 200 "))


if __name__ == "__main__":
    unittest.main()
