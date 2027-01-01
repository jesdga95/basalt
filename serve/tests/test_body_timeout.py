"""A request body that stops arriving is a 408 and gives the handler thread back; a client that keeps sending,
however slowly, is never cut off.  handler.HTTP_BODY_S is a per-read deadline, not a total one.  The request line and
headers, which come before any authentication, have a total deadline: handler_body.HTTP_HEAD_S.  A refusal
drains a body it will not read, and handler.DRAIN_BODY_S caps that wait: a stalled body holds the refusal
for the drain deadline, not the socket one."""
from __future__ import annotations

import json
import socket
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import handler, handler_body
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CRLF = b"\r\n"
REQ = json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()


class BodyTimeout(unittest.TestCase):
    def start(self, body_s: float, api_key: str = ""):
        """A server whose connection deadline is `body_s` seconds (the handler reads the constant when it is built)."""
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hello there", max_context=4096), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.api_key = api_key
        with mock.patch.object(handler, "HTTP_BODY_S", body_s):
            return serve(svc, port=0)

    def stop(self, httpd):
        httpd.shutdown()
        httpd.server_close()

    @staticmethod
    def head(extra: list[bytes]) -> bytes:
        return (b"POST /v1/chat/completions HTTP/1.1" + CRLF + b"Host: 127.0.0.1" + CRLF
                + b"Content-Type: application/json" + CRLF + CRLF.join(extra) + CRLF + CRLF)

    @staticmethod
    def status(s: socket.socket) -> int:
        """The status of the one answer, or -1 when the server closed the connection without one."""
        data = b""
        while CRLF + CRLF not in data:
            piece = s.recv(65536)
            if not piece:
                return -1
            data += piece
        return int(data.split(b" ", 2)[1])

    def test_a_body_that_stops_arriving_is_a_408(self):
        """The client this is for: a connection that dies without a close (a laptop sleeping, a link dropping
        mid-body).  Without the deadline the thread sits in rfile.read() until the server ends."""
        httpd = self.start(0.5)
        try:
            with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=20) as s:
                s.sendall(self.head([b"Content-Length: 400"]) + REQ[:10])       # 390 bytes never come
                t0 = time.monotonic()
                self.assertEqual(self.status(s), 408)
                self.assertLess(time.monotonic() - t0, 10)                      # the deadline, not a hang
        finally:
            self.stop(httpd)

    def test_a_chunked_body_that_stops_is_a_408(self):
        httpd = self.start(0.5)
        try:
            with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=20) as s:
                s.sendall(self.head([b"Transfer-Encoding: chunked"]) + b"190" + CRLF + REQ[:8])
                self.assertEqual(self.status(s), 408)
        finally:
            self.stop(httpd)

    def test_a_slow_body_that_keeps_arriving_is_never_cut_off(self):
        """Six times slower than the deadline in total, and served: the deadline is one read, not the request."""
        httpd = self.start(1.0)
        try:
            with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=30) as s:
                s.sendall(self.head([f"Content-Length: {len(REQ)}".encode()]))
                for i in range(0, len(REQ), 8):
                    s.sendall(REQ[i:i + 8])
                    time.sleep(0.2)                                             # every read stays under 1 s
                self.assertEqual(self.status(s), 200)
        finally:
            self.stop(httpd)

    def test_a_connection_that_sends_nothing_is_released(self):
        """The header side of the same deadline: handle_one_request ends the request, the thread goes back."""
        httpd = self.start(0.5)
        try:
            with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=20) as s:
                self.assertEqual(self.status(s), -1)                            # closed, not held
        finally:
            self.stop(httpd)


    def test_headers_that_drip_are_cut_off_at_the_head_deadline(self):
        """Before any authentication, a head sent a byte at a time is no slow link: every read is within the
        connection's deadline, but the head as a whole is not."""
        httpd = self.start(1.0)
        try:
            with mock.patch.object(handler_body, "HTTP_HEAD_S", 1.5), \
                    socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=20) as s:
                s.settimeout(0.3)
                t0, gone = time.monotonic(), False
                for byte in self.head([b"Content-Length: 0"]):
                    try:
                        s.sendall(bytes([byte]))
                        if s.recv(1) == b"":
                            gone = True
                    except TimeoutError:                                        # the pace: one byte per 0.3 s
                        pass
                    except OSError:
                        gone = True
                    if gone or time.monotonic() - t0 > 6:
                        break
                self.assertTrue(gone, "the connection is still open after the head's deadline")
                self.assertLess(time.monotonic() - t0, 4)
        finally:
            self.stop(httpd)

    def test_a_head_that_arrives_in_pieces_within_the_deadline_is_served(self):
        httpd = self.start(1.0)
        try:
            with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=20) as s:
                head = self.head([f"Content-Length: {len(REQ)}".encode()])
                s.sendall(head[:20])
                time.sleep(0.3)
                s.sendall(head[20:] + REQ)
                self.assertEqual(self.status(s), 200)
        finally:
            self.stop(httpd)

    def test_a_refusal_does_not_drain_a_body_that_drips(self):
        """A wrong key is answered after its body is drained; a body of bytes that keep coming is not held for
        longer than the drain deadline."""
        httpd = self.start(30.0, api_key="secret")
        try:
            with mock.patch.object(handler, "DRAIN_BODY_S", 1.0), \
                    socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=20) as s:
                s.sendall(self.head([b"Content-Length: 60", b"Authorization: Bearer wrong"]))
                t0 = time.monotonic()
                s.settimeout(0.3)
                while time.monotonic() - t0 < 5:
                    try:
                        s.sendall(b"x")
                        s.recv(1)
                    except TimeoutError:                                        # one byte per 0.3 s
                        continue
                    except OSError:
                        break
                    break
                self.assertLess(time.monotonic() - t0, 3.5)
        finally:
            self.stop(httpd)

    def refuse(self, headers: list[bytes], body: bytes = b"", stop_after: float = 10.0) -> float:
        """Posts to a refused route (401 without the key) and returns the seconds until the answer arrived."""
        httpd = self.start(30.0, api_key="k3y")                                 # the socket deadline is far longer
        try:
            with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=20) as s:
                s.sendall(b"POST /api/monitor/clear HTTP/1.1" + CRLF + b"Host: 127.0.0.1" + CRLF
                          + CRLF.join(headers) + CRLF + CRLF + body)
                t0 = time.monotonic()
                self.assertEqual(self.status(s), 401)
                elapsed = time.monotonic() - t0
            self.assertLess(elapsed, stop_after)
            return elapsed
        finally:
            self.stop(httpd)

    def test_a_stalled_body_holds_a_refusal_for_the_drain_deadline(self):
        """f0dcdc20c (#2612): a refusal drains the body the route will not read, but a body that stops
        arriving holds the refusal only for DRAIN_BODY_S. Patching that constant moves the hold: it is what
        bounds the wait, not the socket deadline and not a fixed sleep."""
        drain = mock.patch.object(handler, "DRAIN_BODY_S", 4.0)                 # read when a drain runs: keep it
        drain.start()                                                           # patched through the request
        self.addCleanup(drain.stop)
        elapsed = self.refuse([b"Content-Length: 400"], b"{}")                  # 398 bytes never come
        self.assertGreaterEqual(elapsed, 3.5, f"the 401 came at {elapsed:.1f} s: the drain did not wait its deadline")

    def test_a_body_over_the_cap_is_refused_without_being_read(self):
        """9bbf4e386: a body above the control-body cap is left unread, so the refusal comes at once: a route
        that will not read the body must not wait for it either."""
        elapsed = self.refuse([b"Content-Length: 99999999"])                    # nothing follows the headers
        self.assertLess(elapsed, 1.0, f"the refusal held {elapsed:.1f} s for a body it must not read")

    def drip_control(self, path: str, headers: list[bytes], payload: bytes, prefix: bytes = b"") -> tuple[int, float]:
        """Posts to a control route, sends `prefix`, then drips `payload` one byte per 0.3 s (under the 2 s read
        timeout) until the server answers or 6 s pass. Returns (status, elapsed_s)."""
        httpd = self.start(30.0)
        try:
            with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=20) as s:
                s.sendall(f"POST {path} HTTP/1.1".encode() + CRLF + b"Host: 127.0.0.1" + CRLF
                          + b"Content-Type: application/json" + CRLF + CRLF.join(headers) + CRLF + CRLF + prefix)
                t0 = time.monotonic()
                data = b""
                s.settimeout(0.3)
                for i in range(len(payload)):
                    if time.monotonic() - t0 >= 6.0:
                        break
                    try:
                        s.sendall(payload[i:i + 1])
                    except OSError:
                        break
                    try:
                        piece = s.recv(65536)
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    if not piece:
                        break
                    data += piece
                    if CRLF + CRLF in data:
                        break
                s.settimeout(2.0)
                while CRLF + CRLF not in data:
                    try:
                        piece = s.recv(65536)
                    except OSError:
                        break
                    if not piece:
                        break
                    data += piece
                elapsed = time.monotonic() - t0
                status = int(data.split(b" ", 2)[1]) if CRLF + CRLF in data else -1
                return status, elapsed
        finally:
            self.stop(httpd)

    def test_a_control_body_that_drips_is_cut_off_at_the_deadline(self):
        """_control_body bounds total read time, not just silence between reads."""
        status, elapsed = self.drip_control("/api/monitor/clear", [b"Content-Length: 60"], b"x" * 60)
        self.assertEqual(status, 400)
        self.assertGreaterEqual(elapsed, 1.5)
        self.assertLess(elapsed, 4.5)

    def test_a_chunked_control_body_that_drips_is_cut_off_at_the_deadline(self):
        status, elapsed = self.drip_control("/unload", [b"Transfer-Encoding: chunked"], b"x" * 60,
                                            prefix=b"3c" + CRLF)
        self.assertEqual(status, 408)
        self.assertGreaterEqual(elapsed, 1.5)
        self.assertLess(elapsed, 4.5)


class _SpyFile:
    def __init__(self, events: list, name: str):
        self.events = events
        self.name = name
        self.closed = False

    def flush(self):
        self.events.append((self.name, "flush"))

    def close(self):
        self.events.append((self.name, "close"))
        self.closed = True


class _SpySocket:
    def __init__(self, events: list, chunks: list[bytes], *, shut_err: Exception | None = None):
        self.events = events
        self._chunks = list(chunks)
        self._shut_err = shut_err
        self.timeouts = []

    def shutdown(self, how: int):
        self.events.append(("sock", "shutdown", how))
        if self._shut_err is not None:
            raise self._shut_err

    def settimeout(self, value: float):
        self.timeouts.append(value)

    def recv(self, size: int) -> bytes:
        self.events.append(("sock", "recv", size))
        if not self._chunks:
            return b""
        chunk = self._chunks.pop(0)
        return chunk[:size]


class CloseDrain(unittest.TestCase):
    @staticmethod
    def _make_handler_class():
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        return handler.make_handler(svc)

    def test_finish_half_closes_and_drains_peer_eof_before_closing_files(self):
        Handler = self._make_handler_class()
        events = []
        h = Handler.__new__(Handler)
        h.wfile = _SpyFile(events, "wfile")
        h.rfile = _SpyFile(events, "rfile")
        h.connection = _SpySocket(events, [b"abc", b"de", b""])
        h.finish()
        self.assertEqual(events, [
            ("wfile", "flush"),
            ("sock", "shutdown", socket.SHUT_WR),
            ("sock", "recv", 4096),
            ("sock", "recv", 4096),
            ("sock", "recv", 4096),
            ("wfile", "close"),
            ("rfile", "close"),
        ])
        self.assertTrue(h.wfile.closed)
        self.assertTrue(h.rfile.closed)
        self.assertEqual(len(h.connection.timeouts), 3)
        self.assertTrue(all(0 < t <= handler_body.CLOSE_DRAIN_S for t in h.connection.timeouts))

    def test_finish_joins_disconnect_watcher_before_draining(self):
        Handler = self._make_handler_class()
        client, server = socket.socketpair()
        try:
            events = []
            h = Handler.__new__(Handler)
            h.wfile = _SpyFile(events, "wfile")
            h.rfile = _SpyFile(events, "rfile")
            h.connection = server
            h.cancel = None
            h.watch_done = None
            h._client_cancel()
            watch_thread = h._watch_thread
            self.assertIsNotNone(watch_thread)
            client.shutdown(socket.SHUT_WR)
            with mock.patch.object(handler_body, "CLOSE_DRAIN_S", 0.5):
                h.finish()
            self.assertFalse(watch_thread.is_alive())
            self.assertTrue(h.watch_done.is_set())
            self.assertTrue(h.wfile.closed)
            self.assertTrue(h.rfile.closed)
        finally:
            client.close()
            server.close()

    def test_finish_caps_drain_at_close_drain_byte_limit(self):
        Handler = self._make_handler_class()
        events = []
        h = Handler.__new__(Handler)
        h.wfile = _SpyFile(events, "wfile")
        h.rfile = _SpyFile(events, "rfile")
        h.connection = _SpySocket(events, [b"x" * 4096] * 32)
        with mock.patch.object(handler_body, "CLOSE_DRAIN_MAX", 6000):
            h.finish()
        recv_sizes = [ev[2] for ev in events if ev[:2] == ("sock", "recv")]
        self.assertEqual(recv_sizes, [4096, 1904])
        self.assertTrue(h.wfile.closed)
        self.assertTrue(h.rfile.closed)

    def test_finish_caps_drain_at_close_drain_deadline(self):
        Handler = self._make_handler_class()
        client, server = socket.socketpair()
        try:
            events = []
            h = Handler.__new__(Handler)
            h.wfile = _SpyFile(events, "wfile")
            h.rfile = _SpyFile(events, "rfile")
            h.connection = server
            with mock.patch.object(handler_body, "CLOSE_DRAIN_S", 0.15):
                t0 = time.monotonic()
                h.finish()
                elapsed = time.monotonic() - t0
            self.assertGreaterEqual(elapsed, 0.1)
            self.assertLess(elapsed, 1.0)
            client.settimeout(1.0)
            self.assertEqual(client.recv(16), b"")
            self.assertTrue(h.wfile.closed)
            self.assertTrue(h.rfile.closed)
        finally:
            client.close()
            server.close()

    def test_finish_skips_drain_when_half_close_fails(self):
        Handler = self._make_handler_class()
        events = []
        h = Handler.__new__(Handler)
        h.wfile = _SpyFile(events, "wfile")
        h.rfile = _SpyFile(events, "rfile")
        h.connection = _SpySocket(events, [b"ignored"], shut_err=OSError("not connected"))
        h.finish()
        self.assertEqual(events, [
            ("wfile", "flush"),
            ("sock", "shutdown", socket.SHUT_WR),
            ("wfile", "close"),
            ("rfile", "close"),
        ])

    def test_unread_request_body_does_not_reset_early_response(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hello", max_context=4096), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            entered_finish = threading.Event()
            orig_finish = httpd.RequestHandlerClass.finish

            def tracked_finish(req_handler):
                entered_finish.set()
                return orig_finish(req_handler)

            httpd.RequestHandlerClass.finish = tracked_finish
            head = (b"POST /v1/chat/completions HTTP/1.1" + CRLF + b"Host: forbidden.invalid" + CRLF
                    + b"Content-Type: application/json" + CRLF + b"Content-Length: 4096" + CRLF + CRLF)
            for _ in range(5):
                entered_finish.clear()
                with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=10) as s:
                    s.sendall(head)
                    self.assertTrue(entered_finish.wait(timeout=5.0))
                    self.assertEqual(s.recv(1, socket.MSG_PEEK), b"H")
                    s.sendall(b"x" * 4096)
                    s.shutdown(socket.SHUT_WR)
                    data = b""
                    while True:
                        piece = s.recv(65536)
                        if not piece:
                            break
                        data += piece
                resp_head, _, body = data.partition(CRLF + CRLF)
                self.assertEqual(int(resp_head.split(b" ", 2)[1]), 403)
                self.assertEqual(json.loads(body)["error"]["type"], "forbidden")
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
