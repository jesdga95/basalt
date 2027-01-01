"""Client disconnect watcher: no busy-spin on unread bytes, a TLS peer answered under the socket's lock, works
past FD_SETSIZE, and falls back cleanly."""
from __future__ import annotations

import io
import os
import select
import socket
import ssl
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import handler_body
from serve.tests.test_cert import generate_self_signed_cert
from serve.tls import handshake_server_socket, load_tls_context


class _FakeShared:
    max_payload = 1 << 20


class _DummyHandler(handler_body.body_reading(_FakeShared())):
    def __init__(self, sock):
        self.connection = sock
        self.cancel = None
        self.watch_done = None


class _CountingSocket:
    def __init__(self, sock: socket.socket):
        self._sock = sock
        self.peek_calls = 0

    def fileno(self) -> int:
        return self._sock.fileno()

    def recv(self, n: int, flags: int = 0) -> bytes:
        self.peek_calls += 1
        return self._sock.recv(n, flags)


class _ErrorSocket:
    def __init__(self, sock: socket.socket, exc: Exception):
        self._sock = sock
        self._exc = exc

    def fileno(self) -> int:
        return self._sock.fileno()

    def recv(self, n: int, flags: int = 0) -> bytes:
        raise self._exc


def _start_watch(sock, body_reading=False):
    before = {th.ident for th in threading.enumerate()}
    h = _DummyHandler(sock)
    h._body_reading = body_reading
    cancel = h._client_cancel()
    watcher = None
    for _ in range(100):
        for th in threading.enumerate():
            if th.ident not in before and th.name == "client-watch":
                watcher = th
                break
        if watcher is not None:
            break
        time.sleep(0.002)
    return h, cancel, watcher


class ClientWatchTest(unittest.TestCase):
    def test_unread_bytes_do_not_busy_spin_and_done_wakes_immediately(self):
        client, server = socket.socketpair()
        try:
            counting = _CountingSocket(server)
            client.sendall(b"\r\n")
            h, cancel, watcher = _start_watch(counting)
            self.assertIsNotNone(watcher)
            time.sleep(0.3)
            self.assertFalse(cancel.is_set())
            self.assertGreaterEqual(counting.peek_calls, 1)
            self.assertLessEqual(counting.peek_calls, 3)

            t0 = time.monotonic()
            h.watch_done.set()
            watcher.join(timeout=1.0)
            self.assertFalse(watcher.is_alive())
            self.assertLess(time.monotonic() - t0, 0.25)
            self.assertFalse(cancel.is_set())
            # Unread bytes are never consumed by the watcher.
            self.assertEqual(server.recv(2), b"\r\n")
        finally:
            client.close()
            server.close()

    def test_unread_bytes_resume_watching_once_buffer_is_drained(self):
        client, server = socket.socketpair()
        try:
            with mock.patch.object(handler_body, "_UNREAD_BACKOFF_S", 0.05):
                client.sendall(b"x")
                h, cancel, watcher = _start_watch(server)
                time.sleep(0.03)
                self.assertFalse(cancel.is_set())
                self.assertEqual(server.recv(1), b"x")
                client.close()
                self.assertTrue(cancel.wait(timeout=1.0))
                h.watch_done.set()
                if watcher is not None:
                    watcher.join(timeout=1.0)
                    self.assertFalse(watcher.is_alive())
        finally:
            client.close()
            server.close()

    @unittest.skipUnless(hasattr(select, "POLLRDHUP"), "needs POLLRDHUP")
    def test_disconnect_behind_unread_bytes(self):
        client, server = socket.socketpair()
        with client, server:
            client.sendall(b"trailing")
            client.close()
            h, cancel, watcher = _start_watch(server)
            try:
                self.assertTrue(cancel.wait(timeout=1.5))
                self.assertEqual(server.recv(8), b"trailing")
            finally:
                h.watch_done.set()
                if watcher:
                    watcher.join(timeout=1)

    def test_peer_disconnect_wakes_immediately(self):
        client, server = socket.socketpair()
        try:
            h, cancel, watcher = _start_watch(server)
            time.sleep(0.03)
            t0 = time.monotonic()
            client.close()
            self.assertTrue(cancel.wait(timeout=1.0))
            self.assertLess(time.monotonic() - t0, 0.25)
            h.watch_done.set()
            if watcher is not None:
                watcher.join(timeout=1.0)
                self.assertFalse(watcher.is_alive())
        finally:
            client.close()
            server.close()

    def test_connection_reset_cancels_in_flight_request(self):
        client, server = socket.socketpair()
        try:
            client.sendall(b"x")
            h, cancel, watcher = _start_watch(_ErrorSocket(server, ConnectionResetError("reset")))
            self.assertTrue(cancel.wait(timeout=1.0))
            h.watch_done.set()
            if watcher is not None:
                watcher.join(timeout=1.0)
                self.assertFalse(watcher.is_alive())
        finally:
            client.close()
            server.close()

    @unittest.skipIf(os.name == "nt", "POSIX FD_SETSIZE test requires Unix fd numbering")
    def test_high_fd_disconnect_is_detected(self):
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft < 1100:
            if hard < 1100:
                self.skipTest("RLIMIT_NOFILE hard limit below 1100")
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(2048, hard), hard))
        held = []
        client = server = None
        try:
            while True:
                fd = os.open(os.devnull, os.O_RDONLY)
                held.append(fd)
                if fd >= 1030:
                    break
            client, server = socket.socketpair()
            self.assertGreaterEqual(server.fileno(), 1024)
            h, cancel, watcher = _start_watch(server)
            time.sleep(0.03)
            t0 = time.monotonic()
            client.close()
            self.assertTrue(cancel.wait(timeout=1.0))
            self.assertLess(time.monotonic() - t0, 0.25)
            h.watch_done.set()
            if watcher is not None:
                watcher.join(timeout=1.0)
                self.assertFalse(watcher.is_alive())
        finally:
            if client is not None:
                client.close()
            if server is not None:
                server.close()
            for fd in held:
                os.close(fd)

    def test_socketpair_unavailable_falls_back_to_selector_polling(self):
        client, server = socket.socketpair()
        try:
            with (mock.patch.object(handler_body, "_UNREAD_BACKOFF_S", 0.02),
                  mock.patch.object(handler_body.socket, "socketpair", side_effect=OSError("unavailable"))):
                h, cancel, watcher = _start_watch(server)
                time.sleep(0.03)
                self.assertFalse(cancel.is_set())
                client.close()
                self.assertTrue(cancel.wait(timeout=1.0))
                h.watch_done.set()
                if watcher is not None:
                    watcher.join(timeout=1.0)
                    self.assertFalse(watcher.is_alive())
        finally:
            client.close()
            server.close()

    def test_mock_connection_without_fd_exits_cleanly(self):
        h, cancel, watcher = _start_watch(object())
        if watcher is not None:
            watcher.join(timeout=1.0)
            self.assertFalse(watcher.is_alive())
        self.assertFalse(cancel.is_set())
        h.watch_done.set()


class ClientGoneTlsTest(unittest.TestCase):
    """The watcher's TLS path: peer_closed answers under the socket's lock and through trailing bytes. A raw
    descriptor peek instead blocks on the socket's timeout once OpenSSL already holds the pending record."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        d = Path(self.dir.name)
        cert, key = generate_self_signed_cert(("localhost",), ("127.0.0.1",))
        self.cert_path, self.key_path = d / "cert.pem", d / "key.pem"
        self.cert_path.write_bytes(cert)
        self.key_path.write_bytes(key)
        self.config = load_tls_context(self.cert_path, self.key_path)

    def _tls_pair(self):
        """A connected client and its handshaken server-side socket; all three close when the test ends."""
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        client = socket.create_connection(listener.getsockname())
        raw, _ = listener.accept()
        holder = {}

        def handshake():
            holder["ts"] = handshake_server_socket(self.config.context, raw, timeout_s=5)

        th = threading.Thread(target=handshake, daemon=True)
        th.start()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.load_verify_locations(cafile=str(self.cert_path))
        tls_client = ctx.wrap_socket(client, server_hostname="127.0.0.1")
        th.join(5)
        self.addCleanup(lambda: [s.close() for s in (holder.get("ts"), tls_client, listener)])
        return tls_client, holder["ts"]

    def test_a_silent_tls_peer_is_not_gone_and_the_call_never_blocks(self):
        _, ts = self._tls_pair()
        ts.settimeout(0.3)                                 # a raw descriptor peek would block this long and raise
        started = time.monotonic()
        self.assertFalse(handler_body._client_gone(ts))
        self.assertLess(time.monotonic() - started, 0.25)

    def test_trailing_bytes_do_not_hide_a_close_notify(self):
        tls_client, ts = self._tls_pair()
        tls_client.sendall(b"x" * 200)                     # more than one 64-byte read: a short drain stops short
        tls_client.setblocking(False)                      # unwrap waits for the server's reply alert: never block on it
        try:
            tls_client.unwrap()
        except OSError:
            pass                                           # the close_notify went out; the wait ended in WantRead
        finally:
            tls_client.setblocking(True)
        time.sleep(0.2)                                    # let both records land in the server's receive buffer
        self.assertTrue(handler_body._client_gone(ts))

    def test_a_half_closed_complete_upload_is_left_to_the_reader_until_drained(self):
        """A complete upload whose client half-closes before the feed starts: the live-body probe answers it
        alone, so the FIN behind the queued bytes does not cancel - the bytes survive for the reader, and the
        FIN is seen once the buffer drains. shutdown(SHUT_WR) is a plain TCP end: no close_notify goes out."""
        tls_client, ts = self._tls_pair()
        upload = b'{"prompt": "Once upon a time"}\n' * 4
        ts.settimeout(2.0)
        with mock.patch.object(handler_body, "_UNREAD_BACKOFF_S", 0.05):
            h, cancel, watcher = _start_watch(ts, body_reading=True)
            try:
                tls_client.sendall(upload)
                tls_client.shutdown(socket.SHUT_WR)       # the FIN queues behind the upload's bytes
                time.sleep(0.25)                          # several probe cycles with the bytes still pending
                self.assertFalse(cancel.is_set())
                received = b""
                deadline = time.monotonic() + 2.0
                while len(received) < len(upload) and time.monotonic() < deadline:
                    received += ts.recv(65536)
                self.assertEqual(received, upload)
                self.assertTrue(cancel.wait(timeout=2.0), "the FIN behind a drained buffer went unseen")
            finally:
                h.watch_done.set()
                if watcher is not None:
                    watcher.join(timeout=1.0)

    def test_tls_bytes_buffered_past_a_raw_eof_survive_until_drained(self):
        """A one-byte read pulls OpenSSL's whole record off the wire: the raw descriptor then sits at EOF while
        the record's remaining plaintext is pending in _sslobj. The live watcher must not answer that raw end
        while bytes are pending - the reader drains them, and the FIN cancels only after the last byte."""
        tls_client, ts = self._tls_pair()
        upload = b"x" * 200                                 # one TLS record, more than one byte
        ts.settimeout(2.0)
        tls_client.sendall(upload)
        tls_client.shutdown(socket.SHUT_WR)                 # a plain TCP end queues behind the record
        self.assertEqual(ts.recv(1), upload[:1])            # the record lands in _sslobj; the rest stays pending
        ready, _, _ = select.select([ts], [], [], 2.0)      # the FIN reaches the kernel: the raw fd reads as EOF
        self.assertTrue(ready)
        self.assertGreater(ts.pending(), 0)
        prev = ts.gettimeout()
        ts.setblocking(False)
        try:
            # The probe's raw view of the descriptor, non-blocking as _nonblocking makes it: empty at EOF.
            self.assertEqual(socket.socket.recv(ts, 1, socket.MSG_PEEK), b"")
        finally:
            ts.settimeout(prev)

        # Record when the watcher probes without changing any answer it gets.
        probed = threading.Event()

        def _recording(method):
            def call(*args, **kwargs):
                try:
                    return method(*args, **kwargs)
                finally:
                    probed.set()
            return call

        ts.peer_closed = _recording(ts.peer_closed)
        ts.pending = _recording(ts.pending)
        h, cancel, watcher = _start_watch(ts, body_reading=True)
        try:
            self.assertTrue(probed.wait(timeout=2.0), "the watcher never probed the TLS socket")
            self.assertFalse(cancel.wait(timeout=0.25),
                             "the watcher cancelled over plaintext bytes still pending in _sslobj")
            remainder = upload[1:]
            received = b""
            deadline = time.monotonic() + 2.0
            while len(received) < len(remainder) and time.monotonic() < deadline:
                chunk = ts.recv(min(65536, len(remainder) - len(received)))
                if not chunk:
                    break
                received += chunk
            self.assertEqual(received, remainder)
            self.assertTrue(cancel.wait(timeout=2.0), "the FIN behind a drained buffer went unseen")
        finally:
            h.watch_done.set()
            if watcher is not None:
                watcher.join(timeout=1.0)
                self.assertFalse(watcher.is_alive())

    def test_reader_buffered_bytes_past_a_raw_eof_are_not_gone(self):
        """One raw read drained the body's record into the reader's BufferedReader: pending() is 0 and the raw
        fd sits at EOF, yet undelivered chunk bytes are the reader's. The live watcher on this handler must not
        cancel them, and answers the FIN only once the generator has consumed the buffer."""
        tls_client, ts = self._tls_pair()
        body = b"".join(f"{len(p):x}\r\n".encode() + p + b"\r\n"
                        for p in (b'{"prompt": "A"}\n', b'{"prompt": "B"}\n')) + b"0\r\n\r\n"
        ts.settimeout(2.0)
        tls_client.sendall(body)
        tls_client.shutdown(socket.SHUT_WR)                # the FIN queues behind the body's single record
        h = _DummyHandler(ts)
        h.headers = {"Transfer-Encoding": "chunked"}
        h.rfile = io.BufferedReader(handler_body._Deadline(ts.makefile("rb").detach(), ts, None))
        try:
            lines = h._body_lines()
            self.assertEqual(next(lines), b'{"prompt": "A"}')   # the raw read buffered the whole record
            ready, _, _ = select.select([ts], [], [], 2.0)      # the FIN reaches the kernel: raw fd at EOF
            self.assertTrue(ready)
            self.assertEqual(ts.pending(), 0)
            self.assertNotEqual(h.rfile.peek(1), b"")           # the unread chunk bytes sit in the buffer
            prev = ts.gettimeout()
            ts.setblocking(False)
            try:
                self.assertEqual(socket.socket.recv(ts, 1, socket.MSG_PEEK), b"")
            finally:
                ts.settimeout(prev)
            probed = threading.Event()
            real_peer_closed = ts.peer_closed

            def recording(body_reading=False):
                try:
                    return real_peer_closed(body_reading=body_reading)
                finally:
                    probed.set()

            ts.peer_closed = recording
            cancel = h._client_cancel()                       # the live watcher on this very handler
            try:
                self.assertTrue(probed.wait(timeout=2.0), "the watcher never probed the TLS socket")
                self.assertFalse(cancel.wait(timeout=0.25),
                                 "the watcher cancelled over bytes the reader's buffer still holds")
                self.assertEqual(list(lines), [b'{"prompt": "B"}'])  # served from the buffer: nothing consumed
                self.assertTrue(cancel.wait(timeout=2.0), "the FIN behind a drained buffer went unseen")
            finally:
                if h.watch_done is not None:
                    h.watch_done.set()
                watcher = h._watch_thread
                if watcher is not None:
                    watcher.join(timeout=1.0)
                    self.assertFalse(watcher.is_alive())
        finally:
            h.rfile.close()


if __name__ == "__main__":
    unittest.main()
