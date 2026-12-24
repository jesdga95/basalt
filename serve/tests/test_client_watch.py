"""Client disconnect watcher: no busy-spin on unread bytes, a TLS peer answered under the socket's lock, works
past FD_SETSIZE, and falls back cleanly."""
from __future__ import annotations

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


def _start_watch(sock):
    before = {th.ident for th in threading.enumerate()}
    h = _DummyHandler(sock)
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


if __name__ == "__main__":
    unittest.main()
