"""Server TLS: loading user-provided certificates, the --tls modes, the doctor check, and the handshake."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import os
import socket
import ssl
import tempfile
import threading
import time
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

from serve import tls
from serve.tls import (TLS_HANDSHAKE_S, TlsConfig, check_tls_settings,
                       handshake_server_socket, load_tls_context, tls_mode)
from serve.tests.test_cert import generate_self_signed_cert


def _pem_der(pem: bytes) -> bytes:
    body = "".join(line for line in pem.decode().splitlines() if line.strip() and not line.startswith("-----"))
    return base64.b64decode(body)


def write_pair(directory: Path, dns=("localhost",), ips=("127.0.0.1", "::1")):
    cert, key = generate_self_signed_cert(dns, ips)
    cert_path, key_path = directory / "cert.pem", directory / "key.pem"
    cert_path.write_bytes(cert)
    key_path.write_bytes(key)
    return cert_path, key_path


@contextlib.contextmanager
def paired_sockets():
    """A listening socket, a connected client and the accepted server-side socket."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    client = socket.create_connection(listener.getsockname())
    raw, _ = listener.accept()
    try:
        yield listener, client, raw
    finally:
        for sock in (listener, client, raw):
            try:
                sock.close()
            except OSError:
                pass


def server_handshake(result, ctx, raw, timeout=8, exchange=False):
    """Run handshake_server_socket in a thread, recording the outcome in result."""
    def run():
        try:
            sock = handshake_server_socket(ctx, raw, timeout_s=timeout)
            result["version"] = sock.version()
            result["blocking"] = sock.getblocking()
            if exchange:
                result["received"] = sock.recv(100)
                sock.sendall(b"pong")
            sock.close()
        except BaseException as e:
            result["error"] = e
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def verifying_client(cert_path: Path) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(cafile=str(cert_path))
    return ctx


class LoadContextTest(unittest.TestCase):
    def test_missing_file_and_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d)
            missing = d / "nope.pem"
            with self.assertRaisesRegex(ValueError, r"--tls-cert: file not found"):
                load_tls_context(missing, key_path)
            with self.assertRaisesRegex(ValueError, r"--tls-key: file not found"):
                load_tls_context(cert_path, missing)
            with self.assertRaisesRegex(ValueError, r"--tls-cert: .* is a directory"):
                load_tls_context(d, key_path)
            with self.assertRaisesRegex(ValueError, r"--tls-key: .* is a directory"):
                load_tls_context(cert_path, d)

    def test_unreadable_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d)
            real_access = os.access

            def fake_access(path, mode):
                return False if Path(path) == key_path else real_access(path, mode)

            with mock.patch.object(tls.os, "access", side_effect=fake_access):
                with self.assertRaisesRegex(ValueError, r"--tls-key: cannot read"):
                    load_tls_context(cert_path, key_path)

    def test_config_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d)
            config = load_tls_context(cert_path, key_path)
            self.assertIsInstance(config, TlsConfig)
            self.assertEqual((config.cert_path, config.key_path), (cert_path, key_path))
            self.assertEqual(config.fingerprint, hashlib.sha256(_pem_der(cert_path.read_bytes())).hexdigest())
            self.assertEqual(config.context.minimum_version, ssl.TLSVersion.TLSv1_2)
            with self.assertRaises(AttributeError):
                config.fingerprint = "x"                                         # frozen

    def test_mismatched_pair_without_chain_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, _ = write_pair(d)
            _, other_key = generate_self_signed_cert(("localhost",), ("127.0.0.1",))
            key_path = d / "other.pem"
            key_path.write_bytes(other_key)
            with self.assertRaises(ValueError) as cm:
                load_tls_context(cert_path, key_path)
            self.assertTrue(str(cm.exception).startswith("--tls-cert / --tls-key:"))
            self.assertNotIn("leaf certificate", str(cm.exception))

    def test_reversed_chain_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_a, key_a = generate_self_signed_cert(("localhost",), ("127.0.0.1",))
            cert_b, _ = generate_self_signed_cert(("localhost",), ("127.0.0.1",))
            chain_path, key_path = d / "chain.pem", d / "key.pem"
            chain_path.write_bytes(cert_b + cert_a)                             # the leaf is second
            key_path.write_bytes(key_a)
            with self.assertRaises(ValueError) as cm:
                load_tls_context(chain_path, key_path)
            self.assertIn("put the server's leaf certificate first", str(cm.exception))

    def test_encrypted_key_rejected_at_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, _ = write_pair(d)
            body = base64.b64encode(b"not a real encrypted key").decode()
            enc_path = d / "enc.pem"
            enc_path.write_text(f"-----BEGIN ENCRYPTED PRIVATE KEY-----\n{body}\n"
                                f"-----END ENCRYPTED PRIVATE KEY-----\n")
            proc_path = d / "proc.pem"
            proc_path.write_text(f"-----BEGIN PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\n\n{body}\n"
                                 f"-----END PRIVATE KEY-----\n")
            for path in (enc_path, proc_path):
                started = time.monotonic()
                with self.assertRaisesRegex(ValueError, "encrypted"):
                    load_tls_context(cert_path, path)
                self.assertLess(time.monotonic() - started, 5.0)                # no prompt, no hang

    def test_trusted_certificate_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d)
            der = _pem_der(cert_path.read_bytes())
            # OpenSSL TRUSTED CERTIFICATE blocks append an X509_AUX sequence after the X.509 certificate DER
            body = base64.b64encode(der + b"\x30\x03\x02\x01\x01").decode()
            trusted_path = d / "trusted.pem"
            trusted_path.write_text(f"-----BEGIN TRUSTED CERTIFICATE-----\n{body}\n"
                                    f"-----END TRUSTED CERTIFICATE-----\n")
            plain = load_tls_context(cert_path, key_path)
            self.assertEqual(tls._leaf_fingerprint(trusted_path), plain.fingerprint)
            self.assertEqual(plain.fingerprint, hashlib.sha256(der).hexdigest())

    def test_fingerprint_ignores_a_comment_naming_the_delimiter(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d)
            real = cert_path.read_bytes()
            # OpenSSL skips the lines before the block; the fingerprint must not let a comment join it
            cert_path.write_bytes(b"# -----BEGIN CERTIFICATE-----\nnot the key\n" + real)
            self.assertEqual(load_tls_context(cert_path, key_path).fingerprint,
                             hashlib.sha256(_pem_der(real)).hexdigest())

    def test_real_handshake_and_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d, ips=("127.0.0.1",))
            config = load_tls_context(cert_path, key_path)
            for max_version, expected in ((None, "TLSv1.3"), (ssl.TLSVersion.TLSv1_2, "TLSv1.2")):
                with self.subTest(version=expected), paired_sockets() as (listener, client, raw):
                    result = {}
                    thread = server_handshake(result, config.context, raw, exchange=True)
                    client_ctx = verifying_client(cert_path)
                    if max_version is not None:
                        client_ctx.maximum_version = max_version
                    tls_client = client_ctx.wrap_socket(client, server_hostname="127.0.0.1")
                    tls_client.sendall(b"ping")
                    self.assertEqual(tls_client.recv(100), b"pong")
                    thread.join(10)
                    self.assertNotIn("error", result)
                    self.assertEqual(result["version"], expected)
                    self.assertTrue(result["blocking"])
                    self.assertEqual(result["received"], b"ping")
                    tls_client.close()

    def test_tls_below_1_2_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d, ips=("127.0.0.1",))
            config = load_tls_context(cert_path, key_path)
            with paired_sockets() as (listener, client, raw):
                result = {}
                thread = server_handshake(result, config.context, raw, timeout=1.5)
                client_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=DeprecationWarning)
                    client_ctx.maximum_version = ssl.TLSVersion.TLSv1_1
                with self.assertRaises(ssl.SSLError):
                    client_ctx.wrap_socket(client, server_hostname="127.0.0.1")
                thread.join(5)


class ModeTest(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(tls_mode(None, None, None), "off")
        self.assertEqual(tls_mode("", "", ""), "off")
        self.assertEqual(tls_mode("off", "c", "k"), "off")
        self.assertEqual(tls_mode("on", "c", "k"), "on")
        self.assertEqual(tls_mode(None, "c", "k"), "on")

    def test_mode_errors(self):
        cases = (
            (("on", None, None), "needs --tls-cert FILE and --tls-key FILE"),
            (("on", "c", None), "--tls-cert needs --tls-key FILE"),
            (("on", None, "k"), "--tls-key needs --tls-cert FILE"),
            ((None, "c", None), "--tls-cert needs --tls-key FILE"),
            ((None, None, "k"), "--tls-key needs --tls-cert FILE"),
            (("weird", None, None), "unknown mode"),
        )
        for args, message in cases:
            with self.assertRaises(ValueError, msg=args) as cm:
                tls_mode(*args)
            self.assertIn(message, str(cm.exception))


class CheckSettingsTest(unittest.TestCase):
    def test_check_off(self):
        self.assertIsNone(check_tls_settings(types.SimpleNamespace(tls="off", tls_cert="", tls_key="")))
        self.assertIsNone(check_tls_settings(types.SimpleNamespace()))

    def test_check_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d)
            args = types.SimpleNamespace(tls="on", tls_cert=str(cert_path), tls_key=str(key_path))
            self.assertEqual(check_tls_settings(args), ("tls", f"tls: {cert_path}"))
            args.tls_cert = str(d / "missing.pem")
            with self.assertRaises(ValueError):
                check_tls_settings(args)


class HandshakeTest(unittest.TestCase):
    def test_default_timeout(self):
        self.assertEqual(handshake_server_socket.__defaults__, (TLS_HANDSHAKE_S,))

    def test_silent_peer_times_out_and_closes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d, ips=("127.0.0.1",))
            config = load_tls_context(cert_path, key_path)
            with paired_sockets() as (listener, client, raw):
                started = time.monotonic()
                with self.assertRaises(TimeoutError) as cm:
                    handshake_server_socket(config.context, raw, timeout_s=0.15)
                elapsed = time.monotonic() - started
                self.assertIn("TLS handshake timed out after 0.15 s", str(cm.exception))
                self.assertGreaterEqual(elapsed, 0.1)
                self.assertLess(elapsed, 5.0)
                self.assertEqual(raw.fileno(), -1)                              # the wrapped socket was closed
                client.settimeout(2)
                self.assertEqual(client.recv(10), b"")                          # the peer sees the connection end

    def test_plain_http_fails_and_closes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d, ips=("127.0.0.1",))
            config = load_tls_context(cert_path, key_path)
            with paired_sockets() as (listener, client, raw):
                client.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
                with self.assertRaises(ssl.SSLError):
                    handshake_server_socket(config.context, raw, timeout_s=3)
                self.assertEqual(raw.fileno(), -1)

    def test_success_returns_a_usable_socket(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d, ips=("127.0.0.1",))
            config = load_tls_context(cert_path, key_path)
            with paired_sockets() as (listener, client, raw):
                result = {}
                thread = server_handshake(result, config.context, raw, exchange=True)
                tls_client = verifying_client(cert_path).wrap_socket(client, server_hostname="127.0.0.1")
                tls_client.sendall(b"ping")
                self.assertEqual(tls_client.recv(100), b"pong")
                thread.join(10)
                self.assertNotIn("error", result)
                self.assertEqual(result["received"], b"ping")
                tls_client.close()

    def test_concurrent_peer_closed_backpressure_and_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d, ips=("127.0.0.1",))
            config = load_tls_context(cert_path, key_path)
            with paired_sockets() as (listener, client, raw):
                for s in (client, raw):
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16384)
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16384)
                holder = {}

                def accept():
                    ts = handshake_server_socket(config.context, raw)
                    ts.settimeout(5.0)
                    holder["ts"] = ts

                th = threading.Thread(target=accept, daemon=True)
                th.start()
                tls_client = verifying_client(cert_path).wrap_socket(client, server_hostname="127.0.0.1")
                th.join(5)
                ts = holder["ts"]
                stop = threading.Event()
                watcher_errors = []

                def hammer_probe():
                    while not stop.is_set():
                        try:
                            ts.peer_closed()
                        except BaseException as exc:
                            watcher_errors.append(exc)

                probe = threading.Thread(target=hammer_probe, daemon=True)
                probe.start()
                payload = b"x" * (2 << 20)
                received = bytearray()

                def drain():
                    while len(received) < len(payload):
                        chunk = tls_client.recv(32768)
                        if not chunk:
                            break
                        received.extend(chunk)

                reader = threading.Thread(target=drain, daemon=True)
                reader.start()
                ts.sendall(payload)
                reader.join(10)
                self.assertEqual(bytes(received), payload)
                ts.close_notify()
                ts.shutdown(socket.SHUT_WR)
                with self.assertRaises(OSError):
                    ts.send(b"plain")
                ts.close()
                stop.set()
                probe.join(2)
                tls_client.close()
                self.assertEqual(watcher_errors, [])


if __name__ == "__main__":
    unittest.main()