"""Server TLS: loading a user-provided certificate chain and private key into a server SSL context, and a
bounded TLS handshake for accepted sockets."""
from __future__ import annotations

import base64
import contextlib
import errno
import hashlib
import os
import re
import selectors
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from pathlib import Path

TLS_HANDSHAKE_S = 10.0
_PEER_DRAIN_BYTES = 1 << 20                           # one peer_closed drain's bound: an endless sender cannot hold the lock

# PEM blocks as OpenSSL reads them: a delimiter names a block only at the start of its line, so a comment that
# mentions one is skipped, not parsed.
_CERT_PEM_RE = re.compile(r"^-----BEGIN (?:TRUSTED )?CERTIFICATE-----.*?^-----END (?:TRUSTED )?CERTIFICATE-----",
                          re.DOTALL | re.MULTILINE)
_CERT_BEGIN_RE = re.compile(r"^-----BEGIN (?:TRUSTED )?CERTIFICATE-----", re.MULTILINE)


@dataclass(frozen=True)
class TlsConfig:
    """A loaded server TLS context with the certificate and key paths it came from."""
    context: ssl.SSLContext
    cert_path: Path
    key_path: Path
    fingerprint: str


def _first_der_element(der: bytes) -> bytes:
    """The first ASN.1 TLV in der: strips trailing X509_AUX metadata from an OpenSSL TRUSTED CERTIFICATE block."""
    if len(der) < 2 or der[0] != 0x30:
        return der
    first = der[1]
    if first < 0x80:
        end = 2 + first
    else:
        nbytes = first & 0x7F
        if nbytes == 0 or 2 + nbytes > len(der):
            return der
        end = 2 + nbytes + int.from_bytes(der[2:2 + nbytes], "big")
    return der[:end] if end <= len(der) else der


def _leaf_fingerprint(cert_path: Path) -> str:
    """Lowercase hex SHA-256 of the first certificate PEM block's X.509 DER bytes."""
    try:
        text = cert_path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise ValueError(f"--tls-cert: cannot read: {cert_path}: {e}") from None
    match = _CERT_PEM_RE.search(text)
    if match is None:
        raise ValueError(f"--tls-cert: no certificate found in {cert_path}")
    body = "".join(line.strip() for line in match.group(0).splitlines()
                   if line.strip() and not line.strip().startswith("-----"))
    try:
        der = base64.b64decode(body)
    except ValueError as e:
        raise ValueError(f"--tls-cert: cannot decode the certificate in {cert_path}: {e}") from None
    return hashlib.sha256(_first_der_element(der)).hexdigest()


def _pem_block_count(path: Path) -> int:
    try:
        return len(_CERT_BEGIN_RE.findall(path.read_text(encoding="utf-8", errors="replace")))
    except OSError:
        return 0


def _wait_socket(sock: socket.socket, event: int, deadline: float | None) -> bool:
    """Wait until sock is ready for event before deadline (or forever when None). False on timeout."""
    left = None if deadline is None else deadline - time.monotonic()
    if left is not None and left <= 0:
        return False
    with selectors.DefaultSelector() as sel:
        sel.register(sock, event)
        return bool(sel.select(left))


class _ServerSSLSocket(ssl.SSLSocket):
    """Server TLS socket whose post-body writes, close_notify probe and shutdown share a lock around _sslobj."""

    @classmethod
    def _create(cls, *args, **kwargs):
        self = super()._create(*args, **kwargs)
        self._io_lock = threading.Lock()
        return self

    @contextlib.contextmanager
    def _nonblocking(self):
        """Hold _io_lock with the socket temporarily non-blocking, yielding (sslobj, saved_timeout)."""
        with self._io_lock:
            sslobj = self._sslobj
            if sslobj is None:
                yield None, None
                return
            prev = self.gettimeout()
            self.setblocking(False)
            try:
                yield sslobj, prev
            finally:
                try:
                    self.settimeout(prev)
                except OSError:
                    pass

    def shutdown(self, how: int) -> None:
        with self._io_lock:
            super().shutdown(how)

    def _real_close(self) -> None:
        with self._io_lock:
            super()._real_close()

    def send(self, data, flags: int = 0) -> int:
        if flags != 0:
            raise ValueError(f"non-zero flags not allowed in calls to send() on {self.__class__}")
        timeout = deadline = None
        first = True
        while True:
            with self._nonblocking() as (sslobj, prev):
                if sslobj is None:
                    raise OSError(errno.EBADF, "Bad file descriptor")
                if first:
                    first, timeout = False, prev
                    if timeout is not None and timeout > 0:
                        deadline = time.monotonic() + timeout
                try:
                    return sslobj.write(data)
                except ssl.SSLWantReadError:
                    want = selectors.EVENT_READ
                except ssl.SSLWantWriteError:
                    want = selectors.EVENT_WRITE
            if timeout == 0.0:
                raise (ssl.SSLWantReadError if want == selectors.EVENT_READ else ssl.SSLWantWriteError)()
            if not _wait_socket(self, want, deadline):
                raise TimeoutError("timed out")

    def peer_closed(self, body_reading: bool = False) -> bool:
        """True when unread TLS bytes on an already-read HTTP/1.0 connection decode to close_notify or a TLS error.
        Trailing bytes are drained, within a bound, so a close_notify queued behind them is seen in this call. With
        `body_reading` the probe consumes nothing: plaintext still pending in the decoder is the reader's body and
        alive behind a FIN; only an empty raw peek with nothing pending is the end."""
        try:
            with self._nonblocking() as (sslobj, _):
                if sslobj is None:
                    return True
                if body_reading:
                    # A FIN behind plaintext the reader has not taken is the reader's end, not a cancellation:
                    # pending() counts the decoder's buffer only, and nothing is consumed.
                    if sslobj.pending() > 0:
                        return False
                    try:
                        return socket.socket.recv(self, 1, socket.MSG_PEEK) == b""
                    except BlockingIOError:
                        return False
                drained = 0
                while drained < _PEER_DRAIN_BYTES:
                    chunk = sslobj.read(65536)
                    if not chunk:
                        return True
                    drained += len(chunk)
                return False
        except (ssl.SSLWantReadError, ssl.SSLWantWriteError):
            return False
        except (ssl.SSLError, OSError):
            return True

    def close_notify(self, timeout_s: float = 0.05) -> None:
        """Send the server's TLS close_notify alert without waiting for the peer's reply."""
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                with self._nonblocking() as (sslobj, _):
                    if sslobj is None:
                        return
                    sslobj.shutdown()
                    return
            except ssl.SSLWantWriteError:
                pass
            except (ssl.SSLWantReadError, ssl.SSLError, OSError):
                return
            try:
                if not _wait_socket(self, selectors.EVENT_WRITE, deadline):
                    return
            except OSError:
                return


def load_tls_context(cert_path: str | Path, key_path: str | Path) -> TlsConfig:
    """Load a cert/key pair into a server TLS context, with the checks --tls-cert/--tls-key deserve."""
    cert_path, key_path = Path(cert_path), Path(key_path)
    for flag, path in (("--tls-cert", cert_path), ("--tls-key", key_path)):
        if not path.exists():
            raise ValueError(f"{flag}: file not found: {path}")
        if path.is_dir():
            raise ValueError(f"{flag}: {path} is a directory")
        if not os.access(path, os.R_OK):
            raise ValueError(f"{flag}: cannot read: {path}")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.sslsocket_class = _ServerSSLSocket
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    if hasattr(ssl, "OP_NO_RENEGOTIATION"):
        context.options |= ssl.OP_NO_RENEGOTIATION
    try:
        context.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path), password=lambda: "")
    except (ssl.SSLError, OSError) as e:
        try:
            key_bytes = key_path.read_bytes()
        except OSError:
            key_bytes = b""
        hint = ""
        if b"ENCRYPTED" in key_bytes:
            hint = " (the private key is encrypted; give an unencrypted PEM key)"
        elif ("KEY_VALUES_MISMATCH" in str(e) or getattr(e, "reason", "") == "KEY_VALUES_MISMATCH") \
                and _pem_block_count(cert_path) >= 2:
            hint = " (in a certificate chain, put the server's leaf certificate first)"
        raise ValueError(f"--tls-cert / --tls-key: {e}{hint}") from None
    return TlsConfig(context=context, cert_path=cert_path, key_path=key_path,
                     fingerprint=_leaf_fingerprint(cert_path))


def tls_mode(tls: str | None, tls_cert: str | None, tls_key: str | None) -> str:
    """The mode the --tls flags ask for: "off" or "on"."""
    if tls == "off" or not (tls or tls_cert or tls_key):
        return "off"
    if tls == "on" or tls_cert or tls_key:
        if not tls_cert and not tls_key:
            raise ValueError("--tls on needs --tls-cert FILE and --tls-key FILE")
        if tls_key and not tls_cert:
            raise ValueError("--tls-key needs --tls-cert FILE")
        if tls_cert and not tls_key:
            raise ValueError("--tls-cert needs --tls-key FILE")
        return "on"
    raise ValueError(f"--tls: unknown mode {tls!r}")


def check_tls_settings(a) -> tuple[str, str] | None:
    """Read-only check of the TLS flags for basalt doctor: what the server would use, or why it cannot."""
    if tls_mode(getattr(a, "tls", None), getattr(a, "tls_cert", ""), getattr(a, "tls_key", "")) == "off":
        return None
    load_tls_context(a.tls_cert, a.tls_key)
    return ("tls", f"tls: {a.tls_cert}")


def handshake_server_socket(ctx: ssl.SSLContext, sock: socket.socket, timeout_s: float = TLS_HANDSHAKE_S) -> ssl.SSLSocket:
    """Wrap sock in ctx and run the handshake with a deadline; the socket is closed when any step fails."""
    tls_sock = ctx.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
    deadline = time.monotonic() + timeout_s
    try:
        tls_sock.setblocking(False)
        while True:
            try:
                tls_sock.do_handshake()
                break
            except ssl.SSLWantReadError:
                want = selectors.EVENT_READ
            except ssl.SSLWantWriteError:
                want = selectors.EVENT_WRITE
            if not _wait_socket(tls_sock, want, deadline):
                raise TimeoutError(f"TLS handshake timed out after {timeout_s:g} s")
        tls_sock.setblocking(True)
        return tls_sock
    except BaseException:
        try:
            tls_sock.close()
        except OSError:
            pass
        raise
