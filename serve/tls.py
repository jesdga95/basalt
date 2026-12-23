"""Server TLS: the --tls on/off/auto modes, a self-signed certificate built from the stdlib alone, and a handshake
with a deadline."""
from __future__ import annotations

import base64
import errno
import hashlib
import ipaddress
import os
import re
import secrets
import selectors
import socket
import ssl
import tempfile
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from serve.engine.modelfile import cache_root
from serve.security import host_name, is_ip, lan_addresses

TLS_HANDSHAKE_S = 10.0

# P-256 (secp256r1 / prime256v1) curve parameters
_EC_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_EC_A = -3 % _EC_P
_EC_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
_EC_GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
_EC_GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5
_EC_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_EC_G = (_EC_GX, _EC_GY)

_EC_PUBKEY_OID = "1.2.840.10045.2.1"         # id-ecPublicKey
_P256_OID = "1.2.840.10045.3.1.7"            # prime256v1
_ECDSA_SHA256_OID = "1.2.840.10045.4.3.2"    # ecdsa-with-SHA256
_CN_OID = "2.5.4.3"
_OID_BASIC_CONSTRAINTS = "2.5.29.19"
_OID_KEY_USAGE = "2.5.29.15"
_OID_EXT_KEY_USAGE = "2.5.29.37"
_OID_SUBJECT_KEY_ID = "2.5.29.14"
_OID_SUBJECT_ALT_NAME = "2.5.29.17"
_OID_SERVER_AUTH = "1.3.6.1.5.5.7.3.1"

_DNS_LABEL_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_CERT_PEM_RE = re.compile(r"-----BEGIN (?:TRUSTED )?CERTIFICATE-----.*?-----END (?:TRUSTED )?CERTIFICATE-----",
                          re.DOTALL)
_CERT_BEGIN_RE = re.compile(r"-----BEGIN (?:TRUSTED )?CERTIFICATE-----")

_SUBJECT_CN = "Basalt Local"
_MIN_REUSE_LEFT_S = 7 * 86400


@dataclass(frozen=True)
class TlsConfig:
    """A loaded server TLS context with the files it came from."""

    context: ssl.SSLContext
    cert_path: Path
    key_path: Path
    auto: bool
    fingerprint: str


# -- curve arithmetic: Jacobian coordinates, None is the point at infinity

def _ec_double(point):
    if point is None:
        return None
    x, y, z = point
    if y == 0:
        return None                                  # a point of order two doubles to infinity
    yy = y * y % _EC_P
    m = (3 * x * x + _EC_A * z * z * z * z) % _EC_P  # 3x^2 + a*z^4, the affine slope numerator
    x3 = (m * m - 8 * x * yy) % _EC_P
    y3 = (m * (4 * x * yy - x3) - 8 * yy * yy) % _EC_P
    return (x3, y3, 2 * y * z % _EC_P)


def _ec_add(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    z1sq, z2sq = z1 * z1 % _EC_P, z2 * z2 % _EC_P
    u1, u2 = x1 * z2sq % _EC_P, x2 * z1sq % _EC_P
    s1, s2 = y1 * z2sq % _EC_P * z2 % _EC_P, y2 * z1sq % _EC_P * z1 % _EC_P
    if u1 == u2:
        return None if s1 != s2 else _ec_double(p1)  # P + (-P), or P + P
    h = (u2 - u1) % _EC_P
    r = (s2 - s1) % _EC_P
    h2 = h * h % _EC_P
    h3 = h2 * h % _EC_P
    x3 = (r * r - h3 - 2 * u1 * h2) % _EC_P
    y3 = (r * (u1 * h2 - x3) - s1 * h3) % _EC_P
    return (x3, y3, z1 * z2 * h % _EC_P)


def _ec_mul(k: int, point):
    """k * point for an affine point; k = 0 gives the point at infinity."""
    result, addend = None, (point[0], point[1], 1)
    k %= _EC_N
    while k:
        if k & 1:
            result = _ec_add(result, addend)
        addend = _ec_double(addend)
        k >>= 1
    return result


def _ec_affine(point):
    if point is None:
        return None
    x, y, z = point
    zinv = pow(z, -1, _EC_P)
    return (x * zinv % _EC_P * zinv % _EC_P, y * zinv % _EC_P * zinv % _EC_P * zinv % _EC_P)


def _ec_on_curve(point) -> bool:
    if point is None:
        return True                                  # the point at infinity lies on the projective curve
    x, y, z = point
    return y * y % _EC_P == (x * x % _EC_P * x + _EC_A * x * z ** 4 + _EC_B * z ** 6) % _EC_P


def _ecdsa_sign(d: int, message: bytes) -> bytes:
    """An ECDSA P-256 SHA-256 signature of message as a DER SEQUENCE of two INTEGERs, s kept in the low half."""
    z = int.from_bytes(hashlib.sha256(message).digest(), "big")
    while True:
        k = secrets.randbelow(_EC_N - 1) + 1
        point = _ec_affine(_ec_mul(k, _EC_G))
        r = point[0] % _EC_N
        if r == 0:
            continue
        s = pow(k, -1, _EC_N) * (z + r * d) % _EC_N
        if s == 0:
            continue
        return _der_seq(_der_int(r), _der_int(_EC_N - s if s > _EC_N // 2 else s))


# -- DER and PEM encoding

def _der_len(length: int) -> bytes:
    if length < 0x80:
        return bytes((length,))
    body = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes((0x80 | len(body),)) + body


def _der(tag: int, content: bytes) -> bytes:
    return bytes((tag,)) + _der_len(len(content)) + content


def _der_seq(*parts: bytes) -> bytes:
    return _der(0x30, b"".join(parts))


def _der_set(*parts: bytes) -> bytes:
    return _der(0x31, b"".join(parts))


def _der_int(value: int) -> bytes:
    """A DER INTEGER from a non-negative int: minimal bytes, a leading 0x00 when the high bit is set."""
    if value == 0:
        return _der(0x02, b"\x00")
    nbytes = (value.bit_length() + 7) // 8
    if value.bit_length() % 8 == 0:
        nbytes += 1
    return _der(0x02, value.to_bytes(nbytes, "big"))


def _der_bool() -> bytes:
    return _der(0x01, b"\xff")


def _der_oid(oid: str) -> bytes:
    first, *rest = (int(part) for part in oid.split("."))
    body = bytearray((first * 40 + rest[0],))
    for value in rest[1:]:
        chunk = [value & 0x7F]
        value >>= 7
        while value:
            chunk.append((value & 0x7F) | 0x80)
            value >>= 7
        body.extend(reversed(chunk))
    return _der(0x06, bytes(body))


def _der_octets(content: bytes) -> bytes:
    return _der(0x04, content)


def _der_bit_string(content: bytes, unused_bits: int = 0) -> bytes:
    return _der(0x03, bytes((unused_bits,)) + content)


def _der_explicit(tag_number: int, content: bytes) -> bytes:
    return _der(0xA0 | tag_number, content)


def _der_time(when: datetime) -> bytes:
    """UTCTime before 2050, GeneralizedTime from 2050 on, both UTC."""
    stamp = f"{when:%Y%m%d%H%M%S}Z"
    return _der(0x18, stamp.encode()) if when.year >= 2050 else _der(0x17, stamp[2:].encode())


def _der_name() -> bytes:
    cn = _der_seq(_der_oid(_CN_OID), _der(0x0C, _SUBJECT_CN.encode("ascii")))
    return _der_seq(_der_set(cn))


def _der_ec_algorithm() -> bytes:
    return _der_seq(_der_oid(_EC_PUBKEY_OID), _der_oid(_P256_OID))


def _pem(label: str, der: bytes) -> bytes:
    body = base64.b64encode(der).decode("ascii")
    lines = [body[i:i + 64] for i in range(0, len(body), 64)]
    return (f"-----BEGIN {label}-----\n" + "\n".join(lines) + f"\n-----END {label}-----\n").encode("ascii")


# -- names and addresses for the SubjectAltName

def _dns_labels(value) -> list[str]:
    """The labels of a DNS name: trailing dots stripped, RFC 1035 labels, at most one leading '*' over 2+ labels."""
    name = str(value).strip().rstrip(".")
    labels = name.split(".")
    rest = labels[1:] if labels[:1] == ["*"] else labels
    if not name or len(name) > 253 or "*" in rest or not all(_DNS_LABEL_RE.fullmatch(label) for label in rest) \
            or (labels[:1] == ["*"] and len(labels) < 3):
        raise ValueError(f"invalid DNS name: {value!r}")
    return labels


def _clean_ip(value) -> str | None:
    """The canonical text of an IP literal with any IPv6 %zone suffix dropped, or None when it is not one."""
    try:
        return str(ipaddress.ip_address(str(value).strip().split("%", 1)[0]))
    except ValueError:
        return None


def _ip_octets(value) -> bytes:
    ip = _clean_ip(value)
    if ip is None:
        raise ValueError(f"invalid IP address: {value!r}")
    return ipaddress.ip_address(ip).packed


def _der_san(dns_names: Iterable[str], ip_addrs: Iterable[str]) -> bytes:
    entries, seen_dns, seen_ips = [], set(), set()
    for name in dns_names:
        joined = ".".join(_dns_labels(name))
        if joined.lower() not in seen_dns:
            seen_dns.add(joined.lower())
            entries.append(_der(0x82, joined.encode("ascii")))
    for ip in ip_addrs:
        octets = _ip_octets(ip)
        if octets not in seen_ips:
            seen_ips.add(octets)
            entries.append(_der(0x87, octets))
    if not entries:
        raise ValueError("SubjectAltName needs at least one DNS name or IP address")
    return _der_seq(*entries)


def _extensions(point: bytes, dns_names: Iterable[str], ip_addrs: Iterable[str]) -> bytes:
    return _der_seq(
        _der_seq(_der_oid(_OID_BASIC_CONSTRAINTS), _der_bool(), _der_octets(b"\x30\x00")),  # CA:FALSE, empty sequence
        _der_seq(_der_oid(_OID_KEY_USAGE), _der_bool(), _der_octets(_der_bit_string(b"\x80", 7))),
        _der_seq(_der_oid(_OID_EXT_KEY_USAGE), _der_octets(_der_seq(_der_oid(_OID_SERVER_AUTH)))),
        # extnValue holds the DER of the value type; SubjectKeyIdentifier is itself an OCTET STRING
        _der_seq(_der_oid(_OID_SUBJECT_KEY_ID), _der_octets(_der_octets(hashlib.sha1(point).digest()))),
        _der_seq(_der_oid(_OID_SUBJECT_ALT_NAME), _der_octets(_der_san(dns_names, ip_addrs))),
    )


def generate_self_signed_cert(dns_names: Iterable[str] = ("localhost",), ip_addrs: Iterable[str] = ("127.0.0.1", "::1"),
                              *, valid_days: int = 365) -> tuple[bytes, bytes]:
    """A fresh self-signed ECDSA P-256 certificate and its PKCS#8 private key as PEM bytes: (cert, key)."""
    d = secrets.randbelow(_EC_N - 1) + 1
    point = _ec_affine(_ec_mul(d, _EC_G))
    point_bytes = b"\x04" + point[0].to_bytes(32, "big") + point[1].to_bytes(32, "big")
    now = datetime.now(timezone.utc)
    serial = secrets.randbits(127) | (1 << 64)
    tbs = _der_seq(
        _der_explicit(0, _der_int(2)),
        _der_int(serial),
        _der_seq(_der_oid(_ECDSA_SHA256_OID)),
        _der_name(),
        _der_seq(_der_time(now - timedelta(hours=1)), _der_time(now + timedelta(days=valid_days))),
        _der_name(),
        _der_seq(_der_ec_algorithm(), _der_bit_string(point_bytes)),
        _der_explicit(3, _extensions(point_bytes, dns_names, ip_addrs)),
    )
    signature = _ecdsa_sign(d, tbs)
    cert = _der_seq(tbs, _der_seq(_der_oid(_ECDSA_SHA256_OID)), _der_bit_string(signature))
    key = _der_seq(_der_int(0), _der_ec_algorithm(),
                   _der_octets(_der_seq(_der_int(1), _der_octets(d.to_bytes(32, "big")),
                                        _der_explicit(0, _der_oid(_P256_OID)),
                                        _der_explicit(1, _der_bit_string(point_bytes)))))
    return _pem("CERTIFICATE", cert), _pem("PRIVATE KEY", key)


# -- the --tls modes

def tls_cache_dir(root: Path | None = None) -> Path:
    """The directory an auto certificate lives in."""
    return (root if root is not None else cache_root()) / "tls"


def auto_san_targets(host: str = "127.0.0.1", web_host: str | None = None, allowed_hosts: Iterable[str] = (),
                     extra_ips: Iterable[str] | None = None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The DNS names and IP addresses a --tls auto certificate should cover for this server."""
    dns: list[str] = []
    ips: list[str] = []
    seen_dns: set[str] = set()
    seen_ips: set[bytes] = set()

    def add_dns(name):
        try:
            labels = _dns_labels(name)
        except ValueError:
            return
        name = ".".join(labels).lower()
        if name not in seen_dns:
            seen_dns.add(name)
            dns.append(name)

    def add_ip(ip):
        octets = None if ip is None else _clean_ip(ip)
        if octets is None:
            return
        packed = ipaddress.ip_address(octets).packed
        if packed not in seen_ips:
            seen_ips.add(packed)
            ips.append(octets)

    add_dns("localhost")
    add_ip("127.0.0.1")
    add_ip("::1")
    try:
        pc = socket.gethostname().lower()
    except OSError:
        pc = ""
    if pc:
        add_dns(pc)
        add_dns(pc + ".local")
    for value in (host, web_host):
        name = host_name(value or "")
        if not name or name in ("0.0.0.0", "::"):
            continue
        add_ip(name) if is_ip(name) else add_dns(name)
    for entry in allowed_hosts:
        entry = str(entry).strip()
        if not entry or entry == "*":
            continue
        if entry.startswith("."):
            base = entry[1:]
            if is_ip(base):
                add_ip(base)
            elif "." in base:
                add_dns(base)
                add_dns("*." + base)
            else:
                add_dns(base)
        else:
            name = host_name(entry)
            if not name:
                continue
            add_ip(name) if is_ip(name) else add_dns(name)
    for ip in lan_addresses() if extra_ips is None else extra_ips:
        add_ip(ip)
    return tuple(dns), tuple(ips)


def _stage_temp(path: Path, data: bytes, mode: int) -> str:
    """Write data to a temp file beside path with mode set, returning its path for os.replace."""
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, mode)
        return tmp
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _auto_cert_usable(cert_path: Path, key_path: Path, dns_names: Iterable[str], ip_addrs: Iterable[str]) -> bool:
    """True when the cached pair loads, covers every requested name and address, and lives more than a week."""
    try:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path), password=lambda: "")
        info = ssl._ssl._test_decode_cert(str(cert_path))
        want_dns = {".".join(_dns_labels(name)).lower() for name in dns_names}
    except Exception:
        return False
    want_ips = {clean for clean in (_clean_ip(ip) for ip in ip_addrs) if clean}
    have_dns, have_ips = set(), set()
    for kind, name in info.get("subjectAltName", ()):
        if kind == "DNS":
            have_dns.add(name.lower())
        elif kind in ("IP", "IP Address"):                     # the decoded kind differs across Pythons
            clean = _clean_ip(name)
            if clean:
                have_ips.add(clean)
    if not want_dns <= have_dns or not want_ips <= have_ips:
        return False
    try:
        return ssl.cert_time_to_seconds(info["notAfter"]) - time.time() > _MIN_REUSE_LEFT_S
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def ensure_auto_cert(cache_dir: Path, dns_names: Iterable[str], ip_addrs: Iterable[str]) -> tuple[Path, Path]:
    """The cert.pem/key.pem pair for this server in cache_dir: reused when it still fits and is fresh, else rewritten."""
    cache_dir = Path(cache_dir)
    cert_path, key_path = cache_dir / "cert.pem", cache_dir / "key.pem"
    if cert_path.exists() and key_path.exists() and _auto_cert_usable(cert_path, key_path, dns_names, ip_addrs):
        return cert_path, key_path
    cert_pem, key_pem = generate_self_signed_cert(dns_names, ip_addrs)
    tmp_key = tmp_cert = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for path in (cert_path, key_path):
            if path.is_dir():
                raise IsADirectoryError(str(path))
        try:
            os.chmod(cache_dir, 0o700)
        except OSError:
            pass                                       # best effort; the key file mode matters more
        tmp_key = _stage_temp(key_path, key_pem, 0o600)
        tmp_cert = _stage_temp(cert_path, cert_pem, 0o644)
        os.replace(tmp_key, key_path)
        tmp_key = None
        os.replace(tmp_cert, cert_path)
        tmp_cert = None
    except OSError as e:
        raise ValueError(f"--tls auto: cannot write to {cache_dir}: {e}") from None
    finally:
        for tmp in (tmp_key, tmp_cert):
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
    return cert_path, key_path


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
    return hashlib.sha256(_first_der_element(base64.b64decode(body))).hexdigest()


def _pem_block_count(path: Path) -> int:
    try:
        return len(_CERT_BEGIN_RE.findall(path.read_text(encoding="utf-8", errors="replace")))
    except OSError:
        return 0


class _ServerSSLSocket(ssl.SSLSocket):
    """Server TLS socket whose post-body writes, close_notify probe and shutdown share a lock around _sslobj."""

    @classmethod
    def _create(cls, *args, **kwargs):
        self = super()._create(*args, **kwargs)
        self._io_lock = threading.Lock()
        return self

    def shutdown(self, how: int) -> None:
        with self._io_lock:
            super().shutdown(how)

    def _real_close(self) -> None:
        with self._io_lock:
            super()._real_close()

    def send(self, data, flags: int = 0) -> int:
        if flags != 0:
            raise ValueError(f"non-zero flags not allowed in calls to send() on {self.__class__}")
        timeout = None
        deadline = None
        first = True
        while True:
            with self._io_lock:
                sslobj = self._sslobj
                if sslobj is None:
                    raise OSError(errno.EBADF, "Bad file descriptor")
                prev = self.gettimeout()
                if first:
                    first = False
                    timeout = prev
                    if timeout is not None and timeout > 0:
                        deadline = time.monotonic() + timeout
                self.setblocking(False)
                try:
                    return sslobj.write(data)
                except ssl.SSLWantReadError:
                    want = selectors.EVENT_READ
                except ssl.SSLWantWriteError:
                    want = selectors.EVENT_WRITE
                finally:
                    try:
                        self.settimeout(prev)
                    except OSError:
                        pass
            if timeout == 0.0:
                raise (ssl.SSLWantReadError if want == selectors.EVENT_READ else ssl.SSLWantWriteError)()
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                raise TimeoutError("timed out")
            with selectors.DefaultSelector() as sel:
                sel.register(self, want)
                if not sel.select(left):
                    raise TimeoutError("timed out")

    def peer_closed(self) -> bool:
        """True when unread TLS bytes on an already-read HTTP/1.0 connection decode to close_notify or a TLS error."""
        with self._io_lock:
            sslobj = self._sslobj
            if sslobj is None:
                return True
            prev = self.gettimeout()
            try:
                self.setblocking(False)
            except OSError:
                return True
            try:
                return sslobj.read(64) == b""
            except (ssl.SSLWantReadError, ssl.SSLWantWriteError):
                return False
            except (ssl.SSLError, OSError):
                return True
            finally:
                try:
                    self.settimeout(prev)
                except OSError:
                    pass

    def close_notify(self, timeout_s: float = 0.05) -> None:
        """Send the server's TLS close_notify alert without waiting for the peer's reply."""
        deadline = time.monotonic() + timeout_s
        while True:
            with self._io_lock:
                sslobj = self._sslobj
                if sslobj is None:
                    return
                prev = self.gettimeout()
                try:
                    self.setblocking(False)
                except OSError:
                    return
                try:
                    sslobj.shutdown()
                    return
                except ssl.SSLWantReadError:
                    return
                except ssl.SSLWantWriteError:
                    pass
                except (ssl.SSLError, OSError):
                    return
                finally:
                    try:
                        self.settimeout(prev)
                    except OSError:
                        pass
            left = deadline - time.monotonic()
            if left <= 0:
                return
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(self, selectors.EVENT_WRITE)
                    if not sel.select(left):
                        return
            except OSError:
                return


def load_tls_context(cert_path: str | Path, key_path: str | Path, *, auto: bool = False) -> TlsConfig:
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
    return TlsConfig(context=context, cert_path=cert_path, key_path=key_path, auto=auto,
                     fingerprint=_leaf_fingerprint(cert_path))


def tls_mode(tls: str | None, tls_cert: str | None, tls_key: str | None) -> str:
    """The mode the --tls flags ask for: "off", "auto" or "on"."""
    if tls == "off" or not (tls or tls_cert or tls_key):
        return "off"
    if tls == "auto":
        if tls_cert or tls_key:
            raise ValueError("give --tls auto or --tls-cert and --tls-key, not both")
        return "auto"
    if tls == "on" or tls_cert or tls_key:
        if not tls_cert and not tls_key:
            raise ValueError("--tls on needs --tls-cert FILE and --tls-key FILE (or use --tls auto)")
        if tls_key and not tls_cert:
            raise ValueError("--tls-key needs --tls-cert FILE")
        if tls_cert and not tls_key:
            raise ValueError("--tls-cert needs --tls-key FILE")
        return "on"
    raise ValueError(f"--tls: unknown mode {tls!r}")


def check_tls_settings(a, *, cache_dir: Path | None = None) -> tuple[str, str] | None:
    """Read-only check of the TLS flags for basalt doctor: what the server would use, or why it cannot."""
    mode = tls_mode(getattr(a, "tls", None), getattr(a, "tls_cert", ""), getattr(a, "tls_key", ""))
    if mode == "off":
        return None
    if mode == "on":
        load_tls_context(a.tls_cert, a.tls_key)
        return ("tls", f"tls: {a.tls_cert}")
    cdir = Path(cache_dir) if cache_dir is not None else tls_cache_dir()
    ancestor = cdir
    while not ancestor.exists():
        if ancestor.is_symlink():
            raise ValueError(f"--tls auto: cannot write to {cdir}")
        parent = ancestor.parent
        if parent == ancestor:
            break
        ancestor = parent
    if not (ancestor.is_dir() and os.access(ancestor, os.W_OK)):
        raise ValueError(f"--tls auto: cannot write to {cdir}")
    for name in ("cert.pem", "key.pem"):
        if (cdir / name).is_dir():
            raise ValueError(f"--tls auto: {cdir / name} is a directory")
    return ("tls", f"tls: auto ({cdir})")


def resolve_tls(a, *, web_host: str | None = None, allowed_hosts: Iterable[str] = (),
                cache_dir: Path | None = None) -> TlsConfig | None:
    """The TLS context the server should serve with, or None when --tls is off."""
    mode = tls_mode(getattr(a, "tls", None), getattr(a, "tls_cert", ""), getattr(a, "tls_key", ""))
    if mode == "off":
        return None
    if mode == "on":
        return load_tls_context(a.tls_cert, a.tls_key)
    dns, ips = auto_san_targets(getattr(a, "host", "127.0.0.1"), web_host, allowed_hosts)
    cert_path, key_path = ensure_auto_cert(cache_dir or tls_cache_dir(), dns, ips)
    return load_tls_context(cert_path, key_path, auto=True)


def handshake_server_socket(ctx: ssl.SSLContext, sock: socket.socket, timeout_s: float = TLS_HANDSHAKE_S) -> ssl.SSLSocket:
    """Wrap sock in ctx and run the handshake with a deadline; the socket is closed when any step fails."""
    tls_sock = ctx.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
    deadline = time.monotonic() + timeout_s
    try:
        tls_sock.setblocking(False)
        with selectors.DefaultSelector() as sel:
            while True:
                try:
                    tls_sock.do_handshake()
                    break
                except ssl.SSLWantReadError:
                    want = selectors.EVENT_READ
                except ssl.SSLWantWriteError:
                    want = selectors.EVENT_WRITE
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"TLS handshake timed out after {timeout_s:g} s")
                sel.register(tls_sock, want)
                sel.select(left)
                sel.unregister(tls_sock)
        tls_sock.setblocking(True)
        return tls_sock
    except BaseException:
        try:
            tls_sock.close()
        except OSError:
            pass
        raise
