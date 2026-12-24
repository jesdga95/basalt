"""Pure-stdlib ECDSA P-256 self-signed certificate generation for TLS test fixtures (no production dependencies)."""
from __future__ import annotations

import base64
import secrets
from datetime import datetime, timedelta, timezone

_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
_G = (0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
      0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5)

_OID_EC_PUBLIC_KEY = "1.2.840.10045.2.1"
_OID_PRIME256V1 = "1.2.840.10045.3.1.7"
_OID_ECDSA_SHA256 = "1.2.840.10045.4.3.2"
_OID_COMMON_NAME = "2.5.4.3"
_OID_SUBJECT_KEY_ID = "2.5.29.14"
_OID_BASIC_CONSTRAINTS = "2.5.29.19"
_OID_KEY_USAGE = "2.5.29.15"
_OID_SUBJECT_ALT_NAME = "2.5.29.17"
_OID_EXTENDED_KEY_USAGE = "2.5.29.37"
_OID_SERVER_AUTH = "1.3.6.1.5.5.7.3.1"


def _der(tag: int, body: bytes) -> bytes:
    size = len(body)
    if size < 0x80:
        return bytes((tag, size)) + body
    length = size.to_bytes((size.bit_length() + 7) // 8, "big")
    return bytes((tag, 0x80 | len(length))) + length + body


def _der_seq(*parts: bytes) -> bytes:
    return _der(0x30, b"".join(parts))


def _der_set(*parts: bytes) -> bytes:
    return _der(0x31, b"".join(parts))


def _der_int(value: int) -> bytes:
    return _der(0x02, value.to_bytes((value.bit_length() + 8) // 8 or 1, "big"))


def _der_bool() -> bytes:
    return _der(0x01, b"\xff")


def _der_octets(value: bytes) -> bytes:
    return _der(0x04, value)


def _der_bit_string(value: bytes) -> bytes:
    return _der(0x03, b"\x00" + value)


def _der_oid(dotted: str) -> bytes:
    parts = [int(part) for part in dotted.split(".")]
    body = bytearray((40 * parts[0] + parts[1],))
    for part in parts[2:]:
        chunk = bytearray((part & 0x7F,))
        while part >= 128:
            part >>= 7
            chunk.append(0x80 | (part & 0x7F))
        body += chunk[::-1]
    return _der(0x06, bytes(body))


def _pem(label: str, der: bytes) -> bytes:
    body = base64.b64encode(der)
    lines = b"\n".join(body[i:i + 64] for i in range(0, len(body), 64))
    return f"-----BEGIN {label}-----\n".encode("ascii") + lines + f"\n-----END {label}-----\n".encode("ascii")


def _jacobian_double(p):
    x1, y1, z1 = p
    if z1 == 0 or y1 == 0:
        return (0, 1, 0)
    yy = y1 * y1 % _P
    zz = z1 * z1 % _P
    s = 4 * x1 * yy % _P
    m = 3 * (x1 - zz) % _P * (x1 + zz) % _P
    x3 = (m * m - 2 * s) % _P
    y3 = (m * (s - x3) - 8 * yy * yy) % _P
    z3 = 2 * y1 * z1 % _P
    return (x3, y3, z3)


def _jacobian_add(p, q):
    x1, y1, z1 = p
    x2, y2, z2 = q
    if z1 == 0:
        return q
    if z2 == 0:
        return p
    u1 = x1 * z2 % _P * z2 % _P
    u2 = x2 * z1 % _P * z1 % _P
    s1 = y1 * z2 % _P * z2 % _P * z2 % _P
    s2 = y2 * z1 % _P * z1 % _P * z1 % _P
    h = (u2 - u1) % _P
    r = (s2 - s1) % _P
    if h == 0:
        return _jacobian_double(p) if r == 0 else (0, 1, 0)
    hh = h * h % _P
    x3 = (r * r - 2 * u1 * hh - hh * h) % _P
    y3 = (r * (u1 * hh - x3) - s1 * hh * h) % _P
    z3 = z1 * z2 * h % _P
    return (x3, y3, z3)


def _jacobian_mul(k: int):
    result = (0, 1, 0)
    for bit in bin(k)[2:]:
        result = _jacobian_double(result)
        if bit == "1":
            result = _jacobian_add(result, (*_G, 1))
    return result


def _jacobian_to_affine(point):
    x, y, z = point
    zi = pow(z, -1, _P)
    zi2 = zi * zi % _P
    return x * zi2 % _P, y * zi2 % _P * zi % _P


def _ecdsa_sign(d: int, digest: bytes):
    z = int.from_bytes(digest, "big")
    while True:
        k = secrets.randbelow(_N - 1) + 1
        rx, _ry = _jacobian_to_affine(_jacobian_mul(k))
        r = rx % _N
        if r == 0:
            continue
        s = pow(k, -1, _N) * (z + r * d) % _N
        if s != 0:
            return r, s


def _ec_public_point(d: int) -> bytes:
    x, y = _jacobian_to_affine(_jacobian_mul(d))
    return b"\x04" + x.to_bytes(32, "big") + y.to_bytes(32, "big")


def _pkcs8_private_key(d: int, point: bytes) -> bytes:
    sec1 = _der_seq(_der_int(1), _der_octets(d.to_bytes(32, "big")), _der(0xA0, _der_oid(_OID_PRIME256V1)),
                    _der(0xA1, _der_bit_string(point)))
    algorithm = _der_seq(_der_oid(_OID_EC_PUBLIC_KEY), _der_oid(_OID_PRIME256V1))
    return _der_seq(_der_int(0), algorithm, _der_octets(sec1))


def _subject_alt_name(dns_names, ip_addrs) -> bytes:
    import ipaddress
    names = b"".join(_der(0x82, n.encode("ascii")) for n in dns_names)
    names += b"".join(_der(0x87, ipaddress.ip_address(ip).packed) for ip in ip_addrs)
    return _der_seq(names)


def generate_self_signed_cert(dns_names=("localhost",), ip_addrs=("127.0.0.1", "::1")) -> tuple[bytes, bytes]:
    import hashlib
    dns = list(dns_names)
    ips = list(ip_addrs)
    d = secrets.randbelow(_N - 1) + 1
    point = _ec_public_point(d)
    now = datetime.now(timezone.utc)
    subject = _der_seq(_der_set(_der_seq(_der_oid(_OID_COMMON_NAME), _der(0x13, b"Basalt Test"))))
    tbs = _der_seq(
        _der(0xA0, _der_int(2)),
        _der_int(secrets.randbits(127) | (1 << 64)),
        _der_seq(_der_oid(_OID_ECDSA_SHA256)),
        subject,
        _der_seq(_der(0x17, (now - timedelta(hours=1)).strftime("%y%m%d%H%M%SZ").encode()),
                 _der(0x17, (now + timedelta(days=365)).strftime("%y%m%d%H%M%SZ").encode())),
        subject,
        _der_seq(_der_seq(_der_oid(_OID_EC_PUBLIC_KEY), _der_oid(_OID_PRIME256V1)), _der_bit_string(point)),
        _der(0xA3, _der_seq(
            _der_seq(_der_oid(_OID_BASIC_CONSTRAINTS), _der_bool(), _der_octets(b"\x30\x00")),
            _der_seq(_der_oid(_OID_KEY_USAGE), _der_bool(), _der_octets(b"\x03\x02\x05\xa0")),
            _der_seq(_der_oid(_OID_EXTENDED_KEY_USAGE), _der_octets(_der_seq(_der_oid(_OID_SERVER_AUTH)))),
            _der_seq(_der_oid(_OID_SUBJECT_KEY_ID), _der_octets(_der_octets(hashlib.sha1(point).digest()))),
            _der_seq(_der_oid(_OID_SUBJECT_ALT_NAME), _der_octets(_subject_alt_name(dns, ips))),
        )),
    )
    r, s = _ecdsa_sign(d, hashlib.sha256(tbs).digest())
    cert = _der_seq(tbs, _der_seq(_der_oid(_OID_ECDSA_SHA256)), _der_bit_string(_der_seq(_der_int(r), _der_int(s))))
    return _pem("CERTIFICATE", cert), _pem("PRIVATE KEY", _pkcs8_private_key(d, point))
