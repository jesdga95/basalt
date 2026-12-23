"""Server TLS: the P-256 certificate generator, the --tls modes, the auto cert cache, and the handshake."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import os
import socket
import ssl
import sys
import tempfile
import threading
import time
import types
import unittest
import warnings
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve import tls  # noqa: E402
from serve.tls import (TLS_HANDSHAKE_S, TlsConfig, auto_san_targets, check_tls_settings,  # noqa: E402
                       ensure_auto_cert, generate_self_signed_cert, handshake_server_socket,
                       load_tls_context, resolve_tls, tls_cache_dir, tls_mode)

# -- small DER readers used by the encoding tests

def _tlv(data: bytes, off: int = 0):
    """One DER TLV at off: (tag, content, offset after)."""
    tag = data[off]
    length = data[off + 1]
    off += 2
    if length & 0x80:
        n = length & 0x7F
        length = int.from_bytes(data[off:off + n], "big")
        off += n
    return tag, data[off:off + length], off + length


def _children(content: bytes):
    out, off = [], 0
    while off < len(content):
        tag, child, off = _tlv(content, off)
        out.append((tag, child))
    return out


def _oid_text(data: bytes) -> str:
    parts = [str(data[0] // 40), str(data[0] % 40)]
    value = 0
    for byte in data[1:]:
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            parts.append(str(value))
            value = 0
    return ".".join(parts)


def _pem_der(pem: bytes) -> bytes:
    body = "".join(line for line in pem.decode().splitlines() if line.strip() and not line.startswith("-----"))
    return base64.b64decode(body)


def cert_fields(cert_pem: bytes):
    """(whole tbs TLV, whole sigalg TLV, sig DER, tbs children) of a PEM certificate."""
    _, cert, _ = _tlv(_pem_der(cert_pem))
    _, tbs, after_tbs = _tlv(cert)
    _, sig_alg, after_sig_alg = _tlv(cert, after_tbs)
    sig_tag, sig_bits, _ = _tlv(cert, after_sig_alg)
    assert sig_tag == 0x03 and sig_bits[0] == 0
    return cert[:after_tbs], cert[after_tbs:after_sig_alg], sig_bits[1:], _children(tbs)


def parse_extensions(fields):
    """[(oid, critical, extnValue)] from the tbs children, the [3] block last."""
    assert fields[7][0] == 0xA3
    _, exts_seq, _ = _tlv(fields[7][1])
    out = []
    for _, ext in _children(exts_seq):
        parts = _children(ext)
        critical = any(tag == 0x01 for tag, _ in parts[1:])
        value = next(content for tag, content in parts[1:] if tag == 0x04)
        out.append((_oid_text(parts[0][1]), critical, value))
    return out


def parse_name(name_der: bytes):
    """The single RDN of a Name's content as (oid, value tag, value bytes)."""
    rdns = _children(name_der)                              # the RDNSequence content: RDN SETs
    assert len(rdns) == 1
    atvs = _children(rdns[0][1])                            # the SET content: attribute SEQUENCES
    assert len(atvs) == 1
    parts = _children(atvs[0][1])                           # the SEQUENCE content: OID and value
    return _oid_text(parts[0][1]), parts[1][0], parts[1][1]


def parse_san(value: bytes):
    """(dns names, packed ips) from a SAN extnValue."""
    _, seq, _ = _tlv(value)
    dns, ips = [], []
    for tag, content in _children(seq):
        if tag == 0x82:
            dns.append(content.decode("ascii"))
        elif tag == 0x87:
            ips.append(content)
    return dns, ips


def parse_time(tag: int, content: bytes) -> datetime:
    text = content.decode("ascii")
    assert text.endswith("Z")
    if tag == 0x17:                                    # UTCTime: two-digit year
        assert len(text) == 13
        return datetime.strptime("20" + text, "%Y%m%d%H%M%SZ")
    assert tag == 0x18 and len(text) == 15              # GeneralizedTime: four-digit year
    return datetime.strptime(text, "%Y%m%d%H%M%SZ")


def spki_parts(spki_content: bytes):
    """(algorithm OIDs, public key X||Y) from a SubjectPublicKeyInfo's content."""
    children = _children(spki_content)
    alg_oids = [_oid_text(content) for _, content in _children(children[0][1])]
    pub = children[1][1]
    assert pub[0] == 0 and pub[1] == 0x04 and len(pub) == 66
    return alg_oids, pub[2:]


def parse_pkcs8(key_pem: bytes):
    """(version, algorithm OIDs, sec1 version, scalar, curve OID, public key X||Y) from a PKCS#8 PEM key."""
    _, pki, _ = _tlv(_pem_der(key_pem))
    children = _children(pki)
    version = int.from_bytes(children[0][1], "big")
    alg_oids = [_oid_text(content) for _, content in _children(children[1][1])]
    _, sec1, _ = _tlv(children[2][1])
    sec1_children = _children(sec1)
    sec1_version = int.from_bytes(sec1_children[0][1], "big")
    scalar = int.from_bytes(sec1_children[1][1], "big")
    assert sec1_children[2][0] == 0xA0 and sec1_children[3][0] == 0xA1
    curve_oid = _oid_text(_tlv(sec1_children[2][1])[1])
    pub_bits = _tlv(sec1_children[3][1])[1]
    assert pub_bits[0] == 0 and pub_bits[1] == 0x04 and len(pub_bits) == 66
    return version, alg_oids, sec1_version, scalar, curve_oid, pub_bits[2:]


def ecdsa_verify(pub_xy, message: bytes, sig_der: bytes) -> bool:
    """Verify an ECDSA signature by the verification equation, with the module's own curve arithmetic."""
    _, seq, _ = _tlv(sig_der)
    _, r_der, rest = _tlv(seq)
    _, s_der, _ = _tlv(seq, rest)
    r, s = int.from_bytes(r_der, "big"), int.from_bytes(s_der, "big")
    if not (1 <= r < tls._EC_N and 1 <= s < tls._EC_N):
        return False
    z = int.from_bytes(hashlib.sha256(message).digest(), "big")
    w = pow(s, -1, tls._EC_N)
    point = tls._ec_add(tls._ec_mul(z * w % tls._EC_N, tls._EC_G), tls._ec_mul(r * w % tls._EC_N, pub_xy))
    return point is not None and tls._ec_affine(point)[0] % tls._EC_N == r


def write_pair(directory: Path, dns=("localhost",), ips=("127.0.0.1", "::1"), valid_days=365):
    cert, key = generate_self_signed_cert(dns, ips, valid_days=valid_days)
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


class CurveTest(unittest.TestCase):
    def test_generator_on_curve(self):
        self.assertTrue(tls._ec_on_curve(tls._EC_G + (1,)))
        x, y = tls._EC_GX, tls._EC_GY
        self.assertEqual(y * y % tls._EC_P, (x * x % tls._EC_P * x + tls._EC_A * x + tls._EC_B) % tls._EC_P)

    def test_infinity_handling(self):
        gj = tls._EC_G + (1,)
        self.assertIsNone(tls._ec_double(None))
        self.assertEqual(tls._ec_add(None, gj), gj)
        self.assertEqual(tls._ec_add(gj, None), gj)
        self.assertIsNone(tls._ec_mul(0, tls._EC_G))
        self.assertIsNone(tls._ec_mul(tls._EC_N, tls._EC_G))

    def test_negation_and_order(self):
        gj = tls._EC_G + (1,)
        neg_g = (tls._EC_GX, (-tls._EC_GY) % tls._EC_P, 1)
        self.assertIsNone(tls._ec_add(gj, neg_g))
        self.assertIsNone(tls._ec_add(tls._ec_mul(tls._EC_N - 1, tls._EC_G), tls._ec_mul(1, tls._EC_G)))

    def test_multiples_stay_on_the_curve(self):
        gj = tls._EC_G + (1,)
        self.assertEqual(tls._ec_affine(tls._ec_double(gj)), tls._ec_affine(tls._ec_add(gj, gj)))
        for k in (2, 3, 5, 12345, tls._EC_N - 1):
            self.assertTrue(tls._ec_on_curve(tls._ec_mul(k, tls._EC_G)), k)

    def test_ecdsa_sign_and_verify(self):
        d = 987654321
        sig = tls._ecdsa_sign(d, b"the quick brown fox")
        _, seq, _ = _tlv(sig)
        _, r_der, rest = _tlv(seq)
        _, s_der, _ = _tlv(seq, rest)
        r, s = int.from_bytes(r_der, "big"), int.from_bytes(s_der, "big")
        self.assertTrue(1 <= r < tls._EC_N)
        self.assertTrue(1 <= s <= tls._EC_N // 2)               # low-S
        pub = tls._ec_affine(tls._ec_mul(d, tls._EC_G))
        self.assertTrue(ecdsa_verify(pub, b"the quick brown fox", sig))
        self.assertFalse(ecdsa_verify(pub, b"another message", sig))
        self.assertFalse(ecdsa_verify(tls._ec_affine(tls._ec_mul(d + 1, tls._EC_G)),
                                      b"the quick brown fox", sig))


class CertEncodingTest(unittest.TestCase):
    def test_pem_structure(self):
        cert, key = generate_self_signed_cert()
        lines = cert.decode().splitlines()
        self.assertEqual(lines[0], "-----BEGIN CERTIFICATE-----")
        self.assertEqual(lines[-1], "-----END CERTIFICATE-----")
        self.assertTrue(all(len(line) <= 64 for line in lines[1:-1]))
        base64.b64decode("".join(lines[1:-1]), validate=True)
        self.assertTrue(key.startswith(b"-----BEGIN PRIVATE KEY-----\n"))
        self.assertTrue(key.endswith(b"-----END PRIVATE KEY-----\n"))

    def test_version_serial_and_names(self):
        tbs, sig_alg, sig, fields = cert_fields(generate_self_signed_cert()[0])
        self.assertEqual(fields[0][0], 0xA0)                                # [0] EXPLICIT version
        self.assertEqual(int.from_bytes(_tlv(fields[0][1])[1], "big"), 2)   # v3
        serial = int.from_bytes(fields[1][1], "big")
        self.assertGreater(serial, 0)
        self.assertEqual((serial >> 64) & 1, 1)
        self.assertLess(serial, 1 << 127)
        self.assertEqual(fields[1][1][0] & 0x80, 0)                         # a positive INTEGER
        for index in (3, 5):                                                # issuer and subject
            self.assertEqual(parse_name(fields[index][1]), ("2.5.4.3", 0x0C, b"Basalt Local"))
        self.assertEqual(len(_children(fields[2][1])), 1)                   # no parameters
        self.assertEqual(_oid_text(_tlv(fields[2][1])[1]), "1.2.840.10045.4.3.2")
        self.assertEqual(sig_alg, tls._der(0x30, fields[2][1]))             # the same AlgorithmIdentifier
        self.assertEqual(_oid_text(_tlv(_tlv(sig_alg)[1])[1]), "1.2.840.10045.4.3.2")

    def test_validity_times(self):
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        _, _, _, fields = cert_fields(generate_self_signed_cert(valid_days=365)[0])
        not_before, not_after = _children(fields[4][1])
        self.assertEqual(not_before[0], 0x17)                               # UTCTime this decade
        self.assertEqual(not_after[0], 0x17)
        start, end = parse_time(*not_before), parse_time(*not_after)
        self.assertAlmostEqual((now - start).total_seconds(), 3600, delta=120)
        self.assertAlmostEqual((end - now).total_seconds(), 365 * 86400, delta=120)
        _, _, _, fields = cert_fields(generate_self_signed_cert(valid_days=365 * 30)[0])
        not_before, not_after = _children(fields[4][1])
        self.assertEqual(not_before[0], 0x17)
        self.assertEqual(not_after[0], 0x18)                                # GeneralizedTime past 2050
        self.assertGreaterEqual(parse_time(*not_after).year, 2050)

    def test_basic_constraints_key_usage_eku(self):
        exts = {oid: (critical, value) for oid, critical, value in parse_extensions(
            cert_fields(generate_self_signed_cert()[0])[3])}
        self.assertTrue(exts["2.5.29.19"][0])                               # BasicConstraints critical
        self.assertEqual(exts["2.5.29.19"][1], b"\x30\x00")                 # CA:FALSE, empty sequence
        self.assertTrue(exts["2.5.29.15"][0])                               # KeyUsage critical
        ku_tag, ku, _ = _tlv(exts["2.5.29.15"][1])
        self.assertEqual((ku_tag, ku[0]), (0x03, 7))                        # one byte, seven bits unused
        self.assertEqual(ku[1], 0x80)                                       # digitalSignature only
        self.assertFalse(exts["2.5.29.37"][0])                              # ExtendedKeyUsage not critical
        _, eku_seq, _ = _tlv(exts["2.5.29.37"][1])
        self.assertEqual([_oid_text(content) for _, content in _children(eku_seq)], ["1.3.6.1.5.5.7.3.1"])

    def test_subject_key_identifier(self):
        cert = generate_self_signed_cert()[0]
        fields = cert_fields(cert)[3]
        _, pub = spki_parts(fields[6][1])
        exts = {oid: (critical, value) for oid, critical, value in parse_extensions(fields)}
        self.assertFalse(exts["2.5.29.14"][0])
        outer_tag, outer, _ = _tlv(exts["2.5.29.14"][1])
        self.assertEqual(outer_tag, 0x04)                                   # the value is an OCTET STRING...
        self.assertEqual(outer, hashlib.sha1(b"\x04" + pub).digest())       # ...of the uncompressed point

    def test_subject_alt_name(self):
        cert = generate_self_signed_cert(("localhost", "*.example.com", "example.com.", "SUB.Example.com"),
                                         ("127.0.0.1", "::1", "fe80::1%eth0", "fe80::1"))[0]
        exts = {oid: (critical, value) for oid, critical, value in parse_extensions(cert_fields(cert)[3])}
        self.assertFalse(exts["2.5.29.17"][0])
        dns, ips = parse_san(exts["2.5.29.17"][1])
        self.assertEqual(dns, ["localhost", "*.example.com", "example.com", "SUB.Example.com"])
        self.assertEqual(ips, [b"\x7f\x00\x00\x01", b"\x00" * 15 + b"\x01",
                               b"\xfe\x80" + b"\x00" * 13 + b"\x01"])       # %zone stripped, deduplicated

    def test_invalid_names_rejected(self):
        for bad in ("bad_host", "a..b", "*.a.*.b", "*", "*x.com", "", ".example.com", "exa mple.com",
                    "a.*", "**", "-bad.example.com", "bad-.example.com", "*.localhost", "a" * 64 + ".com"):
            with self.assertRaises(ValueError, msg=bad):
                generate_self_signed_cert((bad,))
        for bad in ("999.1.1.1", "not-an-ip", "12345::"):
            with self.assertRaises(ValueError, msg=bad):
                generate_self_signed_cert(("localhost",), (bad,))
        with self.assertRaises(ValueError):
            generate_self_signed_cert((), ())

    def test_signature_and_pkcs8_key(self):
        cert, key = generate_self_signed_cert(("localhost",), ("127.0.0.1",))
        tbs, _, sig, fields = cert_fields(cert)
        alg_oids, pub = spki_parts(fields[6][1])
        self.assertEqual(alg_oids, ["1.2.840.10045.2.1", "1.2.840.10045.3.1.7"])
        x, y = int.from_bytes(pub[:32], "big"), int.from_bytes(pub[32:], "big")
        self.assertTrue(ecdsa_verify((x, y), tbs, sig))                     # the certificate's own signature
        version, key_algs, sec1_version, scalar, curve_oid, key_pub = parse_pkcs8(key)
        self.assertEqual((version, sec1_version, curve_oid), (0, 1, "1.2.840.10045.3.1.7"))
        self.assertEqual(key_algs, ["1.2.840.10045.2.1", "1.2.840.10045.3.1.7"])
        self.assertEqual(key_pub, pub)                                      # the key matches the certificate
        self.assertTrue(1 <= scalar < tls._EC_N)
        self.assertEqual(tls._ec_affine(tls._ec_mul(scalar, tls._EC_G)), (x, y))

    def test_generations_are_unique(self):
        cert_a, key_a = generate_self_signed_cert()
        cert_b, key_b = generate_self_signed_cert()
        self.assertNotEqual(cert_fields(cert_a)[3][1][1], cert_fields(cert_b)[3][1][1])   # serials
        self.assertNotEqual(parse_pkcs8(key_a)[3], parse_pkcs8(key_b)[3])                # scalars
        self.assertNotEqual(cert_a, cert_b)


class AutoSanTargetsTest(unittest.TestCase):
    def test_defaults(self):
        with mock.patch.object(socket, "gethostname", return_value="TestPc"), \
                mock.patch.object(tls, "lan_addresses", return_value=[]):
            dns, ips = auto_san_targets(extra_ips=())
        self.assertEqual(dns, ("localhost", "testpc", "testpc.local"))
        self.assertEqual(ips, ("127.0.0.1", "::1"))

    def test_wildcard_and_invalid_hosts_ignored(self):
        with mock.patch.object(socket, "gethostname", return_value="testpc"), \
                mock.patch.object(tls, "lan_addresses", return_value=[]):
            dns, ips = auto_san_targets(host="0.0.0.0", web_host="::", extra_ips=())
            self.assertNotIn("0.0.0.0", dns + ips)
            self.assertNotIn("::", dns + ips)
            dns, _ = auto_san_targets(host="bad_host", extra_ips=())
            self.assertNotIn("bad_host", dns)

    def test_host_and_web_host(self):
        with mock.patch.object(socket, "gethostname", return_value="testpc"), \
                mock.patch.object(tls, "lan_addresses", return_value=[]):
            dns, ips = auto_san_targets(host="example.com:8443", web_host="[::1]:9", extra_ips=("10.0.0.5",))
        self.assertIn("example.com", dns)
        self.assertIn("::1", ips)                                           # bracketed IPv6, deduplicated
        self.assertIn("10.0.0.5", ips)

    def test_allowed_hosts(self):
        with mock.patch.object(socket, "gethostname", return_value="testpc"), \
                mock.patch.object(tls, "lan_addresses", return_value=[]):
            dns, ips = auto_san_targets(allowed_hosts=["*", ".example.com", "chat.test.dev", "10.0.0.9",
                                                       ".localhost"], extra_ips=())
        self.assertNotIn("*", dns)
        self.assertIn("example.com", dns)
        self.assertIn("*.example.com", dns)
        self.assertIn("chat.test.dev", dns)
        self.assertIn("10.0.0.9", ips)
        _, ips = auto_san_targets(allowed_hosts=[".1.2.3.4"], extra_ips=())
        self.assertIn("1.2.3.4", ips)

    def test_lan_addresses_and_dedupe(self):
        with mock.patch.object(socket, "gethostname", return_value="testpc"), \
                mock.patch.object(tls, "lan_addresses", return_value=["192.168.1.7"]) as lan:
            dns, ips = auto_san_targets(host="localhost", extra_ips=("127.0.0.1", "::1", "fe80::1%eth0", "fe80::1"))
        lan.assert_not_called()
        self.assertEqual(dns.count("localhost"), 1)
        self.assertEqual(ips.count("127.0.0.1"), 1)
        self.assertNotIn("fe80::1%eth0", ips)
        self.assertIn("fe80::1", ips)
        with mock.patch.object(socket, "gethostname", return_value="testpc"), \
                mock.patch.object(tls, "lan_addresses", return_value=["192.168.1.7"]):
            self.assertIn("192.168.1.7", auto_san_targets()[1])

    def test_deterministic_order(self):
        with mock.patch.object(socket, "gethostname", return_value="testpc"), \
                mock.patch.object(tls, "lan_addresses", return_value=[]):
            first = auto_san_targets(host="a.test", web_host="b.test", allowed_hosts=["c.test"], extra_ips=())
            second = auto_san_targets(host="a.test", web_host="b.test", allowed_hosts=["c.test"], extra_ips=())
        self.assertEqual(first, second)
        self.assertEqual(first[0], ("localhost", "testpc", "testpc.local", "a.test", "b.test", "c.test"))


class EnsureAutoCertTest(unittest.TestCase):
    def test_fresh_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "nested" / "tls"
            cert_path, key_path = ensure_auto_cert(cdir, ("localhost",), ("127.0.0.1",))
            self.assertEqual(cert_path, cdir / "cert.pem")
            self.assertEqual(key_path, cdir / "key.pem")
            self.assertEqual(sorted(p.name for p in cdir.iterdir()), ["cert.pem", "key.pem"])
            load_tls_context(cert_path, key_path)                           # the pair loads
            info = ssl._ssl._test_decode_cert(str(cert_path))
            self.assertIn(("DNS", "localhost"), info["subjectAltName"])

    def test_reuse_when_it_fits_and_is_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "tls"
            cert_path, _ = ensure_auto_cert(cdir, ("localhost", "example.com."), ("127.0.0.1", "::1"))
            before = cert_path.read_bytes()
            again, key_path = ensure_auto_cert(cdir, ("LOCALHOST.", "example.com."), ("127.0.0.1",))
            self.assertEqual(again, cert_path)
            self.assertEqual(again.read_bytes(), before)                    # reused, not rewritten
            self.assertTrue(key_path.exists())

    def test_regenerates_when_a_san_is_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "tls"
            cert_path, _ = ensure_auto_cert(cdir, ("localhost",), ("127.0.0.1",))
            before = cert_path.read_bytes()
            again, _ = ensure_auto_cert(cdir, ("localhost", "extra.test"), ("127.0.0.1",))
            self.assertNotEqual(again.read_bytes(), before)
            info = ssl._ssl._test_decode_cert(str(again))
            self.assertIn(("DNS", "extra.test"), info["subjectAltName"])
            self.assertIn(("DNS", "localhost"), info["subjectAltName"])

    def test_regenerates_near_expiry(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "tls"
            cdir.mkdir()
            old_cert, old_key = generate_self_signed_cert(("localhost",), ("127.0.0.1",), valid_days=0)
            (cdir / "cert.pem").write_bytes(old_cert)
            (cdir / "key.pem").write_bytes(old_key)
            cert_path, _ = ensure_auto_cert(cdir, ("localhost",), ("127.0.0.1",))
            self.assertNotEqual(cert_path.read_bytes(), old_cert)

    def test_regenerates_when_broken(self):
        for broken in ("cert", "key", "mismatch"):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(broken=broken):
                cdir = Path(tmp) / "tls"
                cdir.mkdir()
                cert_path, key_path = write_pair(cdir)
                _, other_key = generate_self_signed_cert(("localhost",), ("127.0.0.1",))
                if broken == "cert":
                    cert_path.write_bytes(b"garbage not a certificate")
                elif broken == "key":
                    key_path.write_bytes(b"garbage not a key")
                else:
                    key_path.write_bytes(other_key)
                before = cert_path.read_bytes()
                new_cert, _ = ensure_auto_cert(cdir, ("localhost",), ("127.0.0.1",))
                self.assertNotEqual(new_cert.read_bytes(), before)

    def test_invalid_names_raise_without_touching_the_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "tls"
            with self.assertRaises(ValueError):
                ensure_auto_cert(cdir, ("bad_host",), ("127.0.0.1",))
            self.assertFalse(cdir.exists())

    def test_unwritable_cache_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "blocker"
            blocker.write_text("not a directory")
            with self.assertRaisesRegex(ValueError, r"--tls auto: cannot write to"):
                ensure_auto_cert(blocker, ("localhost",), ("127.0.0.1",))

    def test_tls_cache_dir(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(tls, "cache_root", return_value=Path(tmp)):
            self.assertEqual(tls_cache_dir(), Path(tmp) / "tls")
        self.assertEqual(tls_cache_dir(Path("rel")), Path("rel") / "tls")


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
            config = load_tls_context(cert_path, key_path, auto=True)
            self.assertIsInstance(config, TlsConfig)
            self.assertEqual((config.cert_path, config.key_path), (cert_path, key_path))
            self.assertTrue(config.auto)
            self.assertEqual(config.fingerprint, hashlib.sha256(_pem_der(cert_path.read_bytes())).hexdigest())
            self.assertEqual(config.context.minimum_version, ssl.TLSVersion.TLSv1_2)
            with self.assertRaises(AttributeError):
                config.auto = False                                         # frozen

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
            chain_path.write_bytes(cert_b + cert_a)                         # the leaf is second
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
                self.assertLess(time.monotonic() - started, 5.0)            # no prompt, no hang

    def test_trusted_certificate_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d)
            der = _pem_der(cert_path.read_bytes())
            # OpenSSL TRUSTED CERTIFICATE blocks append an X509_AUX sequence after the X.509 certificate DER
            body = base64.b64encode(der + b"\x30\x03\x02\x01\x01").decode()
            trusted_path = d / "trusted.pem"
            trusted_path.write_text(f"-----BEGIN TRUSTED CERTIFICATE-----\n{body}\n"
                                    f"  -----END TRUSTED CERTIFICATE-----\n")
            plain = load_tls_context(cert_path, key_path)
            self.assertEqual(tls._leaf_fingerprint(trusted_path), plain.fingerprint)
            self.assertEqual(plain.fingerprint, hashlib.sha256(der).hexdigest())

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
        self.assertEqual(tls_mode("auto", None, None), "auto")
        self.assertEqual(tls_mode("auto", "", ""), "auto")
        self.assertEqual(tls_mode("on", "c", "k"), "on")
        self.assertEqual(tls_mode(None, "c", "k"), "on")

    def test_mode_errors(self):
        cases = (
            (("auto", "c", None), "not both"),
            (("auto", None, "k"), "not both"),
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


class DoctorAndResolveTest(unittest.TestCase):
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

    def test_check_auto_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cdir = d / "nested" / "tls"
            result = check_tls_settings(types.SimpleNamespace(tls="auto"), cache_dir=cdir)
            self.assertEqual(result, ("tls", f"tls: auto ({cdir})"))
            self.assertFalse(cdir.exists())                                 # the doctor created nothing
            self.assertEqual(list(d.iterdir()), [])

    def test_check_auto_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "tls"
            ensure_auto_cert(cdir, ("localhost",), ("127.0.0.1",))
            self.assertEqual(check_tls_settings(types.SimpleNamespace(tls="auto"), cache_dir=cdir),
                             ("tls", f"tls: auto ({cdir})"))

    def test_check_auto_directory_in_the_way(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "tls"
            cdir.mkdir()
            (cdir / "cert.pem").mkdir()
            with self.assertRaisesRegex(ValueError, r"--tls auto: .* is a directory"):
                check_tls_settings(types.SimpleNamespace(tls="auto"), cache_dir=cdir)
            (cdir / "cert.pem").rmdir()
            (cdir / "key.pem").mkdir()
            with self.assertRaisesRegex(ValueError, r"--tls auto: .* is a directory"):
                check_tls_settings(types.SimpleNamespace(tls="auto"), cache_dir=cdir)

    def test_check_auto_not_writable(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "tls"
            with mock.patch.object(tls.os, "access", return_value=False):
                with self.assertRaisesRegex(ValueError, "--tls auto: cannot write to"):
                    check_tls_settings(types.SimpleNamespace(tls="auto"), cache_dir=cdir)

    def test_check_auto_default_dir(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(tls, "cache_root", return_value=Path(tmp) / "root"):
            self.assertEqual(check_tls_settings(types.SimpleNamespace(tls="auto")),
                             ("tls", f"tls: auto ({Path(tmp) / 'root' / 'tls'})"))

    def test_resolve_off_and_on(self):
        self.assertIsNone(resolve_tls(types.SimpleNamespace(tls="off")))
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cert_path, key_path = write_pair(d)
            config = resolve_tls(types.SimpleNamespace(tls="on", tls_cert=str(cert_path), tls_key=str(key_path)))
            self.assertIsInstance(config, TlsConfig)
            self.assertFalse(config.auto)
            self.assertEqual(config.cert_path, cert_path)

    def test_resolve_auto(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(socket, "gethostname", return_value="resolvepc"), \
                mock.patch.object(tls, "lan_addresses", return_value=[]):
            d = Path(tmp)
            cdir = d / "tls"
            config = resolve_tls(types.SimpleNamespace(tls="auto", host="chat.test.dev"),
                                 web_host="web.test.dev", allowed_hosts=[".api.dev"], cache_dir=cdir)
            self.assertTrue(config.auto)
            self.assertEqual(config.cert_path, cdir / "cert.pem")
            info = ssl._ssl._test_decode_cert(str(config.cert_path))
            dns = {name.lower() for kind, name in info["subjectAltName"] if kind == "DNS"}
            ips = {tls._clean_ip(name) for kind, name in info["subjectAltName"]
                   if kind in ("IP", "IP Address")}
            self.assertLessEqual({"localhost", "resolvepc", "resolvepc.local", "chat.test.dev", "web.test.dev",
                                  "api.dev", "*.api.dev"}, dns)
            self.assertLessEqual({"127.0.0.1", "::1"}, ips)

    def test_resolve_auto_conflicts_with_explicit_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = types.SimpleNamespace(tls="auto", tls_cert="c", host="127.0.0.1")
            with self.assertRaises(ValueError):
                resolve_tls(args, cache_dir=Path(tmp) / "tls")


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
                self.assertEqual(raw.fileno(), -1)                          # the wrapped socket was closed
                client.settimeout(2)
                self.assertEqual(client.recv(10), b"")                      # the peer sees the connection end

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
