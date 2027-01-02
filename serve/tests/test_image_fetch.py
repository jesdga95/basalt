"""Image sources fetched from the web: allowed hosts, rebinding, pinned TLS, redirects, allowed directories, local bounds and data URLs."""
from __future__ import annotations

import base64
import contextlib
import http.client
import http.server
import os
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine import image_source  # noqa: E402
from serve.engine.image_source import ImageRefused, is_public_address, load_image, parse_url_host
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402
from serve.tests.test_image_sources import ROOT, PNG, DATA, LOCAL, POLICY, posix_only, RecordingVision, Web, remote  # noqa: E402


REAL_GETADDRINFO = socket.getaddrinfo


def resolver(*answers):
    """A stand-in for getaddrinfo for names under .example: each call gives the next answer list, or raises it."""
    calls = []

    def fake(host, port, *a, **kw):
        if not str(host).lower().endswith(".example"):
            return REAL_GETADDRINFO(host, port, *a, **kw)
        calls.append(host)
        if answers and isinstance(answers[0], Exception):
            raise answers[0]
        ips = answers[min(len(calls) - 1, len(answers) - 1)]
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]
    fake.calls = calls
    return fake


class AllowedHosts(unittest.TestCase):
    def test_public_addresses(self):
        for ip in ("8.8.8.8", "93.184.216.34", "2606:4700:4700::1111", "2606:4700::1"):
            self.assertTrue(is_public_address(ip), ip)
        for ip in ("127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "100.127.255.255",
                   "224.0.0.1", "239.255.255.250", "0.0.0.0", "240.0.0.1", "255.255.255.255", "192.0.2.1", "198.18.0.1",
                   "::1", "::", "fe80::1", "fe80::1%eth0", "fc00::1", "fd00:ec2::254", "ff02::1", "2001:db8::1",
                   "::ffff:127.0.0.1", "::ffff:10.0.0.1", "::ffff:169.254.169.254", "::ffff:8.8.8.8", "::7f00:1", "::808:808",
                   "fec0::1", "fec0:ffff::1", "feff::1", "2002:808:808::", "3fff::1", "3fff:fff::1", "2001:1::1", "2001:3::1",
                   "2001:4:112::1", "2001:20::1", "2001:0:4136:e378:8000:63bf:3fff:fdd2", "2620:4f:8000::1", "100::1",
                   "5f00::1", "64:ff9b:1::1", "192.31.196.1", "192.52.193.1", "192.175.48.1", "192.88.99.1",
                   "198.51.100.1", "203.0.113.1", "2606:4700::1%eth0",
                   "64:ff9b::808:808", "64:ff9b::a9fe:a9fe", "64:ff9b::7f00:1", "2002:7f00:1::", "2002:a9fe:a9fe::", "not an ip", ""):
            self.assertFalse(is_public_address(ip), ip)

    def test_entries(self):
        self.assertEqual(parse_url_host("Images.Example"), ("images.example", None))
        self.assertEqual(parse_url_host("images.example:8443"), ("images.example", 8443))
        self.assertEqual(parse_url_host("10.0.0.5:81"), ("10.0.0.5", 81))
        self.assertEqual(parse_url_host("[2001:DB8::1]:81"), ("2001:db8::1", 81))
        for bad in ("", "*", "*.example.com", ".example.com", "https://a.example", "a.example/x", "a.example:http",
                    "a.example:0", "a.example:70000", "::1", "[::1", "[nope]", "a b", "user@a.example"):
            with self.assertRaises(ValueError, msg=bad):
                parse_url_host(bad)

    def refused_before_any_lookup(self, url, hosts):
        with mock.patch.object(image_source.socket, "getaddrinfo", side_effect=AssertionError("looked up")), \
                mock.patch.object(image_source, "_connect", side_effect=AssertionError("connected")):
            with self.assertRaisesRegex(ImageRefused, POLICY) as cm:
                load_image(url, remote(hosts))
        self.assertIn("--image-url-host", str(cm.exception))

    def test_nothing_allowed(self):
        for url in ("http://169.254.169.254/latest/meta-data/", "http://[fd00:ec2::254]/", "http://127.0.0.1:8080/",
                    "https://images.example/a.png"):
            self.refused_before_any_lookup(url, ())

    def test_exactly_that_host(self):
        for url in ("http://images.example.evil.test/", "http://evil.test/images.example", "http://sub.images.example/",
                    "http://images.example./", "http://images.example:8080/", "https://images.example:8443/",
                    "http://images.example@evil.test/", "http://evil.test#@images.example/",
                    "http://evil.test?@images.example/", "http://images.example:80@evil.test/",
                    "http://user:pw@images.example/", "http://evil.test\\@images.example/",
                    "http://images.example\\.evil.test/", "http://images.exam\tple/", "http://images.example\r\nX: y/",
                    "http://images.example/ x", "http://[::ffff:127.0.0.1]/", "http://2130706433/", "http://0x7f.1/",
                    "http://127.1/", "http://0177.0.0.1/", "http://images.example:99999/", "http://\u0456mages.example/"):
            with self.subTest(url=url):
                self.refused_before_any_lookup(url, ("images.example",))

    def test_a_bare_entry_means_the_default_ports(self):
        with Web() as web:
            self.refused_before_any_lookup(web.url("/a.png"), ("127.0.0.1",))

    def test_a_literal_entry_is_taken_as_written(self):
        with Web() as web:
            self.assertEqual(load_image(web.url("/a.png"), remote((f"127.0.0.1:{web.port}",))), PNG)
            self.refused_before_any_lookup(f"http://[::ffff:127.0.0.1]:{web.port}/a.png", (f"127.0.0.1:{web.port}",))

    def test_more_url_spellings(self):
        for url in ("http://@images.example/", "http://:@images.example/", "http:///images.example/", "http://",
                    "http:// images.example/", "http://images.example%2f.evil.test/", "http://images%2eexample/",
                    "http://[images.example]/", "http://[::1", "http://images.example:80:80/",
                    "http://images.example:-1/", "http://images.example:0x50/", "http://%69mages.example/"):
            with self.subTest(url=url):
                self.refused_before_any_lookup(url, ("images.example",))

    def test_other_schemes_stay_out(self):
        for source in ("ftp://images.example/a.png", "gopher://images.example/", "dict://images.example/",
                       "ldap://images.example/", "jar:file:///etc/passwd!/a", "HTTPS+x://images.example/"):
            for allowed in (remote(("images.example",)), LOCAL):
                with self.subTest(source=source), \
                        mock.patch.object(image_source.socket, "getaddrinfo", side_effect=AssertionError("looked up")):
                    with self.assertRaises(ValueError):
                        load_image(source, allowed)

    def test_case_of_the_host_does_not_matter(self):
        with Web() as web, mock.patch.object(image_source.socket, "getaddrinfo", resolver(["93.184.216.34"])), \
                mock.patch.object(image_source, "_connect", side_effect=lambda ip, port, t: socket.create_connection(
                    ("127.0.0.1", web.port), t)):
            self.assertEqual(load_image(web.url("/a.png", "IMAGES.example"),
                                        remote((f"images.example:{web.port}",))), PNG)

    def test_a_name_with_a_private_answer(self):
        for answer in (["127.0.0.1"], ["10.0.0.1"], ["169.254.169.254"], ["100.64.0.1"], ["224.0.0.1"], ["::1"],
                       ["::ffff:127.0.0.1"], ["fe80::1%eth0"], ["64:ff9b::a9fe:a9fe"], ["93.184.216.34", "10.0.0.1"], []):
            with self.subTest(answer=answer), mock.patch.object(image_source.socket, "getaddrinfo", resolver(answer)), \
                    mock.patch.object(image_source, "_connect", side_effect=AssertionError("connected")):
                with self.assertRaises(ImageRefused) as cm:
                    load_image("http://images.example/a.png", remote(("images.example",)))
                self.assertIn(POLICY, str(cm.exception))
                self.assertIn("non-public", str(cm.exception))
                for leak in answer:                    # neither the answer nor the log, which /api/logs serves
                    self.assertNotIn(leak, str(cm.exception))
                    self.assertNotIn(leak, cm.exception.log_line)

    def test_localhost_named_as_a_host_is_not_enough(self):
        with Web() as web, self.assertRaisesRegex(ImageRefused, "non-public"):
            load_image(web.url("/a.png", "localhost"), remote((f"localhost:{web.port}",)))


class Rebinding(unittest.TestCase):
    """A name answering public at the check and private at the fetch."""

    def test_the_connection_goes_to_the_first_answer(self):
        seen = []
        with Web() as web:
            def connect(ip, port, timeout):
                seen.append(ip)
                return socket.create_connection(("127.0.0.1", web.port), timeout)
            fake = resolver(["93.184.216.34"], ["127.0.0.1"], ["169.254.169.254"])
            with mock.patch.object(image_source.socket, "getaddrinfo", fake), \
                    mock.patch.object(image_source, "_connect", connect):
                data = load_image(f"http://images.example:{web.port}/a.png", remote((f"images.example:{web.port}",)))
        self.assertEqual(data, PNG)
        self.assertEqual(fake.calls, ["images.example"])         # resolved once
        self.assertEqual(seen, ["93.184.216.34"])                # the checked address
        # the original host, not the address, on the wire
        self.assertEqual(web.requests, [("/a.png", f"images.example:{web.port}", "local-server")])

    def test_real_sockets_reach_only_the_checked_address(self):
        if sys.platform == "darwin":
            self.skipTest("only 127.0.0.1 is configured here")
        with Web("127.0.0.3") as checked:
            fake = resolver(["127.0.0.3"], ["127.0.0.1"])
            with mock.patch.object(image_source.socket, "getaddrinfo", fake), \
                    mock.patch.object(image_source, "is_public_address", return_value=True):
                data = load_image(f"http://images.example:{checked.port}/a.png",
                                  remote((f"images.example:{checked.port}",)))
        self.assertEqual(data, PNG)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(checked.requests[0][1], f"images.example:{checked.port}")

    def test_the_connect_is_bounded_across_all_addresses(self):
        given = []

        def slow(ip, port, timeout):
            given.append(timeout)
            time.sleep(0.15)
            raise TimeoutError("no answer")
        addresses = [f"93.184.216.{n}" for n in range(1, 50)]
        with mock.patch.object(image_source.socket, "getaddrinfo", resolver(addresses)), \
                mock.patch.object(image_source, "_connect", slow), mock.patch.object(image_source, "IMAGE_READ_S", 0.4):
            t0 = time.monotonic()
            with self.assertRaises(ImageRefused):
                load_image("http://images.example/a.png", remote(("images.example",)))
            waited = time.monotonic() - t0
            time.sleep(0.5)
        self.assertLess(waited, 2)
        self.assertLessEqual(len(given), 4)                     # the budget ran out, not the list
        self.assertLess(given[-1], given[0])                    # each try gets what is left

    def test_a_dead_first_answer_moves_on_only_to_checked_ones(self):
        seen = []
        with Web() as web:
            def connect(ip, port, timeout):
                seen.append(ip)
                if ip == "2606:4700::1":
                    raise OSError("no route")
                return socket.create_connection(("127.0.0.1", web.port), timeout)
            with mock.patch.object(image_source.socket, "getaddrinfo", resolver(["2606:4700::1", "93.184.216.34"])), \
                    mock.patch.object(image_source, "_connect", connect):
                load_image(f"http://images.example:{web.port}/a.png", remote((f"images.example:{web.port}",)))
        self.assertEqual(seen, ["2606:4700::1", "93.184.216.34"])

    def test_proxy_settings_cannot_carry_a_remote_fetch(self):
        with Web() as web, mock.patch.dict(os.environ, {"http_proxy": "http://127.0.0.1:1", "HTTP_PROXY": "http://127.0.0.1:1"}):
            self.assertEqual(load_image(web.url("/a.png"), remote((f"127.0.0.1:{web.port}",))), PNG)


@unittest.skipUnless(shutil.which("openssl"), "needs the openssl command")
class PinnedTls(unittest.TestCase):
    """TLS over the checked address: the name sent and the certificate check stay on the original host."""

    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="image-tls-test-"))
        cls.addClassCleanup(shutil.rmtree, cls.dir, ignore_errors=True)
        for name in ("images.example", "other.example"):
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", f"/CN={name}",
                            "-addext", f"subjectAltName=DNS:{name}", "-keyout", cls.dir / f"{name}.key",
                            "-out", cls.dir / f"{name}.crt"], check=True, capture_output=True)

    def fetch(self, cert, trust=None):
        tls = (self.dir / f"{cert}.crt", self.dir / f"{cert}.key")
        seen = []
        with Web(tls=tls) as web:
            def connect(ip, port, timeout):
                seen.append(ip)
                return socket.create_connection(("127.0.0.1", web.port), timeout)
            context = ssl.create_default_context(cafile=self.dir / f"{trust or cert}.crt")
            with mock.patch.object(image_source.socket, "getaddrinfo", resolver(["93.184.216.34"], ["127.0.0.1"])), \
                    mock.patch.object(image_source, "_connect", connect), \
                    mock.patch.object(image_source, "_tls_context", return_value=context):
                data = load_image(f"https://images.example:{web.port}/a.png", remote((f"images.example:{web.port}",)))
            return data, web, seen

    def test_the_certificate_is_checked_against_the_original_host(self):
        data, web, seen = self.fetch("images.example")
        self.assertEqual(data, PNG)
        self.assertEqual(seen, ["93.184.216.34"])
        self.assertEqual(web.sni, ["images.example"])
        self.assertEqual(web.requests[0][1], f"images.example:{web.port}")

    def test_a_certificate_for_another_name_is_refused(self):
        with self.assertRaises(ImageRefused) as cm:
            self.fetch("other.example")
        self.assertEqual(str(cm.exception), "the image URL could not be fetched")
        self.assertIn("reason=", cm.exception.log_line)

    def test_an_untrusted_certificate_is_refused(self):
        with self.assertRaises(ImageRefused):
            self.fetch("images.example", trust="other.example")


class Redirects(unittest.TestCase):
    def test_every_3xx_from_a_real_handler_is_refused(self):
        with Web() as web:
            allowed = remote((f"127.0.0.1:{web.port}",))
            for code in (300, 301, 302, 303, 304, 305, 307, 308):
                with self.subTest(code=code), self.assertRaises(ImageRefused) as cm:
                    load_image(web.url(f"/code/{code}"), allowed)
                self.assertIn(POLICY, str(cm.exception))
                self.assertIn("redirect", str(cm.exception))
                self.assertIn("--image-url-host", str(cm.exception))
                self.assertNotIn("169.254", str(cm.exception))   # the target stays out of the answer
            # one request each: the Location was never followed
            self.assertEqual([p for p, _, _ in web.requests], [f"/code/{c}" for c in (300, 301, 302, 303, 304, 305, 307, 308)])

    def test_a_local_request_follows_a_redirect(self):
        with Web() as web:
            self.assertEqual(load_image(web.url("/redirect"), LOCAL), PNG)

    def test_a_redirect_is_not_a_way_to_a_file(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", "file:///etc/passwd")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        for allowed in (LOCAL, remote((f"127.0.0.1:{httpd.server_address[1]}",))):
            with self.assertRaises(ValueError):
                load_image(f"http://127.0.0.1:{httpd.server_address[1]}/", allowed)


@posix_only
class AllowedDirs(unittest.TestCase):
    def setUp(self):
        base = Path(tempfile.mkdtemp(prefix="image-dirs-test-"))
        self.addCleanup(shutil.rmtree, base, ignore_errors=True)
        self.base = base
        self.root, self.outside = base / "allowed", base / "outside"
        self.root.mkdir()
        self.outside.mkdir()
        (self.root / "a.png").write_bytes(PNG)
        (self.outside / "secret").write_bytes(b"TOP-SECRET")
        self.allowed = remote(dirs=(str(self.root),))

    def refused(self, source):
        with self.assertRaisesRegex(ImageRefused, POLICY) as cm:
            load_image(source, self.allowed)
        return str(cm.exception)

    def test_inside(self):
        f = self.root / "a.png"
        for source in (str(f), f.as_uri(), f"{self.root}/./a.png", f"{self.root}/sub/../a.png"):
            self.assertEqual(load_image(source, self.allowed), PNG, source)

    def test_a_symlink_inside_that_stays_inside(self):
        (self.root / "link.png").symlink_to(self.root / "a.png")
        (self.root / "d").mkdir()
        (self.root / "d" / "up.png").symlink_to("../a.png")
        self.assertEqual(load_image(str(self.root / "link.png"), self.allowed), PNG)
        self.assertEqual(load_image(str(self.root / "d" / "up.png"), self.allowed), PNG)

    def test_an_allowed_dir_reached_through_a_symlink(self):
        alias = self.base / "alias"
        alias.symlink_to(self.root)
        allowed = remote(dirs=(str(alias),))
        self.assertEqual(load_image(str(alias / "a.png"), allowed), PNG)
        self.assertEqual(load_image(str(self.root / "a.png"), allowed), PNG)

    def test_escapes_and_their_text_is_one(self):
        (self.root / "link").symlink_to(self.outside / "secret")
        (self.root / "dirlink").symlink_to(self.outside)
        (self.root / "dangling").symlink_to(self.base / "nothing")
        forms = [str(self.outside / "secret"), f"{self.root}/../outside/secret", f"{self.root}/link",
                 f"{self.root}/dirlink/secret", f"{self.root}/dangling", f"{self.root}/missing.png", str(self.root),
                 f"file://{self.outside}/secret", f"file://{self.root}/%2e%2e/outside/secret",
                 f"file://other-host{self.root}/a.png", "relative.png", "a.png", "../a.png", "//host/share/a.png",
                 f"{self.root}-sibling/a.png", f"{self.root}/a.png\x00.txt", "/etc/passwd", "/proc/self/environ",
                 "/does/not/exist", "\\\\host\\share\\a.png", "C:\\Windows\\win.ini"]
        (self.base / "allowed-sibling").mkdir()
        (self.base / "allowed-sibling" / "a.png").write_bytes(PNG)
        texts = {self.refused(source) for source in forms}
        self.assertEqual(len(texts), 1, texts)
        text = texts.pop()
        self.assertIn("--image-dir", text)
        for leak in (str(self.root), "secret", "exist", "TOP"):
            self.assertNotIn(leak, text)

    def test_no_directories_allowed(self):
        self.allowed = remote()
        with mock.patch.object(os, "open", side_effect=AssertionError("opened")), \
                mock.patch.object(os.path, "realpath", side_effect=AssertionError("resolved")):
            self.refused(str(self.root / "a.png"))

    def test_nothing_outside_is_opened(self):
        with mock.patch.object(os, "open", side_effect=AssertionError("opened")):
            self.refused("/etc/passwd")
            self.refused(f"{self.root}/../outside/secret")

    def test_any_alias_that_resolves_under_the_directory(self):
        alias = self.base / "alias"
        alias.symlink_to(self.root)
        (self.base / "via").mkdir()
        (self.base / "via" / "one.png").symlink_to(self.root / "a.png")
        for path in (alias / "a.png", self.base / "via" / "one.png", f"{self.outside}/../allowed/a.png"):
            self.assertEqual(load_image(str(path), self.allowed), PNG, path)

    def test_a_traverse_only_directory(self):
        if not hasattr(os, "O_PATH"):
            self.skipTest("needs O_PATH")
        locked = self.root / "locked"
        locked.mkdir()
        (locked / "a.png").write_bytes(PNG)
        locked.chmod(0o111)
        self.addCleanup(locked.chmod, 0o755)
        self.assertEqual(load_image(str(locked / "a.png"), self.allowed), PNG)
        locked.chmod(0o711)
        self.assertEqual(load_image(str(locked / "a.png"), self.allowed), PNG)
        self.root.chmod(0o111)                                  # the directory itself too
        self.addCleanup(self.root.chmod, 0o755)
        self.assertEqual(load_image(str(locked / "a.png"), self.allowed), PNG)

    def test_an_unreadable_file_inside_reads_like_a_missing_one(self):
        if os.geteuid() == 0:
            self.skipTest("root reads everything")
        f = self.root / "noperm.png"
        f.write_bytes(PNG)
        f.chmod(0)
        self.assertEqual(self.refused(str(f)), self.refused(str(self.root / "missing.png")))

    def test_inside_the_directory_a_readable_file_can_answer_differently(self):
        # the docs' exact claim: too large, or not an image, is told; the operator allowed this directory
        f = self.root / "big.png"
        with f.open("wb") as out:
            out.truncate(image_source.IMAGE_MAX_BYTES + 1)
        with self.assertRaises(ImageRefused) as cm:
            load_image(str(f), self.allowed)
        self.assertNotIn(POLICY, str(cm.exception))

    def test_non_regular_files_do_not_hang(self):
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        zero = self.root / "zero"
        zero.symlink_to("/dev/zero")
        t0 = time.monotonic()
        for source in (str(fifo), str(zero), str(self.root)):
            self.refused(source)
        self.assertLess(time.monotonic() - t0, 5)

    def test_a_swap_to_a_symlink_after_the_check(self):
        # the race: the path resolves clean, then a component becomes a symlink out of the directory
        (self.root / "d").mkdir()
        (self.root / "d" / "f.png").write_bytes(PNG)
        real_realpath = os.path.realpath

        def swapping(component):
            def fn(p, *a, **kw):
                out = real_realpath(p, *a, **kw)
                if str(p).startswith(str(self.root)):
                    victim = self.root / component
                    if victim.is_dir() and not victim.is_symlink():
                        shutil.rmtree(victim)
                    elif victim.exists():
                        victim.unlink()
                    victim.symlink_to(self.outside / "secret" if component.endswith("file.png") else self.outside)
                return out
            return fn
        (self.root / "file.png").write_bytes(PNG)
        with mock.patch.object(os.path, "realpath", swapping("file.png")):
            self.refused(str(self.root / "file.png"))
        (self.outside / "f.png").write_bytes(b"TOP-SECRET")
        with mock.patch.object(os.path, "realpath", swapping("d")):
            self.refused(str(self.root / "d" / "f.png"))

    def test_more_escape_spellings(self):
        forms = [f"file://{self.root}/%2e%2e%2foutside%2fsecret", f"file://{self.root}/%252e%252e/outside/secret",
                 f"{self.root}/" + "x" * 5000, f"{self.root}/" + "d/" * 3000 + "a.png", f"{self.root}/\ud800.png",
                 f"{self.root}/a.png/", f"{self.root}/a.png/.", f"{self.root}/a.png/..", f"{self.root}/link/",
                 f" {self.root}/a.png", f"file://localhost.evil{self.root}/a.png", f"file:{self.root}/../outside/secret",
                 "c://windows/win.ini", "file:", "file:/", "file://", "file:///"]
        (self.root / "link").symlink_to(self.outside)
        for source in forms:
            with self.subTest(source=source[:80]):
                try:
                    data = load_image(source, self.allowed)
                except ValueError as e:
                    self.assertIn(POLICY, str(e))
                    continue
                self.assertEqual(data, PNG)                      # inside: a spelling of the allowed file

    def test_the_fallback_open_without_dir_fds(self):
        # the portable path Windows takes
        with mock.patch.object(os, "supports_dir_fd", set()):
            self.assertEqual(load_image(str(self.root / "a.png"), self.allowed), PNG)
            (self.root / "file.png").write_bytes(PNG)
            real_realpath = os.path.realpath
            done = []

            def swapping(p, *a, **kw):
                out = real_realpath(p, *a, **kw)
                if str(p).endswith("file.png") and not done:
                    done.append(1)
                    (self.root / "file.png").unlink()
                    (self.root / "file.png").symlink_to(self.outside / "secret")
                return out
            with mock.patch.object(os.path, "realpath", swapping):
                self.refused(str(self.root / "file.png"))

    def test_oversize(self):
        f = self.root / "big.png"
        with mock.patch.object(image_source, "IMAGE_MAX_BYTES", len(PNG) - 1):
            with self.assertRaisesRegex(ValueError, "larger than"):
                load_image(str(self.root / "a.png"), self.allowed)
        with f.open("wb") as out:
            out.truncate(image_source.IMAGE_MAX_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "larger than"):
            load_image(str(f), self.allowed)

    def test_no_handle_is_left_open(self):
        (self.root / "d").mkdir()
        before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None
        if before is None:
            self.skipTest("needs /proc")
        for _ in range(20):
            with contextlib.suppress(ValueError):
                load_image(str(self.root / "d"), self.allowed)
            load_image(str(self.root / "a.png"), self.allowed)
        time.sleep(0.1)
        self.assertLessEqual(len(os.listdir("/proc/self/fd")), before + 2)


@posix_only
class LocalBounds(unittest.TestCase):
    """The size cap and the deadline hold for a local client too."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="image-bounds-test-"))
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)

    def test_special_files(self):
        fifo = self.d / "fifo"
        os.mkfifo(fifo)
        t0 = time.monotonic()
        for path in (fifo, "/dev/zero", "/dev/null", self.d):
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                load_image(str(path), LOCAL)
        self.assertLess(time.monotonic() - t0, 5)

    def test_a_file_swapped_for_a_fifo_at_the_open_does_not_hang(self):
        fifo = self.d / "fifo"
        os.mkfifo(fifo)
        regular = os.stat_result((0o100644,) + (0,) * 9)
        t0 = time.monotonic()
        with mock.patch.object(image_source.os, "stat", return_value=regular), \
                self.assertRaisesRegex(ValueError, "not a regular file"):
            load_image(str(fifo), LOCAL)
        self.assertLess(time.monotonic() - t0, 5)

    def test_oversize_file(self):
        f = self.d / "big.png"
        with f.open("wb") as out:
            out.truncate(image_source.IMAGE_MAX_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "larger than"):
            load_image(str(f), LOCAL)

    def test_a_file_that_reports_no_size(self):
        with mock.patch.object(image_source, "IMAGE_MAX_BYTES", 8):
            f = self.d / "x"
            f.write_bytes(b"123456789")
            real = os.fstat

            class Zero:
                def __init__(self, st):
                    self.st_mode, self.st_size = st.st_mode, 0

            with mock.patch.object(image_source.os, "fstat", side_effect=lambda fd: Zero(real(fd))), \
                    self.assertRaisesRegex(ValueError, "larger than"):
                load_image(str(f), LOCAL)

    def test_a_blocked_read_hits_the_deadline(self):
        release = threading.Event()
        self.addCleanup(release.set)
        with mock.patch.object(image_source, "IMAGE_READ_S", 0.3), \
                mock.patch.object(image_source, "_read_local_file", side_effect=lambda *a: release.wait(30)):
            t0 = time.monotonic()
            with self.assertRaisesRegex(ValueError, "did not answer within"):
                load_image("/some/dead/mount/a.png", LOCAL)
        self.assertLess(time.monotonic() - t0, 3)

    def test_urls_are_bounded_from_every_peer(self):
        with Web() as web:
            for allowed in (LOCAL, remote((f"127.0.0.1:{web.port}",))):
                with self.subTest(local=allowed.local):
                    for path in ("/big", "/big-unsized"):
                        with mock.patch.object(image_source, "IMAGE_MAX_BYTES", 1 << 20):
                            with self.assertRaisesRegex(ValueError, "larger than"):
                                load_image(web.url(path), allowed)
                    with mock.patch.object(image_source, "IMAGE_READ_S", 0.3):
                        t0 = time.monotonic()
                        with self.assertRaisesRegex(ValueError, "did not answer within"):
                            load_image(web.url("/drip"), allowed)
                        self.assertLess(time.monotonic() - t0, 3)

    def _dripping_listener(self, first=b"HTTP/1.1 200 OK\r\n", read=True):
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(16)
        self.addCleanup(srv.close)

        def one(c):
            with contextlib.suppress(OSError), c:
                if read:
                    c.recv(4096)
                c.sendall(first)
                while True:
                    c.sendall(b"X")
                    time.sleep(0.05)

        def accept():
            with contextlib.suppress(OSError):
                while True:
                    threading.Thread(target=one, args=(srv.accept()[0],), daemon=True).start()
        threading.Thread(target=accept, daemon=True).start()
        return srv.getsockname()[1]

    def _no_read_threads_left(self, base):
        end = time.monotonic() + 5
        while time.monotonic() < end and sum(t.name == "image-read" for t in threading.enumerate()) > base:
            time.sleep(0.05)
        self.assertEqual(sum(t.name == "image-read" for t in threading.enumerate()), base)

    def test_a_header_drip_keeps_no_thread(self):
        port = self._dripping_listener()
        for allowed in (LOCAL, remote((f"127.0.0.1:{port}",))):
            with self.subTest(local=allowed.local), mock.patch.object(image_source, "IMAGE_READ_S", 0.3):
                base = sum(t.name == "image-read" for t in threading.enumerate())
                t0 = time.monotonic()
                with self.assertRaisesRegex(ValueError, "did not answer within"):
                    load_image(f"http://127.0.0.1:{port}/x", allowed)
                self.assertLess(time.monotonic() - t0, 3)
                self._no_read_threads_left(base)

    def test_a_body_drip_keeps_no_thread(self):
        with Web() as web:
            for allowed in (LOCAL, remote((f"127.0.0.1:{web.port}",))):
                with self.subTest(local=allowed.local), mock.patch.object(image_source, "IMAGE_READ_S", 0.3):
                    base = sum(t.name == "image-read" for t in threading.enumerate())
                    with self.assertRaisesRegex(ValueError, "did not answer within"):
                        load_image(web.url("/drip"), allowed)
                    self._no_read_threads_left(base)

    def test_a_tls_handshake_drip_keeps_no_thread(self):
        port = self._dripping_listener(first=b"\x16\x03\x03\x40\x00")
        for allowed in (LOCAL, remote((f"127.0.0.1:{port}",))):
            with self.subTest(local=allowed.local), mock.patch.object(image_source, "IMAGE_READ_S", 0.3):
                base = sum(t.name == "image-read" for t in threading.enumerate())
                # the request's deadline and the connection's own (both IMAGE_READ_S) race: either one ends it
                with self.assertRaisesRegex(ValueError, "did not answer within|could not be read|could not be fetched"):
                    load_image(f"https://127.0.0.1:{port}/x", allowed)
                self._no_read_threads_left(base)

    def test_no_descriptor_is_left_by_a_fetch(self):
        if not os.path.isdir("/proc/self/fd"):
            self.skipTest("needs /proc")
        with Web() as web:
            before = len(os.listdir("/proc/self/fd"))
            for _ in range(30):
                load_image(web.url("/a.png"), LOCAL)
                load_image(web.url("/a.png"), remote((f"127.0.0.1:{web.port}",)))
            time.sleep(0.2)
            self.assertLessEqual(len(os.listdir("/proc/self/fd")), before + 4)

    def test_a_body_cut_short_is_an_error(self):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(8)
        self.addCleanup(srv.close)

        def serve_short():
            with contextlib.suppress(OSError):
                while True:
                    c = srv.accept()[0]
                    c.recv(4096)
                    c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nshort")
                    c.close()
        threading.Thread(target=serve_short, daemon=True).start()
        port = srv.getsockname()[1]
        for allowed in (LOCAL, remote((f"127.0.0.1:{port}",))):
            with self.subTest(local=allowed.local), self.assertRaisesRegex(ValueError, "could not be"):
                load_image(f"http://127.0.0.1:{port}/x", allowed)

    def test_a_slow_source_does_not_hold_the_request_turn(self):
        with Web() as web:
            tok = ByteTokenizer()
            vision = RecordingVision()
            self.addCleanup(shutil.rmtree, vision.dir, ignore_errors=True)
            svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                          vision=vision)
            turn_free = []

            def spying(source, allowed=None):
                turn_free.append(svc.fifo.acquire(blocking=False))
                if turn_free[-1]:
                    svc.fifo.release()
                return load_image(source, allowed)
            msgs = [{"role": "user", "content": [{"type": "image", "source": web.url("/a.png")}]}]
            with mock.patch("serve.engine.vision.load_image", spying):
                svc.prepare(msgs, None, {}, image_access=LOCAL)
            self.assertEqual(turn_free, [True])
            self.assertEqual(vision.got, [PNG])
            svc.embeddings.path.unlink(missing_ok=True)

    def test_a_request_total(self):
        v = RecordingVision()
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        f, g = self.d / "a.png", self.d / "b.png"
        f.write_bytes(PNG)
        g.write_bytes(PNG + b"2")
        from serve.engine import vision
        with mock.patch.object(vision, "IMAGE_REQUEST_BYTES", len(PNG) + 1):
            self.assertEqual(v.read([str(f), str(f), str(f)], LOCAL), [PNG] * 3)   # one source, read once
            with self.assertRaisesRegex(ValueError, "request's images are larger"):
                v.read([str(f), str(g)], LOCAL)


class LocalReads(unittest.TestCase):
    """A local file is read whole, without the memory of the cap, on every platform."""

    def setUp(self):
        d = Path(tempfile.mkdtemp(prefix="image-read-test-"))
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        self.file = d / "clip.mp4"

    @staticmethod
    def says(size):
        """The size the read is told: the file grew or shrank since, or reports none, as those under /proc do."""
        return mock.patch.object(image_source.os, "fstat", return_value=os.stat_result((0o100644, 0, 0, 0, 0, 0, size, 0, 0, 0)))

    def test_a_read_does_not_take_the_caps_memory(self):
        held = PNG * 10000                              # more than one piece of _read_response
        self.file.write_bytes(held)
        with mock.patch.object(image_source, "VIDEO_MAX_BYTES", 1 << 50):       # more than any machine has
            self.assertEqual(load_image(str(self.file), LOCAL, image_source.VIDEO), held)
            with self.says(3):
                self.assertEqual(load_image(str(self.file), LOCAL, image_source.VIDEO), held)

    def test_a_file_that_holds_more_or_less_than_it_says(self):
        for held in (b"", b"1234", b"12345678", b"123456789"):
            self.file.write_bytes(held)
            for size in (-1, 0, 3, 4, 8, 9):
                with self.subTest(held=len(held), says=size), self.says(size), \
                        mock.patch.object(image_source, "IMAGE_MAX_BYTES", 8):
                    if max(len(held), size) <= 8:
                        self.assertEqual(load_image(str(self.file), LOCAL), held)
                    else:
                        with self.assertRaisesRegex(ValueError, "larger than"):
                            load_image(str(self.file), LOCAL)


class DataUrls(unittest.TestCase):
    def test_compact_and_wrapped_payloads_at_the_limit(self):
        raw = PNG * 64
        compact = base64.b64encode(raw).decode()
        with mock.patch.object(image_source, "IMAGE_MAX_BYTES", len(raw)):
            for space in ("", " ", "\t", "\r", "\n", "\f", "\v"):
                with self.subTest(space=space):
                    payload = compact[:19] + space + compact[19:]
                    self.assertEqual(load_image("data:;base64," + payload), raw)
            with self.assertRaisesRegex(ValueError, "not valid base64"):
                load_image("data:;base64," + compact[:19] + "\u00a0" + compact[20:])

    def test_accepted_from_any_policy(self):
        b64 = base64.b64encode(PNG).decode()
        wrapped = "\r\n".join(b64[i:i + 4] for i in range(0, len(b64), 4))
        for source in (DATA, f"DATA:image/png;BASE64,{b64}", f"data:;base64,{b64}", f"data:image/png;base64,{wrapped}",
                       f"data:image/png;charset=x;base64, {b64}"):
            for allowed in (None, LOCAL):
                self.assertEqual(load_image(source, allowed), PNG, source)

    def test_invalid(self):
        for source, text in (("data:", "comma"), ("data:image/png;base64", "comma"), ("data:image/png;base64,", "empty"),
                             ("data:image/png,AAAA", "must be base64"), ("data:,hello", "must be base64"),
                             ("data:;base64,@@@@", "not valid base64"), ("data:;base64,AAA", "not valid base64"),
                             ("data:;base64,A", "not valid base64"), ("data:;base64,caf\u00e9", "not valid base64"),
                             ("data:;base64,a-_b", "not valid base64"), ("data:;base64,%41%41", "not valid base64")):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, text):
                load_image(source, LOCAL)

    def test_oversize_is_refused_before_it_is_decoded(self):
        huge = "data:;base64," + "A" * (((image_source.IMAGE_MAX_BYTES + 2) // 3 * 4) + 4)
        with mock.patch.object(image_source.base64, "b64decode", side_effect=AssertionError("decoded")), \
                self.assertRaisesRegex(ValueError, "larger than 32 MiB"):
            load_image(huge)

    def test_exactly_the_cap(self):
        with mock.patch.object(image_source, "IMAGE_MAX_BYTES", 6):
            self.assertEqual(load_image("data:;base64," + base64.b64encode(b"123456").decode()), b"123456")
            with self.assertRaisesRegex(ValueError, "larger than"):
                load_image("data:;base64," + base64.b64encode(b"1234567").decode())
