"""The image-source policy through real handlers and sockets: any source from this machine, allowed ones from elsewhere."""
from __future__ import annotations

import base64
import contextlib
import http.client
import http.server
import io
import json
import os
import shutil
import socket
import ssl
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.config import build_parser, parse_settings  # noqa: E402
from serve.engine import image_source  # noqa: E402
from serve.engine.image_source import ImageRefused, ImageSources, image_sources_of, load_image
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.vision import Vision  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import Server, make_handler, serve  # noqa: E402
from serve.security import lan_addresses, loopback_peer, remote_reason  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"
DATA = "data:image/png;base64," + base64.b64encode(PNG).decode()
MODEL = "basalt"
LOCAL = ImageSources(local=True, why="")
POLICY = "refused by server policy"
posix_only = unittest.skipUnless(os.name == "posix", "POSIX paths and special files")


class RecordingVision(Vision):
    """The real read path, with the encoder replaced by a record of the bytes it was given."""

    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="basalt-vision-test-"))
        self.got = []

    def encode(self, images):
        self.got.extend(images)
        out = self.dir / f"req-{len(self.got)}.sve"
        out.write_bytes(b"rows")
        return out, [2] * len(images)

    def alive(self):
        return True


class ImageServer(unittest.TestCase):
    """A real server over the mock engine. `peer` replaces the socket peer the handler sees (FORCED_* below)."""
    peer = None
    host = "127.0.0.1"
    sources = ImageSources()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="image-sources-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.image = self.tmp / "a b.png"
        self.image.write_bytes(PNG)
        self.vision = RecordingVision()
        self.addCleanup(shutil.rmtree, self.vision.dir, ignore_errors=True)
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok", max_context=4096), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), vision=self.vision)
        self.svc.image_sources = self.sources
        self.httpd = None

    def start(self, host=None, peer=None, **attrs):
        for k, v in attrs.items():
            setattr(self.svc, k, v)
        peer = peer if peer is not None else self.peer
        if peer is None:
            self.httpd = serve(self.svc, host=host or self.host, port=0)
        else:
            base = make_handler(self.svc)
            self.svc.host_names = {"localhost", "127.0.0.1", "::1"}

            class Faked(base):
                def setup(self):
                    super().setup()
                    self.client_address = peer[0]

            self.httpd = Server((host or self.host, 0), Faked)
            threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.port = self.httpd.server_address[1]

    def post(self, path, body, headers=None, host="127.0.0.1", source_address=None):
        c = http.client.HTTPConnection(host, self.port, timeout=30, source_address=source_address)
        h = {"Content-Type": "application/json"} | (headers or {})
        c.request("POST", path, json.dumps(body), h)
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, raw.decode()

    def chat(self, source, headers=None, **kw):
        return self.post("/v1/chat/completions", openai_body(source), headers, **kw)

    def assertReadIt(self, reply, data=PNG):
        self.assertEqual(reply[0], 200, reply[1])
        self.assertEqual(self.vision.got[-1], data)

    def assertRefused(self, reply, *flags):
        self.assertEqual(reply[0], 400, reply[1])
        self.assertIn(POLICY, reply[1])
        self.assertIn("data: URL always works", reply[1])
        for flag in flags:
            self.assertIn(flag, reply[1])
        self.assertEqual(self.vision.got, [])


def openai_body(source, **kw):
    return {"model": MODEL, "max_tokens": 2, **kw, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": source}}]}]}


def frontends(source):
    """Every API and part shape that names a source: (route, body)."""
    user = lambda *parts: {"role": "user", "content": [{"type": "text", "text": "look"}, *parts]}
    base = {"model": MODEL, "max_tokens": 2}
    return {
        "openai object": ("/v1/chat/completions", {**base, "messages": [user(
            {"type": "image_url", "image_url": {"url": source}})]}),
        "openai string": ("/v1/chat/completions", {**base, "messages": [user(
            {"type": "image_url", "image_url": source})]}),
        "openai stream": ("/v1/chat/completions", {**base, "stream": True, "messages": [user(
            {"type": "image_url", "image_url": {"url": source}})]}),
        "openai old turn": ("/v1/chat/completions", {**base, "messages": [
            user({"type": "image_url", "image_url": {"url": source}}),
            {"role": "assistant", "content": "seen"}, {"role": "user", "content": "and now?"}]}),
        "responses string": ("/v1/responses", {"model": MODEL, "max_output_tokens": 2, "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "look"},
                                         {"type": "input_image", "image_url": source}]}]}),
        "responses object": ("/v1/responses", {"model": MODEL, "max_output_tokens": 2, "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "look"},
                                         {"type": "input_image", "image_url": {"url": source}}]}]}),
        "responses stream": ("/v1/responses", {"model": MODEL, "max_output_tokens": 2, "stream": True, "input": [
            {"role": "user", "content": [{"type": "input_image", "image_url": source}]}]}),
        "anthropic url": ("/v1/messages", {**base, "messages": [user(
            {"type": "image", "source": {"type": "url", "url": source}})]}),
        "anthropic path": ("/v1/messages", {**base, "messages": [user(
            {"type": "image", "source": {"type": "path", "path": source}})]}),
        "anthropic stream": ("/v1/messages", {**base, "stream": True, "messages": [user(
            {"type": "image", "source": {"type": "url", "url": source}})]}),
        "anthropic old turn": ("/v1/messages", {**base, "messages": [
            user({"type": "image", "source": {"type": "url", "url": source}}),
            {"role": "assistant", "content": "seen"}, {"role": "user", "content": "and now?"}]}),
    }


class PeerClasses(unittest.TestCase):
    def test_table(self):
        for address in ("127.0.0.1", "127.0.0.2", "127.255.255.254", "::1", "0:0:0:0:0:0:0:1", "::ffff:127.0.0.1",
                        "::ffff:7f00:1", "::ffff:127.9.9.9"):
            self.assertTrue(loopback_peer(address), address)
        for address in ("10.0.0.1", "192.168.2.205", "172.17.0.1", "169.254.169.254", "::ffff:10.0.0.1", "0.0.0.0", "::",
                        "::127.0.0.1", "fe80::1", "2001:db8::1", "", "localhost", "127.0.0.1.evil", "127.1"):
            self.assertFalse(loopback_peer(address), address)

    def test_no_peer_is_remote(self):
        msg = http.client.parse_headers(io.BytesIO(b"Host: 127.0.0.1:1\r\n\r\n"))
        for address in (None, (), "", ("",), [None]):
            self.assertIn(remote_reason(address, msg), ("no-peer", "peer"), address)
        self.assertEqual(remote_reason(("127.0.0.1", 1), None), "headers")
        self.assertEqual(remote_reason(("127.0.0.1", 1), msg), "")

    def test_host_values(self):
        for host in ("127.0.0.1:8080", "localhost:8080", "LOCALHOST", "[::1]:8080", "127.0.0.2", "0.0.0.0:8080",
                     "[::ffff:127.0.0.1]:1"):
            msg = http.client.parse_headers(io.BytesIO(f"Host: {host}\r\n\r\n".encode()))
            self.assertEqual(remote_reason(("127.0.0.1", 1), msg), "", host)
        for host in ("box.tailnet.ts.net", "192.168.2.205:8080", "evil.example", "foo.localhost", "localhost.evil.example",
                     "127.0.0.1.nip.io", "", "a b"):
            msg = http.client.parse_headers(io.BytesIO(f"Host: {host}\r\n\r\n".encode()))
            self.assertEqual(remote_reason(("127.0.0.1", 1), msg), "host", host)
        for raw in (b"\r\n", b"Host: 127.0.0.1\r\nHost: 127.0.0.1\r\n\r\n"):
            self.assertEqual(remote_reason(("127.0.0.1", 1), http.client.parse_headers(io.BytesIO(raw))), "host")


class RealPeers(ImageServer):
    """The peer as the kernel reports it, over real sockets and each address family."""

    def path_reply(self, *a, **kw):
        return self.chat(str(self.image), *a, **kw)

    def test_v4_loopback(self):
        self.start()
        self.assertReadIt(self.path_reply())

    def test_another_address_of_127_8(self):
        self.start(host="0.0.0.0")
        if sys.platform == "darwin":
            self.skipTest("only 127.0.0.1 is configured here")
        self.assertReadIt(self.path_reply(source_address=("127.0.0.9", 0)))

    def _family(self, bind, connect, v6only):
        if not socket.has_ipv6:
            self.skipTest("no IPv6")

        class Six(Server):
            address_family = socket.AF_INET6

            def server_bind(self):
                self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, v6only)
                super().server_bind()

        try:
            self.httpd = Six((bind, 0), make_handler(self.svc))
        except OSError:
            self.skipTest("no IPv6 here")
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.port = self.httpd.server_address[1]
        return self.chat(str(self.image), host=connect)

    def test_v6_loopback(self):
        self.assertReadIt(self._family("::1", "::1", 1))

    def test_v4_mapped_loopback(self):
        # a dual-stack listener: the kernel reports ::ffff:127.0.0.1
        self.assertReadIt(self._family("::", "127.0.0.1", 0))

    def test_this_machines_lan_address_is_remote(self):
        addresses = lan_addresses()
        if not addresses:
            self.skipTest("no LAN address here")
        self.start(host="0.0.0.0")
        self.assertRefused(self.chat(str(self.image), host=addresses[0]), "--image-dir")
        self.assertReadIt(self.post("/v1/chat/completions", openai_body(DATA), host=addresses[0]))

    def test_lan_url_from_lan_address_is_remote(self):
        addresses = lan_addresses()
        if not addresses:
            self.skipTest("no LAN address here")
        self.start(host="0.0.0.0")
        self.assertRefused(self.chat("https://images.example/a.png", host=addresses[0]), "--image-url-host")


class Headers(ImageServer):
    """Headers only ever take locality away."""

    FORWARDING = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "X-Forwarded-Port",
                  "X-Forwarded-Server", "X-Real-IP", "Via", "True-Client-IP", "CF-Connecting-IP", "CF-Ray",
                  "Fastly-Client-IP", "X-Client-IP", "X-Cluster-Client-IP", "Client-IP", "X-Original-Forwarded-For",
                  "X-Envoy-External-Address", "X-Amzn-Trace-Id", "Tailscale-User-Login", "x-forwarded-for",
                  "X_Forwarded_For", "Proxy-Connection")

    def test_each_forwarding_header_makes_a_request_remote(self):
        self.start()
        for name in self.FORWARDING:
            for value in ("203.0.113.9", "127.0.0.1", "localhost", ""):
                with self.subTest(name=name, value=value):
                    self.assertRefused(self.chat(str(self.image), {name: value}), "--image-dir", "proxy")

    def test_header_cannot_grant_local(self):
        self.start(peer=(("203.0.113.9", 1),))
        for name in ("X-Forwarded-For", "X-Real-IP", "Forwarded"):
            self.assertRefused(self.chat(str(self.image), {name: "127.0.0.1"}), "--image-dir")
        self.assertRefused(self.chat(str(self.image), {"Host": "127.0.0.1", "Origin": "http://127.0.0.1",
                                                       "Sec-Fetch-Site": "same-origin"}), "--image-dir")

    def test_a_malformed_line_cannot_hide_a_proxys_header(self):
        self.start()
        body = json.dumps(openai_body(str(self.image))).encode()
        for bad in (b"no colon here\r\n", b"X-Forwarded-For : 1.2.3.4\r\n", b" leading fold\r\n", b"\x00bad: x\r\n"):
            with self.subTest(bad=bad), socket.create_connection(("127.0.0.1", self.port), timeout=30) as s:
                s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n" + bad +
                          b"X-Forwarded-For: 203.0.113.9\r\nContent-Type: application/json\r\n" +
                          b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
                s.shutdown(socket.SHUT_WR)
                raw = b""
                while chunk := s.recv(65536):
                    raw += chunk
                self.assertEqual(self.vision.got, [], raw[:200])

    def test_a_non_loopback_host_is_remote(self):
        self.start(allowed_hosts=["*"])
        self.assertRefused(self.chat(str(self.image), {"Host": "box.tailnet.ts.net:443"}), "--image-dir", "Host")
        self.assertRefused(self.chat(str(self.image), {"Host": "192.168.2.205:8080"}), "--image-dir")

    def test_ordinary_clients_stay_local(self):
        self.start()
        sdk = {"User-Agent": "OpenAI/Python 2.1.0", "Accept": "application/json", "Authorization": "Bearer unused",
               "X-Stainless-Lang": "python", "X-Stainless-Package-Version": "2.1.0", "X-Stainless-OS": "Linux",
               "X-Stainless-Arch": "x64", "X-Stainless-Runtime": "CPython", "X-Stainless-Runtime-Version": "3.12",
               "X-Stainless-Retry-Count": "0", "Connection": "keep-alive", "Accept-Encoding": "gzip, deflate"}
        anthropic = {"User-Agent": "Anthropic/Python 0.5", "anthropic-version": "2023-06-01", "x-api-key": "k"}
        curl = {"User-Agent": "curl/8.5", "Accept": "*/*"}
        for headers in (sdk, anthropic, curl):
            self.assertReadIt(self.chat(str(self.image), headers))

    def test_the_real_openai_sdk(self):
        try:
            import openai
        except ImportError:
            self.skipTest("the openai package is not installed")
        self.start()
        client = openai.OpenAI(base_url=f"http://127.0.0.1:{self.port}/v1", api_key="unused")
        client.chat.completions.create(model=MODEL, max_tokens=2, messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": str(self.image)}}]}])
        self.assertEqual(self.vision.got, [PNG])


class BrowserPages(ImageServer):
    EVIL = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "cors"}

    def test_another_sites_page(self):
        # with --cors-origin * the page is let in, and it still reads nothing of this machine's
        self.start(cors_origins=["*"])
        self.assertRefused(self.chat(str(self.image), self.EVIL), "--image-dir", "web page")
        self.assertRefused(self.chat("http://169.254.169.254/latest/meta-data/", self.EVIL), "--image-url-host")
        self.assertReadIt(self.post("/v1/chat/completions", openai_body(DATA), self.EVIL))

    def test_origin_forms(self):
        self.start(cors_origins=["*"])
        for origin in ("https://evil.example", "http://localhost:3000", "http://127.0.0.1:9999", "null",
                       "chrome-extension://abcdef", "app://.", f"https://127.0.0.1:{{port}}", f"http://127.0.0.2:{{port}}",
                       f"http://LOCALHOST.evil:{{port}}", ""):
            with self.subTest(origin=origin):
                self.assertRefused(self.chat(str(self.image), {"Origin": origin.format(port=self.port)}), "--image-dir")

    def test_fetch_metadata_alone(self):
        self.start()
        for value in ("cross-site", "same-site", "same-origin", "weird", ""):
            with self.subTest(value=value):
                self.assertRefused(self.chat(str(self.image), {"Sec-Fetch-Site": value}), "--image-dir", "web page")

    def test_a_desktop_apps_main_process_is_local(self):
        # Electron's net.fetch sends no Origin and this value
        self.start()
        self.assertReadIt(self.chat(str(self.image), {"Sec-Fetch-Site": "none", "Sec-Fetch-Mode": "no-cors",
                                                      "Sec-Fetch-Dest": "empty"}))

    def test_a_desktop_apps_pages_are_remote(self):
        self.start(cors_origins=["*"])
        for headers in ({"Origin": "app://bundle", "Sec-Fetch-Site": "none"},        # any origin, whatever else it says
                        {"Origin": "app://bundle", "Sec-Fetch-Site": "cross-site"},
                        {"Origin": "null", "Sec-Fetch-Site": "cross-site"},
                        {"Sec-Fetch-Site": "cross-site"},                            # a file:// page
                        {"Sec-Fetch-Site": "none", "Origin": ""}):
            with self.subTest(headers=headers):
                self.assertRefused(self.chat(str(self.image), headers), "--image-dir", "web page")

    def test_fetch_metadata_disagrees_with_origin(self):
        self.start()
        own = {"Origin": "https://evil.example", "Sec-Fetch-Site": "none"}
        self.start(cors_origins=["*"])
        self.assertRefused(self.chat(str(self.image), own), "--image-dir")

    def test_the_servers_own_page_is_remote_too(self):
        # it has no image client: an XSS in it must not become a file read
        self.start()
        own = {"Origin": f"http://127.0.0.1:{self.port}", "Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors",
               "Referer": f"http://127.0.0.1:{self.port}/"}
        self.assertRefused(self.chat(str(self.image), own), "--image-dir", "web page")
        self.assertReadIt(self.post("/v1/chat/completions", openai_body(DATA), own))

    def test_text_plain_post_without_a_preflight(self):
        # a form or no-cors fetch: no key, foreign origin is 403, a let-in origin is 415; nothing is read
        evil = {"Content-Type": "text/plain", **self.EVIL}
        self.start()
        self.assertEqual(self.chat(str(self.image), evil)[0], 403)
        self.assertEqual(self.vision.got, [])
        self.start(cors_origins=["*"])
        self.assertEqual(self.chat(str(self.image), evil)[0], 415)
        self.assertEqual(self.vision.got, [])

    def test_text_plain_with_a_key_is_remote(self):
        self.start(api_key="k")
        evil = {"Content-Type": "text/plain", "Authorization": "Bearer k", **self.EVIL}
        self.assertRefused(self.chat(str(self.image), evil), "--image-dir")
        self.assertEqual(self.chat(str(self.image), {"Content-Type": "text/plain", **self.EVIL})[0], 401)

    def test_a_rebinding_page_with_the_host_check_off(self):
        # the page's name resolves here: its Origin equals its Host, and only the Host's name gives it away
        self.start(allowed_hosts=["*"])
        page = {"Host": "evil.example:8080", "Origin": "http://evil.example:8080", "Sec-Fetch-Site": "same-origin"}
        self.assertRefused(self.chat(str(self.image), page), "--image-dir")

    def test_cors_preflight_gives_no_allowance(self):
        self.start()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("OPTIONS", "/v1/chat/completions", headers={"Origin": "https://evil.example",
                                                              "Access-Control-Request-Method": "POST"})
        r = c.getresponse()
        r.read()
        self.assertIsNone(r.getheader("Access-Control-Allow-Origin"))
        c.close()


class RemoteOnly(ImageServer):
    """--image-remote-only: for a server behind a same-machine forwarder that adds no header, which looks like this."""

    def test_a_plain_loopback_request_is_remote(self):
        self.svc.image_sources = image_sources_of(remote_only=True)
        self.start()
        self.assertRefused(self.chat(str(self.image)), "--image-dir", "--image-remote-only")
        self.assertRefused(self.chat("http://127.0.0.1:1/a.png"), "--image-url-host")
        self.assertRefused(self.chat(self.image.as_uri()), "--image-dir")
        self.assertReadIt(self.post("/v1/chat/completions", openai_body(DATA)))

    def test_what_the_operator_allowed_still_works(self):
        with Web() as web:
            self.svc.image_sources = image_sources_of((f"127.0.0.1:{web.port}",), (str(self.tmp),), remote_only=True)
            self.start()
            self.assertReadIt(self.chat(str(self.image)))
            self.assertReadIt(self.chat(web.url("/a.png")))
            self.vision.got.clear()
            self.assertRefused(self.chat(web.url("/redirect")), "redirect")     # the remote rules, not the local ones

    def test_off_by_default(self):
        self.assertFalse(parse_settings(build_parser(), ["--mock-engine"])[0].image_remote_only)
        self.assertFalse(image_sources_of().remote_only)
        self.start()
        self.assertReadIt(self.chat(str(self.image)))


class SharedMachine(ImageServer):
    def test_a_loopback_request_still_needs_the_key(self):
        self.start(api_key="k")
        reply = self.chat(str(self.image))
        self.assertEqual(reply[0], 401)
        self.assertEqual(self.vision.got, [])
        self.assertReadIt(self.chat(str(self.image), {"Authorization": "Bearer k"}))

    def test_a_key_does_not_make_a_remote_request_local(self):
        self.start(peer=(("203.0.113.9", 1),), api_key="k")
        self.assertRefused(self.chat(str(self.image), {"Authorization": "Bearer k"}), "--image-dir")


class EveryFrontend(ImageServer):
    """Each API and part shape, from each peer class."""

    def test_local_path_and_file_url(self):
        self.start()
        for source in (str(self.image), self.image.as_uri()):
            for name, (route, body) in frontends(source).items():
                with self.subTest(name=name, source=source):
                    self.vision.got.clear()
                    self.assertEqual(self.post(route, body)[0], 200)
                    self.assertEqual(self.vision.got, [PNG])

    def _refused_everywhere(self, headers=None):
        for source, flag in ((str(self.image), "--image-dir"), (self.image.as_uri(), "--image-dir"),
                             ("http://169.254.169.254/latest/meta-data/", "--image-url-host"),
                             ("https://images.example/a.png", "--image-url-host")):
            for name, (route, body) in frontends(source).items():
                with self.subTest(name=name, source=source):
                    self.assertRefused(self.post(route, body, headers), flag)

    def test_refused_from_a_forwarded_loopback_request(self):
        self.start()
        self._refused_everywhere({"X-Forwarded-For": "203.0.113.9"})

    def test_refused_from_a_gateway_peer(self):
        # a published container port: the peer is the bridge's gateway
        self.start(peer=(("172.17.0.1", 40000),))
        self._refused_everywhere()

    def test_refused_with_a_missing_peer(self):
        for peer in (None, "", ("",), ()):
            with self.subTest(peer=peer):
                self.start(peer=(peer,))
                self._refused_everywhere()

    def test_data_urls_from_everywhere(self):
        for peer in (None, (("203.0.113.9", 1),), (None,)):
            self.start(peer=peer)
            for name, (route, body) in frontends(DATA).items():
                with self.subTest(name=name, peer=peer):
                    self.vision.got.clear()
                    self.assertEqual(self.post(route, body)[0], 200)
                    self.assertEqual(self.vision.got, [PNG])

    def test_anthropic_base64(self):
        self.start(peer=(("203.0.113.9", 1),))
        body = {"model": MODEL, "max_tokens": 2, "messages": [{"role": "user", "content": [{"type": "image", "source": {
            "type": "base64", "media_type": "image/png", "data": base64.b64encode(PNG).decode()}}]}]}
        self.assertReadIt(self.post("/v1/messages", body))

    def test_one_bad_source_among_good_ones(self):
        self.start(peer=(("203.0.113.9", 1),))
        body = {"model": MODEL, "max_tokens": 2, "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": DATA}},
                                         {"type": "image_url", "image_url": {"url": str(self.image)}}]}]}
        self.assertRefused(self.post("/v1/chat/completions", body), "--image-dir")

    def test_count_tokens_applies_the_image_policy(self):
        # counting the visual rows reads the images, so a path from a remote peer is refused like on every endpoint
        self.start(peer=(("203.0.113.9", 1),))
        body = frontends(str(self.image))["anthropic path"][1]
        self.assertRefused(self.post("/v1/messages/count_tokens", body), "--image-dir")

    def test_service_default_is_remote(self):
        # a caller that names no access gets the remote policy
        self.start()
        msgs = [{"role": "user", "content": [{"type": "image", "source": str(self.image)}]}]
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, POLICY):
            self.svc.prepare(msgs, None, {})
        self.assertEqual(self.vision.got, [])

    def test_vision_read_default_is_remote(self):
        with self.assertRaisesRegex(ValueError, POLICY):
            self.vision.read([str(self.image)])
        with self.assertRaisesRegex(ValueError, POLICY):
            load_image(str(self.image))

    def test_a_cached_image_is_read_again_under_the_policy(self):
        # the cache is keyed by the bytes: a known image gives a remote client nothing by naming its path
        self.start()
        self.assertReadIt(self.chat(str(self.image)))
        self.vision.got.clear()
        self.assertRefused(self.chat(str(self.image), {"Via": "1.1 proxy"}), "--image-dir")

    def test_requests_on_one_server_do_not_share_a_class(self):
        self.start()
        out = []

        def one(i):
            local = i % 2 == 0
            reply = self.chat(str(self.image), None if local else {"X-Real-IP": "203.0.113.9"})
            out.append((local, reply[0]))
        threads = [threading.Thread(target=one, args=(i,)) for i in range(24)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(sorted(out), sorted((i % 2 == 0, 200 if i % 2 == 0 else 400) for i in range(24)))

    def test_odd_source_values(self):
        self.start()
        bodies = [{"type": "image", "source": "/etc/passwd"}, {"type": "image", "source": 5}, {"type": "image"},
                  {"type": "image", "source": {"type": "url", "url": 5}},
                  {"type": "image", "source": {"type": "file", "file_id": "x"}},
                  {"type": "image_url", "image_url": {"url": ["/etc/passwd"]}}, {"type": "image_url", "image_url": 5}]
        for part in bodies:
            with self.subTest(part=part):
                reply = self.post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": [part]}]})
                self.assertEqual(reply[0], 400, reply[1])
        self.assertEqual(self.vision.got, [])


class LocalClients(ImageServer):
    """What must keep working with no flags."""

    def test_app_data_and_temp_paths(self):
        self.start()
        for sub in (".local/share/harness/images", "AppData/Roaming/Harness/cache", "tmp/xyz"):
            f = self.tmp / sub / "shot.png"
            f.parent.mkdir(parents=True)
            f.write_bytes(PNG + sub.encode())
            self.assertReadIt(self.chat(str(f)), PNG + sub.encode())

    @posix_only
    def test_file_url_forms(self):
        self.start()
        for source in (self.image.as_uri(), f"file:{self.image.parent}/a%20b.png",
                       f"file://{self.image.parent}/a%20b.png", f"file://localhost{self.image.parent}/a%20b.png",
                       "FILE://" + str(self.image)):
            with self.subTest(source=source):
                self.assertReadIt(self.chat(source))

    def test_a_relative_file_url_reads_as_before_for_a_local_client(self):
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.tmp)
        (self.tmp / "sub").mkdir()
        (self.tmp / "sub" / "x.png").write_bytes(PNG)
        self.start()
        self.assertReadIt(self.chat("file://sub/x.png"))
        self.assertIn("does not exist", self.chat("file://sub/none.png")[1])
        self.vision.got.clear()
        self.assertRefused(self.chat("file://sub/x.png", {"Via": "1.1 proxy"}), "--image-dir")

    @posix_only
    def test_a_percent_in_a_file_url(self):
        # decoded as a URL when that names a file, else literal: a client that joined "file://" and a path means it so
        self.start()
        cases = {"100%.png": ("file://{d}/100%.png",), "a%20c.png": ("file://{d}/a%20c.png",),
                 "b d.png": ("file://{d}/b%20d.png",), "p%41q.png": ("file://{d}/p%41q.png",)}
        for name, (template,) in cases.items():
            f = self.tmp / name
            f.write_bytes(PNG + name.encode())
            with self.subTest(name=name):
                self.assertReadIt(self.chat(template.format(d=self.tmp)), PNG + name.encode())
        (self.tmp / "both%20.png").write_bytes(PNG + b"literal")
        (self.tmp / "both .png").write_bytes(PNG + b"decoded")
        self.assertReadIt(self.chat(f"file://{self.tmp}/both%20.png"), PNG + b"decoded")

    def test_a_percent_is_decoded_only_for_a_remote_client(self):
        (self.tmp / "a%20c.png").write_bytes(PNG)
        allowed = remote(dirs=(str(self.tmp),))
        with self.assertRaisesRegex(ImageRefused, POLICY):
            load_image(f"file://{self.tmp}/a%20c.png", allowed)
        self.assertEqual(load_image(f"file://{self.tmp}/a%2520c.png", allowed), PNG)

    def test_an_env_proxy_still_carries_a_local_fetch(self):
        with Web() as proxy, mock.patch.dict(os.environ, {"http_proxy": f"http://127.0.0.1:{proxy.port}", "no_proxy": ""}):
            self.assertEqual(load_image("http://images.example/a.png", LOCAL), PNG)
            self.assertEqual(proxy.requests[0][0], "http://images.example/a.png")

    def test_a_relative_path(self):
        self.start()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.tmp)
        self.assertReadIt(self.chat("a b.png"))

    def test_http_url_on_localhost_and_with_a_redirect(self):
        with Web() as web:
            self.start()
            self.assertReadIt(self.chat(web.url("/a.png")))
            self.assertReadIt(self.chat(web.url("/redirect")))
            self.assertReadIt(self.chat(f"http://localhost:{web.port}/a.png"))

    def test_http_url_on_the_lan(self):
        addresses = lan_addresses()
        if not addresses:
            self.skipTest("no LAN address here")
        with Web("0.0.0.0") as web:
            self.start()
            self.assertReadIt(self.chat(f"http://{addresses[0]}:{web.port}/a.png"))

    def test_specific_errors(self):
        self.start()
        missing = self.tmp / "missing.png"
        reply = self.chat(str(missing))
        self.assertEqual(reply[0], 400)
        self.assertIn("does not exist", reply[1])
        self.assertIn("missing.png", reply[1])
        self.assertNotIn(POLICY, reply[1])
        self.assertIn("not a regular file", self.chat(str(self.tmp))[1])
        with Web() as web:
            self.assertIn("HTTP 404", self.chat(web.url("/nothing"))[1])
        self.assertIn("could not be read", self.chat("http://127.0.0.1:1/a.png")[1])
        self.assertIn("an image must be", self.chat("ftp://127.0.0.1/a.png")[1])
        self.assertIn("an image must be", self.chat("gopher://127.0.0.1/a.png")[1])
        self.assertIn("an image must be", self.chat("")[1])


class Web:
    """A real image host; `requests` keeps what it was sent."""

    def __init__(self, host="127.0.0.1", tls=None):
        self.requests = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                outer.requests.append((self.path, self.headers.get("Host"), self.headers.get("User-Agent")))
                path = self.path.split("?")[0]
                if path.startswith("/code/"):
                    self.send_response(int(path[6:]))
                    self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "/a.png")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path == "/nothing":
                    self.send_error(404)
                    return
                if path == "/drip":
                    self.send_response(200)
                    self.end_headers()
                    with contextlib.suppress(OSError):
                        for _ in range(600):
                            self.wfile.write(b"x")
                            self.wfile.flush()
                            time.sleep(0.05)
                    return
                if path in ("/big", "/big-unsized"):
                    self.send_response(200)
                    if path == "/big":
                        self.send_header("Content-Length", str(1 << 30))
                    self.end_headers()
                    with contextlib.suppress(OSError):
                        for _ in range(64):
                            self.wfile.write(b"x" * (1 << 20))
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(PNG)))
                self.end_headers()
                self.wfile.write(PNG)

            def log_message(self, *a):
                pass

        self.httpd = http.server.ThreadingHTTPServer((host, 0), Handler)
        self.httpd.daemon_threads = True
        self.sni = []
        if tls:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(*tls)
            ctx.sni_callback = lambda sock, name, c: self.sni.append(name)
            self.httpd.socket = ctx.wrap_socket(self.httpd.socket, server_side=True)
        self.port = self.httpd.server_address[1]

    def url(self, path, name="127.0.0.1", scheme="http"):
        return f"{scheme}://{name}:{self.port}{path}"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


def remote(hosts=(), dirs=()):
    allowed = image_sources_of(hosts, dirs)
    return ImageSources(url_hosts=allowed.url_hosts, dirs=allowed.dirs, local=False, why="peer", peer="203.0.113.9")


if __name__ == "__main__":
    unittest.main()
