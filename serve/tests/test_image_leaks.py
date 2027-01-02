"""Image sources: waiting images, the decoder, Windows forms, leaks and options."""
from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.config import build_parser, model_settings  # noqa: E402
from serve.engine import image_source  # noqa: E402
from serve.engine.image_source import ImageRefused, ImageSources, file_url_path, image_sources_of, load_image, windows_path_refused
from serve.engine.vision import Vision  # noqa: E402
from serve.handler import Server  # noqa: E402
from serve.tests.test_image_sources import ROOT, PNG, DATA, LOCAL, POLICY, posix_only, ImageServer, openai_body, frontends, Web, remote  # noqa: E402
from serve.tests.test_image_fetch import resolver  # noqa: E402


class WaitingImages(ImageServer):
    def test_image_activity_reports_counts_without_the_source(self):
        import io
        output = io.StringIO()
        messages = [{"role": "user", "content": [{"type": "image", "source": DATA}]}]
        with contextlib.redirect_stdout(output):
            self.svc.prepare(messages, None, {})
        self.assertRegex(output.getvalue(), r"\[server\] images=1 videos=0 image_tokens=2 vision_mode=cpu media_ms=\d+\.\d")
        self.assertNotIn(DATA, output.getvalue())
        self.svc.embeddings.path.unlink(missing_ok=True)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.svc.prepare([{"role": "user", "content": "hello"}], None, {})
        self.assertNotIn("[server] images=", output.getvalue())

    def test_a_slot_only_for_pillow(self):
        from serve.engine import vision
        with mock.patch.object(vision, "_decodes", threading.Semaphore(0)):
            self.assertEqual(Vision.normalize(PNG), PNG)         # no slot free, and no wait
            for data in (b"BM" + b"x" * 20, b"GIF89a" + b"x" * 20):
                self.assertEqual(Vision.normalize(data), data)
            done = threading.Event()

            def converting():
                with contextlib.suppress(ValueError):
                    Vision.normalize(b"not a passthrough format")
                done.set()
            threading.Thread(target=converting, daemon=True).start()
            self.assertFalse(done.wait(0.2))                     # Pillow's work does wait
            vision._decodes.release()
            self.assertTrue(done.wait(5))

    def test_a_request_past_the_waiting_budget_is_told_to_retry(self):
        import serve.service_prompt as service
        self.start()
        with mock.patch.object(service, "IMAGE_WAITING_BYTES", len(PNG) - 1):
            reply = self.post("/v1/chat/completions", openai_body(DATA))
        self.assertEqual(reply[0], 409, reply[1])
        self.assertIn("try again", reply[1])
        self.assertEqual(self.vision.got, [])
        self.assertEqual(self.svc.images_waiting, 0)
        self.assertReadIt(self.post("/v1/chat/completions", openai_body(DATA)))
        self.assertEqual(self.svc.images_waiting, 0)

    def test_requests_waiting_for_the_turn_count_together(self):
        import serve.service_prompt as service
        self.start()
        with mock.patch.object(service, "IMAGE_WAITING_BYTES", len(PNG) + 1):
            with self.svc.fifo:                                  # a request is encoding: the next ones wait
                out = []
                first = threading.Thread(target=lambda: out.append(self.post("/v1/chat/completions", openai_body(DATA))))
                first.start()
                end = time.monotonic() + 10
                while not self.svc.images_waiting and time.monotonic() < end:
                    time.sleep(0.01)
                self.assertEqual(self.svc.images_waiting, len(PNG))
                self.assertEqual(self.post("/v1/chat/completions", openai_body(DATA))[0], 409)
            first.join(30)
        self.assertEqual(out[0][0], 200)
        self.assertEqual(self.svc.images_waiting, 0)

    def test_a_client_that_leaves_before_its_stream_begins_leaves_no_file(self):
        self.start()
        encode, reading, gone = self.vision.encode, threading.Event(), threading.Event()

        def slow(images):
            reading.set()
            gone.wait(10)
            return encode(images)
        self.vision.encode = slow
        for name in ("openai stream", "anthropic stream", "responses stream"):
            with self.subTest(name):
                path, body = frontends(DATA)[name]
                body = json.dumps(body).encode()
                reading.clear()
                gone.clear()
                with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:
                    s.sendall(b"POST %s HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                              % (path.encode(), len(body)) + body)
                    self.assertTrue(reading.wait(10))
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if os.name == "nt" else "ii", 1, 0))
                gone.set()                                       # the images are encoded for a client that has left
                end, ended = time.monotonic() + 10, lambda: not any(t.name.endswith("(process_request_thread)") for t in threading.enumerate())
                while not ended() and time.monotonic() < end:
                    time.sleep(0.01)
                self.assertTrue(ended())
                self.assertEqual(list(self.vision.dir.iterdir()), [])

    def test_a_failed_encode_gives_its_budget_back(self):
        self.start()
        self.vision.encode = mock.Mock(side_effect=ValueError("the image could not be read"))
        self.assertEqual(self.post("/v1/chat/completions", openai_body(DATA))[0], 400)
        self.assertEqual(self.svc.images_waiting, 0)


class Decoder(unittest.TestCase):
    def setUp(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("needs Pillow")

    def test_a_bomb_is_refused_before_its_pixels(self):
        # a TIFF header claiming far more pixels than its bytes hold
        import struct
        tags = [(256, 4, 1, 40000), (257, 4, 1, 40000), (258, 3, 1, 8), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, 8),
                (277, 3, 1, 1), (278, 4, 1, 40000), (279, 4, 1, 16)]
        tiff = b"II*\x00\x08\x00\x00\x00" + struct.pack("<H", len(tags))
        tiff += b"".join(struct.pack("<HHII", *t) for t in tags) + b"\x00\x00\x00\x00"
        with self.assertRaisesRegex(ValueError, "megapixels"):
            Vision.normalize(tiff)

    def test_ghostscript_is_out_of_reach(self):
        eps = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nshowpage\n"
        with mock.patch("subprocess.check_call", side_effect=AssertionError("ran ghostscript")), \
                mock.patch("subprocess.Popen", side_effect=AssertionError("ran ghostscript")):
            with self.assertRaisesRegex(ValueError, "not a format this server decodes"):
                Vision.normalize(eps)

    def test_formats_out_of_reach(self):
        import struct
        from PIL import Image
        out = io.BytesIO()
        Image.new("RGBA", (8, 8)).save(out, format="PNG")
        png = out.getvalue()
        ico = struct.pack("<HHH", 0, 1, 1) + struct.pack("<BBBBHHII", 1, 1, 0, 0, 1, 32, len(png), 22) + png
        with self.assertRaisesRegex(ValueError, "not a format this server decodes"):
            Vision.normalize(ico)                                # its header claims 1x1, its PNG holds what it likes
        jp2 = io.BytesIO()
        try:
            Image.new("RGB", (8, 8)).save(jp2, format="JPEG2000")
        except (KeyError, OSError):
            self.skipTest("this Pillow has no JPEG 2000")
        with self.assertRaisesRegex(ValueError, "not a format this server decodes"):
            Vision.normalize(jp2.getvalue())

    def test_the_rotation_check_opens_jpeg_only(self):
        from PIL import Image
        seen = []
        real = Image.open

        def spying(fp, *a, **kw):
            seen.append(kw.get("formats"))
            return real(fp, *a, **kw)
        with mock.patch.object(Image, "open", spying):
            self.assertEqual(Vision._orientation(b"\xff\xd8\xff" + b"\0" * 200), 1)
        self.assertEqual(seen, [["JPEG"]])

    def test_a_non_image_gives_no_content_back(self):
        with self.assertRaises(ValueError) as cm:
            Vision.normalize(b"root:x:0:0:SECRET:/root:/bin/bash\n")
        self.assertNotIn("SECRET", str(cm.exception))
        self.assertNotIn("0x", str(cm.exception))

    def test_webp_still_reads(self):
        from PIL import Image
        out = io.BytesIO()
        try:
            Image.new("RGB", (4, 4)).save(out, format="WEBP")
        except (KeyError, OSError):
            self.skipTest("this Pillow has no WebP")
        self.assertEqual(Vision.normalize(out.getvalue())[:4], b"\x89PNG")


class DriveLikeSources(unittest.TestCase):
    def test_a_double_slash_drive_is_a_path_not_a_scheme(self):
        with self.assertRaisesRegex(ImageRefused, "--image-dir"):
            load_image("c://windows/win.ini")
        with self.assertRaisesRegex(ValueError, "does not exist|could not be read"):
            load_image("c://no/such/file.png", LOCAL)


class WindowsForms(unittest.TestCase):
    """Parsed without touching a file, so they run anywhere."""

    def test_refused(self):
        for path in ("\\\\host\\share\\a.png", "//host/share/a.png", "\\\\.\\PhysicalDrive0", "\\\\?\\C:\\a.png",
                     "\\??\\C:\\a.png", "\\\\.\\C:\\a.png", "\\/host\\share", "\\Windows\\win.ini", "/etc/passwd", "C:a.png",
                     "C:", "a.png", "CON", "C:\\img\\CON", "C:\\img\\con.png", "C:\\img\\NUL", "C:\\img\\nul.tar.gz",
                     "C:\\img\\AUX.jpg", "C:\\img\\PRN", "C:\\img\\COM1", "C:\\img\\com9.png", "C:\\img\\LPT1.png",
                     "C:\\img\\COM\u00b9", "C:\\img\\CONIN$", "C:\\img\\CONOUT$", "C:\\img\\a.png:stream",
                     "C:\\img\\a.png::$DATA", "C:\\img\\a.png:stream:$DATA", "C:\\img\\d:x\\a.png", "C:\\img\\a.png.",
                     "C:\\img\\a.png ", "C:\\img\\a.png...", "C:\\img\\dir \\a.png", "C:\\img\\a*.png", "C:\\img\\a?.png",
                     "C:\\img\\a\x01.png", "1:\\img\\a.png", "C:\\img\\NUL .png"):
            self.assertTrue(windows_path_refused(path), path)

    def test_accepted(self):
        for path in ("C:\\img\\a.png", "c:/img/a.png", "D:\\img\\sub dir\\a b.png", "C:\\img\\console.png",
                     "C:\\img\\nullable.png", "C:\\img\\COM10.png", "C:\\img\\..\\img\\a.png"):
            self.assertFalse(windows_path_refused(path), path)

    def test_file_urls(self):
        for url, path in (("file:///C:/img/a.png", "C:/img/a.png"), ("file://C:/img/a.png", "C:/img/a.png"),
                          ("file://C:\\img\\a.png", "C:\\img\\a.png"), ("file:///C:/a%20b.png", "C:/a b.png"),
                          ("file://localhost/C:/a.png", "C:/a.png"), ("file:/C:/a.png", "C:/a.png")):
            self.assertEqual(file_url_path(url, windows=True), path, url)
        for url in ("file://host/share/a.png", "file://1.2.3.4/a.png"):
            with self.assertRaisesRegex(ValueError, "another host"):
                file_url_path(url, windows=True)

    def test_posix_file_urls(self):
        for url, path in (("file:///tmp/a.png", "/tmp/a.png"), ("file:/tmp/a.png", "/tmp/a.png"),
                          ("file://localhost/tmp/a.png", "/tmp/a.png"), ("file:///tmp/a%20b.png", "/tmp/a b.png"),
                          ("file:///tmp/100%.png", "/tmp/100%.png")):
            self.assertEqual(file_url_path(url, windows=False), path, url)
        for url in ("file://host/a.png", "file://C:/a.png"):
            with self.assertRaises(ValueError):
                file_url_path(url, windows=False)

    def test_a_windows_form_never_reaches_the_read(self):
        allowed = remote(dirs=(tempfile.gettempdir(),))
        with mock.patch.object(os.path, "isabs", return_value=True), \
                mock.patch.object(image_source, "_open_under", side_effect=AssertionError("opened")):
            for path in ("\\\\host\\share\\a.png", "C:\\img\\a.png:stream", "C:\\img\\CON"):
                with self.assertRaisesRegex(ImageRefused, POLICY):
                    image_source._read_allowed_file(path, allowed, windows=True)


class Leaks(ImageServer):
    """What a refused client learns, and what reaches the log."""
    peer = (("203.0.113.9", 1),)
    SIGNED = "user:pw@images.example/private/a.png?X-Amz-Signature=SIGSECRET&token=SIGSECRET#SIGSECRET"

    def logged(self, *a, **kw):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            reply = self.chat(*a, **kw)
        return reply, out.getvalue()

    def test_the_log_holds_no_query_credentials_or_path(self):
        self.start()
        for source in (f"https://{self.SIGNED}", "https://images.example/private/a.png?sig=SIGSECRET"):
            reply, text = self.logged(source)
            self.assertEqual(reply[0], 400)
            for leak in ("SIGSECRET", "user:pw", "private", "a.png"):
                self.assertNotIn(leak, text)
                self.assertNotIn(leak, reply[1])
            self.assertIn("kind=url", text)
        self.assertIn("images.example", text)
        _, text = self.logged("/home/someone/private/SIGSECRET.png")
        self.assertNotIn("SIGSECRET", text)
        self.assertNotIn("private", text)
        self.assertIn("kind=path", text)

    def test_an_allowed_hosts_failures_log_the_host_alone(self):
        with Web() as web:
            self.svc.image_sources = image_sources_of((f"127.0.0.1:{web.port}",))
            self.start()
            for path in ("/nothing?sig=SIGSECRET", "/code/302?sig=SIGSECRET", "/big?sig=SIGSECRET"):
                with mock.patch.object(image_source, "IMAGE_MAX_BYTES", 1 << 20):
                    reply, text = self.logged(web.url(path))
                self.assertEqual(reply[0], 400)
                self.assertNotIn("SIGSECRET", text)
                self.assertNotIn("SIGSECRET", reply[1])
                self.assertIn("127.0.0.1", text)

    def test_a_local_clients_failures_tell_it_but_not_the_log(self):
        self.start(peer=(("127.0.0.1", 1),))
        with Web() as web:
            for source in (web.url("/nothing?sig=SIGSECRET"), "/no/such/SIGSECRET.png",
                           f"http://u:SIGSECRET@127.0.0.1:{web.port}/nothing"):
                reply, text = self.logged(source)
                self.assertEqual(reply[0], 400)
                self.assertIn("SIGSECRET", reply[1])             # its own request
                self.assertNotIn("SIGSECRET", text)
                self.assertEqual(text.count("\n"), 1)

    def test_a_remote_answer_says_nothing_about_the_file(self):
        self.start()
        secret = self.tmp / "secret-name"
        secret.write_bytes(b"TOP-SECRET")
        a = self.chat(str(secret))
        b = self.chat(str(self.tmp / "no-such-name"))
        c = self.chat("/etc/shadow")
        self.assertEqual(a, b)
        self.assertEqual(a, c)
        self.assertEqual(a[0], 400)
        self.assertRefused(a, "--image-dir")
        for leak in ("secret-name", "TOP-SECRET", str(self.tmp), "exist"):
            self.assertNotIn(leak, a[1])

    def test_with_a_directory_set_the_answer_does_not_ask_to_set_one(self):
        secret = self.tmp / "elsewhere"
        secret.mkdir()
        (secret / "real.png").write_bytes(PNG)
        allowed = self.tmp / "allowed"
        allowed.mkdir()
        self.svc.image_sources = image_sources_of((), (str(allowed),))
        self.start()
        reply = self.chat(str(secret / "real.png"))
        self.assertRefused(reply, "not a file under the directories allowed with --image-dir")
        self.assertNotIn("needs --image-dir", reply[1])
        self.assertNotIn(str(allowed), reply[1])
        self.assertEqual(reply, self.chat(str(secret / "missing.png")))     # exists or not
        self.assertEqual(reply, self.chat(str(allowed / "missing.png")))    # inside or not

    def test_with_a_host_set_the_answer_does_not_ask_to_set_one(self):
        self.svc.image_sources = image_sources_of(("images.example",))
        self.start()
        reply = self.chat("https://other.example/a.png")
        self.assertRefused(reply, "not among those allowed with --image-url-host")
        self.assertNotIn("needs --image-url-host", reply[1])
        self.assertNotIn("images.example", reply[1])
        self.assertEqual(reply, self.chat("http://10.1.2.3:8000/x.png"))

    def test_with_nothing_set_the_answer_names_the_flag_to_set(self):
        self.start()
        self.assertRefused(self.chat("/etc/passwd"), "a file path needs --image-dir on the server")
        self.assertRefused(self.chat("https://other.example/a.png"), "needs --image-url-host HOST on the server")

    def test_a_remote_answer_says_nothing_about_a_network(self):
        self.start()
        a = self.chat("http://10.1.2.3:8000/x.png")
        self.assertEqual(a, self.chat("https://images.example/a.png"))
        self.assertRefused(a, "--image-url-host")
        self.assertNotIn("10.1.2.3", a[1])

    def test_an_allowed_host_that_is_down(self):
        with mock.patch.object(image_source.socket, "getaddrinfo", resolver(OSError("internal-dns.corp says no"))):
            self.svc.image_sources = image_sources_of(("images.example",))
            self.start()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                reply = self.chat("http://images.example/a.png")
        self.assertEqual(reply[0], 400)
        self.assertIn("could not be fetched", reply[1])
        self.assertNotIn("internal-dns", reply[1])
        self.assertIn("internal-dns", out.getvalue())           # the operator's log has the reason

    def test_a_private_answer_is_not_told(self):
        with mock.patch.object(image_source.socket, "getaddrinfo", resolver(["10.9.8.7"])):
            self.svc.image_sources = image_sources_of(("images.example",))
            self.start()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                reply = self.chat("http://images.example/a.png")
        self.assertIn("non-public", reply[1])
        self.assertNotIn("10.9.8.7", reply[1])
        self.assertNotIn("10.9.8.7", out.getvalue())
        self.assertIn("non-public", out.getvalue())

    def test_the_log_line_is_one_escaped_line(self):
        self.start()
        evil = "/x\n[server] error: forged line\x1b[31m\r\u2028"
        for source in (evil, "http://evil.test/\n[server] forged\x1b[31m", "file:///x\n[server] forged", "http://h\x1b[0m/"):
            with self.subTest(source=source):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    reply = self.chat(source)
                self.assertEqual(reply[0], 400)
                text = out.getvalue()
                self.assertEqual(text.count("\n"), 1, text)
                self.assertEqual(sum(line.startswith("[server]") for line in text.splitlines()), 1)
                self.assertNotIn("\x1b", text)
                self.assertNotIn("\r", text)
                self.assertNotIn("\u2028", text)
                self.assertIn("peer='203.0.113.9'", text)

    @posix_only
    def test_a_local_error_is_escaped_too(self):
        out = io.StringIO()
        self.start(peer=(("127.0.0.1", 1),))
        with contextlib.redirect_stdout(out):
            reply = self.chat("/no/such\n[server] forged\x1b[31m")
        self.assertIn("does not exist", reply[1])
        self.assertEqual(out.getvalue().count("\n"), 1)
        self.assertNotIn("\x1b", out.getvalue())

    def test_a_lone_surrogate_does_not_break_the_answer(self):
        self.start()
        for source in ("/x/\ud800.png", "http://images.example/\ud800", "file:///\ud800"):
            reply = self.chat(source)
            self.assertRefused(reply)
        self.start(peer=(("127.0.0.1", 1),))
        self.assertEqual(self.chat("/x/\ud800.png")[0], 400)

    def test_the_responses_api_says_it_is_policy(self):
        self.start()
        reply = self.post("/v1/responses", frontends("/etc/passwd")["responses string"][1])
        self.assertEqual(reply[0], 400)
        error = json.loads(reply[1])["error"]
        self.assertIn(POLICY, error["message"])
        self.assertNotEqual(error.get("code"), "context_length_exceeded")

    def test_allowed_dir_flows_through_a_real_handler(self):
        self.svc.image_sources = image_sources_of((), (str(self.tmp),))
        self.start()
        self.assertReadIt(self.chat(str(self.image)))
        self.vision.got.clear()
        self.assertRefused(self.chat("/etc/passwd"), "--image-dir")

    def test_allowed_host_flows_through_a_real_handler(self):
        with Web() as web:
            self.svc.image_sources = image_sources_of((f"127.0.0.1:{web.port}",))
            self.start()
            self.assertReadIt(self.chat(web.url("/a.png")))
            self.vision.got.clear()
            self.assertRefused(self.chat(web.url("/code/302")), "--image-url-host", "redirect")


class Options(unittest.TestCase):
    def parse(self, *words):
        return model_settings(build_parser(), ["--mock-engine", *words])[0][0]

    def test_flags(self):
        a = self.parse("--image-url-host", "a.example", "--image-url-host", "b.example:81", "--image-dir", "/tmp")
        self.assertEqual(a.image_url_host, ["a.example", "b.example:81"])
        self.assertEqual(a.image_dir, ["/tmp"])
        self.assertEqual(self.parse().image_url_host, [])
        self.assertEqual(self.parse().image_dir, [])

    def test_bad_flags(self):
        for words in (("--image-url-host", "https://a.example/x"), ("--image-url-host", "*.a.example"),
                      ("--image-url-host", "a.example:http")):
            with self.subTest(words=words), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.parse(*words)

    @posix_only
    def test_config_keys(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d, "c.json")
            cfg.write_text(json.dumps({"models": [{"model": "m"}], "server": {"image-url-host": ["a.example", "b.example:81"], "image_dir": ["pics", "/abs"]}}))
            a = self.parse("--config", str(cfg))
            self.assertEqual(a.image_url_host, ["a.example", "b.example:81"])
            self.assertEqual(a.image_dir, [str(Path(d).resolve() / "pics"), "/abs"])

    def test_a_missing_directory(self):
        with self.assertRaisesRegex(ValueError, "--image-dir no-such-dir-here: not a directory"):
            image_sources_of((), ("no-such-dir-here",))

    def test_directory_is_resolved(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(image_sources_of((), (d,)).dirs, (os.path.realpath(d),))

    def test_remote_only_flag_and_key(self):
        self.assertTrue(self.parse("--image-remote-only").image_remote_only)
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d, "c.json")
            cfg.write_text(json.dumps({"models": [{"model": "m"}], "server": {"image-remote-only": True}}))
            self.assertTrue(self.parse("--config", str(cfg)).image_remote_only)
            cfg.write_text(json.dumps({"models": [{"model": "m"}], "server": {"image_remote_only": False}}))
            self.assertFalse(self.parse("--config", str(cfg)).image_remote_only)

    def test_a_listener_is_ipv4(self):
        # the docs promise no IPv6 listener, and a peer of any family is judged the same
        self.assertEqual(Server.address_family, socket.AF_INET)
        page = (ROOT / "docs/configuration/image-sources.md").read_text()
        self.assertNotIn("::1", page)

    def test_help_and_docs_name_them(self):
        text = build_parser().format_help()
        doc = (ROOT / "docs/configuration/index.md").read_text()
        page = (ROOT / "docs/configuration/image-sources.md").read_text()
        for name in ("image-url-host", "image-dir", "image-remote-only"):
            self.assertIn("--" + name, text)
            self.assertIn("`" + name + "`", doc)
            self.assertIn("--" + name, page)

    def test_the_default_policy_allows_nothing(self):
        s = ImageSources()
        self.assertFalse(s.local)
        self.assertEqual((s.url_hosts, s.dirs), ((), ()))
