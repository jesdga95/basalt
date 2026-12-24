"""The models page's downloads: the pack Hugging Face lists for a model, streamed with progress (a local fake origin).

The fake origin answers Range requests, so the pause and resume paths run against the real streaming code: a paused
download keeps its .part, and a later resume (or a later start) asks for the rest with Range.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.pack_download import DownloadError, Manager, pick_pack, repo_path  # noqa: E402


class FakeHF(ThreadingHTTPServer):
    daemon_threads = True
    ranges: list = []                      # (path, Range header) of every resolve request that asked for one
    redirect_to = ""                       # where /x/Redirect-Basalt/resolve/main/ sends the download


class FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _json(self, rows):
        body = json.dumps(rows).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self, body, declared=None, slow=False):
        header = self.headers.get("Range")
        start = None
        if header and header.startswith("bytes="):
            try:
                start = int(header[len("bytes="):].split("-", 1)[0])
            except ValueError:
                start = None
        if start is not None:
            FakeHF.ranges.append((self.path, header))
            if start >= len(body):
                self.send_response(416)
                self.send_header("Content-Range", "bytes */" + str(len(body)))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            rest = body[start:]
            self.send_response(206)
            self.send_header("Content-Range", "bytes " + str(start) + "-" + str(len(body) - 1) + "/" + str(len(body)))
            self.send_header("Content-Length", str(len(rest)))
            self.end_headers()
            if slow:
                for i in range(0, len(rest), 65536):
                    self.wfile.write(rest[i:i + 65536])
                    self.wfile.flush()
                    time.sleep(0.02)
            else:
                self.wfile.write(rest)
                self.wfile.flush()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(declared if declared is not None else len(body)))
        self.end_headers()
        if slow:
            for i in range(0, len(body), 65536):
                self.wfile.write(body[i:i + 65536])
                self.wfile.flush()
                time.sleep(0.02)
        else:
            self.wfile.write(body)
            self.wfile.flush()

    def _slow(self):
        self.send_response(200)
        self.send_header("Content-Length", str(1 << 30))
        self.end_headers()
        chunk = b"s" * 65536
        try:
            for _ in range(400):
                self.wfile.write(chunk)
                self.wfile.flush()
                time.sleep(0.02)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        url = self.path
        if url.startswith("/api/models/x/Alpha-Basalt/tree/main"):
            return self._json([{"type": "file", "path": "README.md", "size": 10},
                               {"type": "file", "path": "Alpha-Model-NVFP4.basalt", "size": 4096}])
        if url.startswith("/api/models/y/Multi-Basalt/tree/main"):
            return self._json([{"type": "file", "path": "Multi-7B-NVFP4.basalt", "size": 100},
                               {"type": "file", "path": "Multi-7B-MXFP4.basalt", "size": 200}])
        if url.startswith("/api/models/x/Slow-Basalt/tree/main"):
            return self._json([{"type": "file", "path": "Slow-Model.basalt", "size": 1 << 30}])
        if url.startswith("/api/models/x/Broken-Basalt/tree/main"):
            return self._json([{"type": "file", "path": "Broken-Model.basalt", "size": 100000}])
        if url.startswith("/api/models/x/Range-Basalt/tree/main"):
            return self._json([{"type": "file", "path": "Range-Model.basalt", "size": 4194304}])
        if url.startswith("/api/models/x/NoRange-Basalt/tree/main"):
            return self._json([{"type": "file", "path": "NoRange-Model.basalt", "size": 4096}])
        if url.startswith("/api/models/x/NoSize-Basalt/tree/main"):
            return self._json([{"type": "file", "path": "NoSize-Model.basalt"}])
        if url.startswith("/api/models/x/Redirect-Basalt/tree/main"):
            return self._json([{"type": "file", "path": "Redirect-Model.basalt", "size": 2}])
        if url.startswith("/api/models/missing/tree/main"):
            self.send_error(404)
            return
        if url.startswith("/x/Alpha-Basalt/resolve/main/"):
            return self._body(b"a" * 4096)
        if url.startswith("/x/Slow-Basalt/resolve/main/"):
            return self._slow()
        if url.startswith("/x/Broken-Basalt/resolve/main/"):
            return self._body(b"b" * 10, declared=100000)
        if url.startswith("/x/Range-Basalt/resolve/main/"):
            return self._body(b"r" * 4194304, slow=True)
        if url.startswith("/x/NoRange-Basalt/resolve/main/"):
            return self._body(b"n" * 4096)
        if url.startswith("/x/NoSize-Basalt/resolve/main/"):
            return self._body(b"z" * 4096)
        if url.startswith("/x/Redirect-Basalt/resolve/main/"):
            self.send_response(302)
            self.send_header("Location", FakeHF.redirect_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_error(404)


def wait_state(mgr, model, states, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        rec = mgr.snapshot().get(model)
        if rec and rec["state"] in states:
            return rec
        time.sleep(0.02)
    raise AssertionError(str(model) + " never reached " + str(states) + ": " + str(mgr.snapshot().get(model)))


def wait_until(what, check, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError(what + " never happened")


class FakeOrigin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = FakeHF(("127.0.0.1", 0), FakeHandler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = "http://127.0.0.1:" + str(cls.server.server_address[1])
        cls.previous = os.environ.get("BASALT_HF_BASE")
        os.environ["BASALT_HF_BASE"] = cls.base

    @classmethod
    def tearDownClass(cls):
        if cls.previous is None:
            os.environ.pop("BASALT_HF_BASE", None)
        else:
            os.environ["BASALT_HF_BASE"] = cls.previous
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeHF.ranges = []

    def test_repo_path_reads_a_hugging_face_url(self):
        self.assertEqual(repo_path("https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt"),
                         "jesdga/Qwen4-35B-A3B-Basalt")
        self.assertEqual(repo_path("https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt"),
                         "florian862-art/ERNIE-5.5-Flash-Preview-Basalt")
        self.assertIsNone(repo_path("https://example.com/a/b"))
        self.assertIsNone(repo_path(None))

    def test_pick_pack_takes_the_one_whose_name_belongs(self):
        self.assertEqual(pick_pack("x/Alpha-Basalt", "Alpha-Model"), ("Alpha-Model-NVFP4.basalt", 4096))

    def test_pick_pack_prefers_the_closest_name(self):
        self.assertEqual(pick_pack("y/Multi-Basalt", "Multi-7B"), ("Multi-7B-MXFP4.basalt", 200))

    def test_a_missing_repository_is_404(self):
        with self.assertRaises(DownloadError) as e:
            pick_pack("missing", "Alpha-Model")
        self.assertEqual(e.exception.status, 404)

    def test_a_download_streams_to_the_target_and_renames_it(self):
        mgr = Manager()
        with tempfile.TemporaryDirectory() as tmp:
            started = mgr.start("Alpha-Model", "x/Alpha-Basalt", tmp)
            self.assertEqual(started["file"], "Alpha-Model-NVFP4.basalt")
            rec = wait_state(mgr, "Alpha-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "done")
            self.assertEqual(rec["done"], 4096)
            self.assertEqual((Path(tmp) / "Alpha-Model-NVFP4.basalt").read_bytes(), b"a" * 4096)
            self.assertFalse((Path(tmp) / "Alpha-Model-NVFP4.basalt.part").exists())

    def test_a_failed_download_keeps_the_part_for_a_resume(self):
        mgr = Manager()
        with tempfile.TemporaryDirectory() as tmp:
            mgr.start("Broken-Model", "x/Broken-Basalt", tmp)
            rec = wait_state(mgr, "Broken-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "failed")
            self.assertIn("ended at 10 of 100000", rec["error"] or "")
            part = Path(tmp) / "Broken-Model.basalt.part"
            self.assertEqual(part.read_bytes(), b"b" * 10)
            self.assertFalse((Path(tmp) / "Broken-Model.basalt").exists())

    def test_cancel_stops_the_stream_and_drops_the_part_file(self):
        mgr = Manager()
        with tempfile.TemporaryDirectory() as tmp:
            mgr.start("Slow-Model", "x/Slow-Basalt", tmp)
            wait_state(mgr, "Slow-Model", ("downloading",))
            self.assertTrue(mgr.cancel("Slow-Model"))
            rec = wait_state(mgr, "Slow-Model", ("cancelled", "failed", "done"))
            self.assertEqual(rec["state"], "cancelled")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_one_download_at_a_time(self):
        mgr = Manager()
        with tempfile.TemporaryDirectory() as tmp:
            mgr.start("Slow-Model", "x/Slow-Basalt", tmp)
            try:
                with self.assertRaises(DownloadError) as e:
                    mgr.start("Alpha-Model", "x/Alpha-Basalt", tmp)
                self.assertEqual(e.exception.status, 409)
            finally:
                mgr.cancel("Slow-Model")
                wait_state(mgr, "Slow-Model", ("cancelled", "failed", "done"))

    def test_pause_keeps_the_part_and_resume_finishes_it(self):
        mgr = Manager()
        with tempfile.TemporaryDirectory() as tmp:
            mgr.start("Range-Model", "x/Range-Basalt", tmp)
            wait_until("the stream to have read some bytes",
                       lambda: (mgr.snapshot().get("Range-Model") or {}).get("done", 0) >= 2 * (1 << 20))
            self.assertTrue(mgr.pause("Range-Model"))
            rec = wait_state(mgr, "Range-Model", ("paused", "failed", "done"))
            self.assertEqual(rec["state"], "paused")
            part = Path(tmp) / "Range-Model.basalt.part"
            self.assertTrue(part.is_file())
            self.assertEqual(part.stat().st_size, rec["done"])
            self.assertLess(part.stat().st_size, 4194304)
            self.assertTrue(mgr.resume("Range-Model"))
            rec = wait_state(mgr, "Range-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "done")
            self.assertEqual(rec["done"], 4194304)
            self.assertEqual((Path(tmp) / "Range-Model.basalt").read_bytes(), b"r" * 4194304)
            self.assertFalse(part.exists())
            self.assertTrue(any("bytes=" in (header or "") for _, header in FakeHF.ranges))
            self.assertFalse(mgr.pause("Range-Model"))
            self.assertFalse(mgr.resume("Range-Model"))

    def test_a_later_start_continues_a_part_left_by_an_earlier_run(self):
        mgr = Manager()
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "Alpha-Model-NVFP4.basalt.part"
            part.write_bytes(b"a" * 1000)
            mgr.start("Alpha-Model", "x/Alpha-Basalt", tmp)
            rec = wait_state(mgr, "Alpha-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "done")
            self.assertEqual((Path(tmp) / "Alpha-Model-NVFP4.basalt").read_bytes(), b"a" * 4096)
            self.assertTrue(any(header and "bytes=1000-" in header for _, header in FakeHF.ranges))

    def test_a_complete_part_is_renamed_without_downloading(self):
        mgr = Manager()
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "NoSize-Model.basalt.part"
            part.write_bytes(b"z" * 4096)
            mgr.start("NoSize-Model", "x/NoSize-Basalt", tmp)
            rec = wait_state(mgr, "NoSize-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "done")
            self.assertEqual((Path(tmp) / "NoSize-Model.basalt").read_bytes(), b"z" * 4096)
            self.assertFalse(part.exists())

    def test_an_origin_without_range_restarts_from_zero(self):
        mgr = Manager()
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "NoRange-Model.basalt.part"
            part.write_bytes(b"n" * 100)
            mgr.start("NoRange-Model", "x/NoRange-Basalt", tmp)
            rec = wait_state(mgr, "NoRange-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "done")
            self.assertEqual((Path(tmp) / "NoRange-Model.basalt").read_bytes(), b"n" * 4096)

    def test_a_416_on_a_stale_part_restarts_instead_of_promoting_it(self):
        # the part is longer than what the origin has, so its Range asks for a 416: a stale part must be dropped and
        # the download restarted, not renamed over the pack
        mgr = Manager()
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "NoSize-Model.basalt.part"
            part.write_bytes(b"stale!" * 1000)                    # 5000 bytes, past the origin's 4096
            mgr.start("NoSize-Model", "x/NoSize-Basalt", tmp)
            rec = wait_state(mgr, "NoSize-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "done")
            self.assertEqual((Path(tmp) / "NoSize-Model.basalt").read_bytes(), b"z" * 4096)

    def test_the_token_is_not_carried_to_another_host_on_a_redirect(self):
        seen: dict = {}

        class Echo(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                seen["auth"] = self.headers.get("Authorization")
                body = b"ok"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        echo = FakeHF(("127.0.0.1", 0), Echo)
        threading.Thread(target=echo.serve_forever, daemon=True).start()
        self.addCleanup(echo.shutdown)
        self.addCleanup(echo.server_close)
        FakeHF.redirect_to = f"http://127.0.0.1:{echo.server_address[1]}/pack"
        self.addCleanup(setattr, FakeHF, "redirect_to", "")
        previous = os.environ.get("HF_TOKEN")
        os.environ["HF_TOKEN"] = "t0k3n"
        self.addCleanup(lambda: os.environ.__setitem__("HF_TOKEN", previous) if previous else os.environ.pop("HF_TOKEN", None))
        mgr = Manager()
        with tempfile.TemporaryDirectory() as tmp:
            mgr.start("Redirect-Model", "x/Redirect-Basalt", tmp)
            rec = wait_state(mgr, "Redirect-Model", ("done", "failed"))
            self.assertEqual(rec["state"], "done")
            self.assertEqual((Path(tmp) / "Redirect-Model.basalt").read_bytes(), b"ok")
        self.assertIsNone(seen.get("auth"))


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=2048)
        cls.svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = "http://127.0.0.1:" + str(cls.httpd.server_address[1])

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _post(self, path, body, content_type="application/json"):
        data = json.dumps(body).encode() if not isinstance(body, bytes) else body
        req = urllib.request.Request(self.base + path, data=data, method="POST",
                                     headers={"Content-Type": content_type, "Origin": self.base,
                                              "Sec-Fetch-Site": "same-origin"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_the_downloads_route_is_empty_before_any_download(self):
        with urllib.request.urlopen(self.base + "/api/model-catalog/downloads", timeout=30) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(json.loads(r.read()), {"downloads": {}})

    def test_an_unknown_model_is_404(self):
        code, body = self._post("/api/model-catalog/download", {"model": "No-Such-Model"})
        self.assertEqual(code, 404)
        self.assertIn("No-Such-Model", body["error"]["message"])

    def test_a_model_without_a_published_pack_is_400(self):
        code, body = self._post("/api/model-catalog/download", {"model": "GLM-5.3-Flash"})
        self.assertEqual(code, 400)
        self.assertIn("no published pack", body["error"]["message"])

    def test_a_cancel_needs_a_running_download(self):
        code, body = self._post("/api/model-catalog/download/cancel", {"model": "Alpha-Model"})
        self.assertEqual(code, 409)

    def test_a_pause_needs_a_running_download(self):
        code, body = self._post("/api/model-catalog/download/pause", {"model": "Alpha-Model"})
        self.assertEqual(code, 409)
        self.assertIn("no download", body["error"]["message"])

    def test_a_resume_needs_a_paused_download(self):
        code, body = self._post("/api/model-catalog/download/resume", {"model": "Alpha-Model"})
        self.assertEqual(code, 409)
        self.assertIn("no paused download", body["error"]["message"])

    def test_a_download_needs_a_json_body(self):
        code, _ = self._post("/api/model-catalog/download", b"model=Alpha", content_type="text/plain")
        self.assertEqual(code, 415)


if __name__ == "__main__":
    unittest.main()
