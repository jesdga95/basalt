"""The upgrade routes through the real server: the snapshot, the download and its cancel, and who may ask."""
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import ROOT, upgrade
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_server import CTX, RecordingEngine
from serve.tests.test_upgrade import (OLD, NEW, PLATFORM, _FakeGitHub, make_archive, make_engine,
                                      publish, wait_for)
from serve.util.text import ByteTokenizer


class Routes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = _FakeGitHub()
        threading.Thread(target=cls.api.serve_forever, daemon=True).start()
        cls.env = mock.patch.dict(os.environ, {"BASALT_GITHUB_API": f"http://127.0.0.1:{cls.api.server_address[1]}",
                                               "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        cls.env.start()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.archive = Path(cls.tmp.name) / f"basalt-{NEW}-{PLATFORM}.tar.gz"

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.tmp.cleanup()
        cls.api.shutdown()
        cls.api.server_close()

    def setUp(self):
        self.api.delay = 0.0
        self.tree = Path(self.tmp.name) / self._testMethodName
        make_engine(self.tree / "bin" / "basalt", OLD)
        (self.tree / "serve").mkdir(parents=True)
        (self.tree / "serve" / "server.py").write_text("# the server\n", encoding="utf-8")
        (self.tree / "data").mkdir()
        (self.tree / "data" / "profiles").mkdir()
        (self.tree / "README.md").write_text("old\n", encoding="utf-8")
        publish(self.api, NEW, self.archive.name, make_archive(self.archive, NEW, NEW))
        self.manager = upgrade.Manager(self.tree, engine_bin=self.tree / "bin" / "basalt")
        tok = ByteTokenizer()
        self.svc = Service(RecordingEngine(tok, "hi", max_context=CTX), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(lambda: (self.httpd.shutdown(), self.httpd.server_close()))
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def req(self, method, path, body=None, headers=None):
        data = json.dumps(body if body is not None else {}).encode() if method == "POST" else None
        request = urllib.request.Request(self.base + path, data=data, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=15) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_the_check_and_the_snapshot(self):
        JSON = {"Content-Type": "application/json"}
        self.svc.upgrade = self.manager
        self.manager.check_now()
        code, snap = self.req("GET", "/api/upgrade")
        self.assertEqual(code, 200)
        self.assertEqual((snap["current"], snap["latest"], snap["available"]), (OLD, NEW, True))
        self.assertFalse(snap["source_tree"])
        self.assertEqual(snap["state"], "idle")
        self.assertNotIn("url", snap["asset"])            # the page downloads through this server, never from a URL

    def test_a_server_without_a_manager_says_so(self):
        code, body = self.req("GET", "/api/upgrade")
        self.assertEqual(code, 409)
        self.assertIn("unavailable", body["error"]["message"])
        code, body = self.req("POST", "/api/upgrade/download", {}, {"Content-Type": "application/json"})
        self.assertEqual(code, 409)
        self.assertIn("unavailable", body["error"]["message"])

    def test_the_download_runs_and_cancels_through_the_routes(self):
        self.svc.upgrade = self.manager
        self.manager.check_now()
        self.api.delay = 0.005                              # a squeeze of the pipe, so a cancel lands mid-download
        publish(self.api, NEW, self.archive.name, make_archive(self.archive, NEW, NEW, payload=os.urandom(4 << 20)))
        code, snap = self.req("POST", "/api/upgrade/download", {}, {"Content-Type": "application/json"})
        self.assertEqual(code, 200)
        self.assertIn(snap["state"], ("downloading", "installing"))
        end = time.time() + 15
        while self.manager.snapshot()["done"] == 0 and time.time() < end:
            time.sleep(0.02)
        self.assertGreater(self.manager.snapshot()["done"], 0)
        code, body = self.req("POST", "/api/upgrade/cancel", {}, {"Content-Type": "application/json"})
        self.assertEqual(code, 200)
        self.assertTrue(body["cancelled"])
        snap = wait_for(self.manager, ("idle", "failed"))
        self.assertEqual(snap["state"], "idle")
        self.assertEqual(snap["done"], 0)
        self.assertIn(OLD, (self.tree / "bin" / "basalt").read_text(encoding="utf-8"))

    def test_a_source_tree_is_refused_through_the_route(self):
        (self.tree / ".git").mkdir()
        self.svc.upgrade = self.manager
        self.manager.check_now()
        code, body = self.req("POST", "/api/upgrade/download", {}, {"Content-Type": "application/json"})
        self.assertEqual(code, 409)
        self.assertIn("source tree", body["error"]["message"])

    def test_a_json_body_and_the_server_origin_are_required(self):
        self.svc.upgrade = self.manager
        code, _ = self.req("POST", "/api/upgrade/download", {}, {"Content-Type": "text/plain"})
        self.assertEqual(code, 415)
        code, _ = self.req("POST", "/api/upgrade/download", {},
                           {"Content-Type": "application/json", "Origin": "http://evil.example.com"})
        self.assertEqual(code, 403)


if __name__ == "__main__":
    unittest.main()