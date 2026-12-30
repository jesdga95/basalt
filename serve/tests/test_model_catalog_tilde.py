"""The models page resolves a ~ config path the way the config loader does."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class TildePath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=2048)
        cls.httpd = serve(Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")), port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.tmp = tempfile.TemporaryDirectory()
        cls.httpd.router.shared.settings_file = str(Path(cls.tmp.name) / "serve-settings.json")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def _post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Origin": self.base,
                                              "Sec-Fetch-Site": "same-origin"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def _use(self, shared, config, models, folder):
        from serve.config_edit import ConfigEditor
        old = (getattr(shared, "config_editor", None), getattr(shared, "config_entries", None),
               getattr(shared, "config_dir", None), getattr(shared, "model_dir", None))
        shared.config_editor = ConfigEditor(str(config), ["--mock-engine", "--config", str(config)], None, lambda: [])
        shared.config_entries = models
        shared.config_dir = str(folder)
        shared.model_dir = Path(folder)       # the catalog folder is the pack folder, as in the report
        return old

    def _restore(self, shared, old):
        for name, value in zip(("config_editor", "config_entries", "config_dir", "model_dir"), old):
            if value is None:
                shared.__dict__.pop(name, None)
            else:
                setattr(shared, name, value)

    def test_a_pack_named_through_tilde_is_the_only_model_and_stays(self):
        router = self.httpd.router
        shared, front = router.shared, router.front
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            pack = home / "Tilde-Only.basalt"
            pack.write_bytes(b"t" * 10)
            config = home / "config.json"
            models = [{"model": "~/Tilde-Only.basalt", "alias": "tilde-only"}]
            config.write_text(json.dumps({"version": 2, "models": models}) + "\n", encoding="utf-8")
            before = config.read_text(encoding="utf-8")
            with mock.patch.dict(os.environ, {"HOME": folder, "USERPROFILE": folder}):
                old = self._use(shared, config, models, home)
                try:
                    with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                        listed = json.loads(r.read())
                    rows = [p for p in listed["local"] if p["file"] == pack.name]
                    self.assertEqual([(p["alias"], p["path"]) for p in rows], [("tilde-only", str(pack))])
                    status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
                    self.assertEqual(status, 400, body)
                    self.assertIn("this is the only model", body["error"]["message"])
                    self.assertTrue(pack.exists())
                    self.assertEqual(config.read_text(encoding="utf-8"), before)
                    self.assertNotIn(front, router._deleted)
                    self.assertNotIn(front, router._deleting)
                finally:
                    self._restore(shared, old)

    def test_a_tilde_alias_and_an_absolute_alias_are_removed_together(self):
        shared = self.httpd.router.shared
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            pack, keep = home / "Tilde-Share.basalt", home / "Keep-Tilde.basalt"
            pack.write_bytes(b"t" * 10)
            keep.write_bytes(b"k" * 10)
            config = home / "config.json"
            models = [{"model": "~/Tilde-Share.basalt", "alias": "tilde-share"},
                      {"model": str(pack), "alias": "abs-share"},
                      {"model": str(keep), "alias": "keep"}]
            config.write_text(json.dumps({"version": 2, "models": models}) + "\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"HOME": folder, "USERPROFILE": folder}):
                old = self._use(shared, config, models, home)
                try:
                    with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                        listed = json.loads(r.read())
                    rows = [p for p in listed["local"] if p["file"] == pack.name]
                    self.assertEqual(sorted((p["alias"], p["path"]) for p in rows),
                                     [("abs-share", str(pack)), ("tilde-share", str(pack))])
                    status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
                    self.assertEqual(status, 200, body)
                    self.assertFalse(pack.exists())
                    self.assertTrue(keep.exists())
                    saved = json.loads(config.read_text(encoding="utf-8"))["models"]
                    self.assertEqual(saved, [{"model": str(keep), "alias": "keep"}])
                    self.assertEqual(shared.config_entries, saved)
                    self.assertNotIn(pack.name, [p["file"] for p in body["local"]])
                    self.assertIn(keep.name, [p["file"] for p in body["local"]])
                finally:
                    self._restore(shared, old)


if __name__ == "__main__":
    unittest.main()
