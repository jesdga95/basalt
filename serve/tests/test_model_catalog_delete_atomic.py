"""The models page deletes a pack's config entries in one save: a validation or write failure leaves them all in place."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class DeleteAtomic(unittest.TestCase):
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

    def _with_aliases(self, name):
        from serve.config_edit import ConfigEditor
        shared = self.httpd.router.shared
        keep = Path(self.tmp.name) / f"{name}-Keep.basalt"
        pack = Path(self.tmp.name) / f"{name}-Pack.basalt"
        keep.write_bytes(b"k" * 10)
        pack.write_bytes(b"x" * 10)
        models = [{"model": str(keep), "alias": f"{name}-keep"},
                  {"model": str(pack), "alias": f"{name}-a"}, {"model": str(pack), "alias": f"{name}-b"}]
        config = Path(self.tmp.name) / f"config-{name}.json"
        config.write_text(json.dumps({"version": 2, "models": models}) + "\n", encoding="utf-8")
        old = (getattr(shared, "config_editor", None), getattr(shared, "config_entries", None),
               getattr(shared, "config_dir", None))
        shared.config_editor = ConfigEditor(str(config), ["--mock-engine", "--config", str(config)], None, lambda: [])
        shared.config_entries = models
        shared.config_dir = self.tmp.name
        return config, pack, shared, old

    def _restore(self, shared, old):
        for attr, value in zip(("config_editor", "config_entries", "config_dir"), old):
            if value is None:
                shared.__dict__.pop(attr, None)
            else:
                setattr(shared, attr, value)

    def test_deleting_a_pack_with_two_aliases_writes_the_config_once(self):
        from serve.config_edit import ConfigEditor
        config, pack, shared, old = self._with_aliases("OneWrite")
        write = ConfigEditor.write
        calls = []

        def counted(self, new, revision):
            calls.append(new)
            return write(self, new, revision)

        try:
            with mock.patch.object(ConfigEditor, "write", counted):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertEqual(len(calls), 1, "both config entries leave in one atomic write")
            self.assertEqual(json.loads(config.read_text(encoding="utf-8"))["models"],
                             [{"model": str(pack.parent / "OneWrite-Keep.basalt"), "alias": "OneWrite-keep"}])
            self.assertFalse(pack.exists())
        finally:
            self._restore(shared, old)

    def test_a_validation_failure_leaves_both_aliases_and_the_pack(self):
        from serve.config_edit import ConfigEditor
        config, pack, shared, old = self._with_aliases("LateFail")
        router = self.httpd.router
        front = router.front
        original, before = config.read_text(encoding="utf-8"), config.read_bytes()
        check = ConfigEditor._check_start

        def refuse_both(self, text, files):
            if '"LateFail-a"' not in text and '"LateFail-b"' not in text:
                raise ValueError("both names of the pack cannot leave together")
            return check(self, text, files)

        try:
            with mock.patch.object(ConfigEditor, "_check_start", refuse_both):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 400, body)
            self.assertIn("cannot leave together", body["error"]["message"])
            self.assertEqual(config.read_text(encoding="utf-8"), original)
            self.assertEqual(config.read_bytes(), before)
            self.assertTrue(pack.exists())
            self.assertNotIn(front, router._deleted)
            self.assertNotIn(front, router._deleting)
        finally:
            router._deleted.discard(front)
            router._deleting.discard(front)
            self._restore(shared, old)

    def test_a_failed_write_changes_neither_the_config_nor_the_pack(self):
        from serve.config_edit import ConfigEditor
        config, pack, shared, old = self._with_aliases("WriteFail")
        router = self.httpd.router
        front = router.front
        original = config.read_text(encoding="utf-8")
        try:
            with mock.patch.object(ConfigEditor, "write", side_effect=OSError(28, "No space left on device")):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 500, body)
            self.assertIn("config file can't be written", body["error"]["message"])
            self.assertEqual(config.read_text(encoding="utf-8"), original)
            self.assertTrue(pack.exists())
            self.assertNotIn(front, router._deleted)
            self.assertNotIn(front, router._deleting)
            status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertFalse(pack.exists())
            self.assertEqual(json.loads(config.read_text(encoding="utf-8"))["models"],
                             [{"model": str(pack.parent / "WriteFail-Keep.basalt"), "alias": "WriteFail-keep"}])
        finally:
            router._deleted.discard(front)
            router._deleting.discard(front)
            self._restore(shared, old)


if __name__ == "__main__":
    unittest.main()
