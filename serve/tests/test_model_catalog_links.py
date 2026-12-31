"""The models page sees a pack through a symlinked folder once, and its delete guard keeps a served model safe."""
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


@unittest.skipIf(os.name == "nt", "symlinks need a right on Windows")
class SymlinkedFolder(unittest.TestCase):
    def setUp(self):
        from serve import model_catalog
        self.model_catalog = model_catalog
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.real = self.root / "real"
        self.real.mkdir()
        self.link = self.root / "link"
        self.link.symlink_to(self.real, target_is_directory=True)
        self.pack = self.real / "Link-Pack.basalt"
        self.pack.write_bytes(b"x" * 10)
        self.link_pack = self.link / self.pack.name
        self.docs = self.root / "docs.json"
        self.docs.write_text(json.dumps({"models": [
            {"id": "Link-Pack", "name": "Link Pack", "type": "dense", "maxContext": 1024,
             "input": ["text"], "maxGpus": 1, "expertsInRam": False, "pack": None, "guide": "x.md"}]}),
            encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_pack_is_listed_once_and_the_config_names_the_real_path_too(self):
        entries = [{"alias": "linked", "model": str(self.link_pack)}]
        out = self.model_catalog.catalog(entries, self.root, docs=self.docs, model_dir=self.real)
        row = out["models"][0]
        self.assertEqual([(p["alias"], p["path"], p["registered"]) for p in row["packs"]],
                         [("linked", str(self.link_pack), True)])
        self.assertEqual([p for p in out["local"] if p["file"] == self.pack.name], [])
        self.assertEqual(self.model_catalog.naming_entries(entries, self.root, self.pack), [0])
        self.assertEqual(self.model_catalog.pack_aliases(entries, self.root, self.pack), ["linked"])
        self.assertTrue(self.model_catalog.names_pack(entries, self.root, self.pack))
        found = self.model_catalog.pack_file(entries, self.root, None, self.pack)
        self.assertIsNotNone(found)
        self.assertEqual(found.resolve(), self.pack.resolve())

    def test_served_matches_follows_the_file_not_the_spelling(self):
        from serve.config_edit import served_matches
        other = self.root / "Other-Pack.basalt"
        other.write_bytes(b"o" * 10)
        entry = ("live", self.pack.name, str(self.link_pack))
        self.assertTrue(served_matches(entry, self.pack))
        self.assertFalse(served_matches(entry, other))
        alias = self.root / "Alias.basalt"
        alias.symlink_to(self.pack)
        self.assertTrue(served_matches(("aliased", alias.name, str(alias)), self.pack))
        missing = self.root / "gone" / "Same.basalt"
        self.assertTrue(served_matches(("gone", "Same.basalt", str(missing)), str(missing)))
        self.assertFalse(served_matches(("gone", "Same.basalt", str(missing)),
                                        str(self.root / "elsewhere" / "Same.basalt")))


@unittest.skipIf(os.name == "nt", "symlinks need a right on Windows")
class SymlinkDeleteGuard(unittest.TestCase):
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

    def _use(self, shared, config, models, folder, served):
        from serve.config_edit import ConfigEditor
        front = self.httpd.router.front
        old = (getattr(shared, "config_editor", None), getattr(shared, "config_entries", None),
               getattr(shared, "config_dir", None), getattr(shared, "model_dir", None),
               getattr(shared, "pack_leftovers", None), front.model)
        shared.config_editor = ConfigEditor(str(config), ["--mock-engine", "--config", str(config)], None,
                                            lambda: served)
        shared.config_entries = models
        shared.config_dir = str(folder)
        shared.model_dir = Path(folder)
        shared.pack_leftovers = set()
        return old

    def _restore(self, shared, old):
        router = self.httpd.router
        router.front.model = old[5]
        router._deleted.discard(router.front)
        router._deleting.discard(router.front)
        for name, value in zip(("config_editor", "config_entries", "config_dir", "model_dir", "pack_leftovers"), old[:5]):
            if value is None:
                shared.__dict__.pop(name, None)
            else:
                setattr(shared, name, value)

    def test_a_loaded_pack_is_guarded_through_the_symlinked_folder(self):
        router = self.httpd.router
        shared, front = router.shared, router.front
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real = root / "real"
            real.mkdir()
            link = root / "link"
            link.symlink_to(real, target_is_directory=True)
            pack, keep = real / "Linked-Loaded.basalt", real / "Linked-Keep.basalt"
            pack.write_bytes(b"p" * 10)
            keep.write_bytes(b"k" * 10)
            config = root / "config.json"
            models = [{"model": str(keep), "alias": "linked-keep"},
                      {"model": str(link / pack.name), "alias": "linked-loaded"}]
            config.write_text(json.dumps({"version": 2, "models": models}), encoding="utf-8")
            before = config.read_text(encoding="utf-8")
            old = self._use(shared, config, models, real,
                            [("linked-loaded", pack.name, str(link / pack.name))])
            front.model = "linked-loaded"
            try:
                with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                    listed = json.loads(r.read())
                rows = [p for p in listed["local"] + [p for m in listed["models"] for p in m["packs"]]
                        if p["file"] == pack.name]
                self.assertEqual([(p["alias"], p["path"], p["registered"]) for p in rows],
                                 [("linked-loaded", str(link / pack.name), True)])
                with mock.patch.object(front, "loaded", return_value=True):
                    status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
                self.assertEqual(status, 409, body)
                self.assertIn("linked-loaded is loaded", body["error"]["message"])
                self.assertTrue(pack.exists())
                self.assertEqual(config.read_text(encoding="utf-8"), before)
                self.assertNotIn(front, router._deleted)
                self.assertNotIn(front, router._deleting)
            finally:
                self._restore(shared, old)

    def test_a_served_pack_no_longer_in_the_config_is_still_guarded_by_its_startup_path(self):
        router = self.httpd.router
        shared, front = router.shared, router.front
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real = root / "real"
            real.mkdir()
            link = root / "link"
            link.symlink_to(real, target_is_directory=True)
            pack, keep = real / "Removed-Served.basalt", real / "Removed-Keep.basalt"
            pack.write_bytes(b"p" * 10)
            keep.write_bytes(b"k" * 10)
            config = root / "config.json"
            models = [{"model": str(keep), "alias": "removed-keep"}]
            config.write_text(json.dumps({"version": 2, "models": models}), encoding="utf-8")
            before = config.read_text(encoding="utf-8")
            old = self._use(shared, config, models, real,
                            [("removed-served", pack.name, str(link / pack.name))])
            front.model = "removed-served"
            try:
                with mock.patch.object(front, "loaded", return_value=True):
                    status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
                self.assertEqual(status, 409, body)
                self.assertIn("removed-served is loaded", body["error"]["message"])
                self.assertTrue(pack.exists())
                self.assertEqual(config.read_text(encoding="utf-8"), before)
                self.assertNotIn(front, router._deleted)
            finally:
                self._restore(shared, old)

    def test_deleting_through_the_real_path_removes_the_entry_that_names_the_symlink(self):
        router = self.httpd.router
        shared, front = router.shared, router.front
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real = root / "real"
            real.mkdir()
            link = root / "link"
            link.symlink_to(real, target_is_directory=True)
            pack, keep = real / "Linked-Off.basalt", real / "Linked-Off-Keep.basalt"
            pack.write_bytes(b"p" * 10)
            keep.write_bytes(b"k" * 10)
            config = root / "config.json"
            models = [{"model": str(keep), "alias": "linked-off-keep"},
                      {"model": str(link / pack.name), "alias": "linked-off"}]
            config.write_text(json.dumps({"version": 2, "models": models}), encoding="utf-8")
            old = self._use(shared, config, models, real,
                            [("linked-off", pack.name, str(link / pack.name))])
            front.model = "linked-off"
            try:
                with mock.patch.object(front, "loaded", return_value=False):
                    status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
                self.assertEqual(status, 200, body)
                self.assertFalse(pack.exists())
                saved = json.loads(config.read_text(encoding="utf-8"))["models"]
                self.assertEqual(saved, [{"model": str(keep), "alias": "linked-off-keep"}])
                self.assertEqual(shared.config_entries, saved)
                self.assertNotIn(pack.name, [p["file"] for p in body["local"]])
            finally:
                self._restore(shared, old)


if __name__ == "__main__":
    unittest.main()
