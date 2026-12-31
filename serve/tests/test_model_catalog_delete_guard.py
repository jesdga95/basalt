"""The models page delete guard: a served pack is matched by its full startup path, not just its file name."""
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


class DeleteGuard(unittest.TestCase):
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

    def test_a_delete_matches_the_served_pack_by_its_full_path(self):
        # Two folders hold a pack of the same name: only the configured one in "other-folder" is served. Deleting the
        # unregistered twin beside it must not claim (refuse or tombstone) the served model, loaded or not.
        from serve.config_edit import ConfigEditor
        router = self.httpd.router
        front, shared = router.front, router.shared
        keep = Path(self.tmp.name) / "Twin-Path-Keep.basalt"
        registered = Path(self.tmp.name) / "other-folder" / "Twin-Path.basalt"
        stray = Path(self.tmp.name) / "Twin-Path.basalt"
        registered.parent.mkdir(exist_ok=True)
        keep.write_bytes(b"k" * 10)
        registered.write_bytes(b"r" * 10)
        stray.write_bytes(b"s" * 10)
        config = Path(self.tmp.name) / "config-delete-guard.json"
        models = [{"model": str(keep), "alias": "twin-path-keep"},
                  {"model": str(registered), "alias": "twin-path-served"}]
        config.write_text(json.dumps({"version": 2, "models": models}) + "\n", encoding="utf-8")
        old = (getattr(shared, "config_editor", None), getattr(shared, "config_entries", None),
               getattr(shared, "config_dir", None), getattr(shared, "model_dir", None), front.model)
        shared.config_editor = ConfigEditor(str(config), ["--mock-engine", "--config", str(config)], None,
                                            lambda: [("twin-path-keep", keep.name, str(keep)),
                                                     ("twin-path-served", registered.name, str(registered))])
        shared.config_entries = models
        shared.config_dir = self.tmp.name
        shared.model_dir = registered.parent
        front.model = "twin-path-served"
        before = config.read_text(encoding="utf-8")
        try:
            status, body = self._post("/api/model-catalog/delete", {"path": str(stray)})
            self.assertEqual(status, 200, body)
            self.assertFalse(stray.exists())
            self.assertTrue(registered.exists())
            self.assertTrue(keep.exists())
            self.assertEqual(config.read_text(encoding="utf-8"), before)
            self.assertNotIn(front, router._deleted)
            stray.write_bytes(b"s" * 10)
            with mock.patch.object(front, "loaded", return_value=False):
                status, body = self._post("/api/model-catalog/delete", {"path": str(stray)})
            self.assertEqual(status, 200, body)
            self.assertFalse(stray.exists())
            self.assertTrue(registered.exists())
            self.assertEqual(config.read_text(encoding="utf-8"), before)
            self.assertNotIn(front, router._deleted, "the served model is not tombstoned for a file it does not use")
            self.assertNotIn(front, router._deleting)
        finally:
            router._deleted.discard(front)
            router._deleting.discard(front)
            front.model = old[4]
            for name, value in zip(("config_editor", "config_entries", "config_dir", "model_dir"), old[:4]):
                if value is None:
                    shared.__dict__.pop(name, None)
                else:
                    setattr(shared, name, value)

    def test_a_retargeted_alias_does_not_hold_the_model_running_another_pack(self):
        # alias "main" was started on old.basalt; a config edit now names new.basalt under that alias. Deleting the
        # new pack must not claim (refuse or tombstone) the running model that still serves the old one.
        from serve.config_edit import ConfigEditor
        router = self.httpd.router
        front, shared = router.front, router.shared
        keep = Path(self.tmp.name) / "Retarget-Keep.basalt"
        old_pack = Path(self.tmp.name) / "Retarget-Old.basalt"
        new_pack = Path(self.tmp.name) / "Retarget-New.basalt"
        for pack in (keep, old_pack, new_pack):
            pack.write_bytes(b"x" * 10)
        startup = [{"model": str(keep), "alias": "retarget-keep"},
                   {"model": str(old_pack), "alias": "retarget-main"}]
        live = [{"model": str(keep), "alias": "retarget-keep"},
                {"model": str(new_pack), "alias": "retarget-main"}]
        config = Path(self.tmp.name) / "config-retarget.json"
        config.write_text(json.dumps({"version": 2, "models": live}) + "\n", encoding="utf-8")
        old = (getattr(shared, "config_editor", None), getattr(shared, "config_entries", None),
               getattr(shared, "config_dir", None), getattr(shared, "model_dir", None), front.model)
        shared.config_editor = ConfigEditor(str(config), ["--mock-engine", "--config", str(config)], None,
                                            lambda: [("retarget-keep", keep.name, str(keep)),
                                                     ("retarget-main", old_pack.name, str(old_pack))])
        shared.config_entries = startup
        shared.config_dir = self.tmp.name
        shared.model_dir = Path(self.tmp.name)
        front.model = "retarget-main"
        try:
            with mock.patch.object(front, "loaded", return_value=True):
                status, body = self._post("/api/model-catalog/delete", {"path": str(new_pack)})
            self.assertEqual(status, 200, body)
            self.assertFalse(new_pack.exists())
            self.assertTrue(old_pack.exists(), "the pack the running model uses is untouched")
            self.assertTrue(keep.exists())
            saved = json.loads(config.read_text(encoding="utf-8"))["models"]
            self.assertEqual(saved, [startup[0]])
            self.assertNotIn(front, router._deleted, "the model still serving the old pack is not tombstoned")
            self.assertNotIn(front, router._deleting)
        finally:
            router._deleted.discard(front)
            router._deleting.discard(front)
            front.model = old[4]
            for name, value in zip(("config_editor", "config_entries", "config_dir", "model_dir"), old[:4]):
                if value is None:
                    shared.__dict__.pop(name, None)
                else:
                    setattr(shared, name, value)

    def test_the_leftover_folders_are_snapshotted_before_their_paths_are_built(self):
        from serve import handler_catalog
        shared = self.httpd.router.shared
        dirs = {"/leftover-one", "/leftover-two"}
        old = getattr(shared, "pack_leftovers", None)
        shared.pack_leftovers = dirs
        real_path = handler_catalog.Path

        def path_that_changes_the_set(value):
            dirs.add("/leftover-three")
            return real_path(value)

        routes = handler_catalog.catalog_routes(None, shared)()
        try:
            with mock.patch.object(handler_catalog, "Path", side_effect=path_that_changes_the_set):
                got = routes._leftover_dirs()
            self.assertEqual({str(p) for p in got}, {"/leftover-one", "/leftover-two"})
        finally:
            if old is None:
                shared.__dict__.pop("pack_leftovers", None)
            else:
                shared.pack_leftovers = old


if __name__ == "__main__":
    unittest.main()
