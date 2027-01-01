"""The models page after a failed pack deletion: the leftover folder stays in the page's settings across a restart,
and a configured pack whose file is gone can still have its config entry removed."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class Recovery(unittest.TestCase):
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

    def _config(self, name, models):
        """A config file holding `models` and an editor whose startup metadata names their packs."""
        from serve.config_edit import ConfigEditor
        shared = self.httpd.router.shared
        config = Path(self.tmp.name) / f"config-{name}.json"
        config.write_text(json.dumps({"version": 2, "models": models}) + "\n", encoding="utf-8")
        old = (getattr(shared, "config_editor", None), getattr(shared, "config_entries", None),
               getattr(shared, "config_dir", None), getattr(shared, "model_dir", None),
               getattr(shared, "pack_leftovers", None))
        served = [(m.get("alias") or Path(m["model"]).name, Path(m["model"]).name, str(m["model"])) for m in models]
        shared.config_editor = ConfigEditor(str(config), ["--mock-engine", "--config", str(config)], None,
                                            lambda: served)
        shared.config_entries = models
        shared.config_dir = self.tmp.name
        shared.model_dir = None
        shared.pack_leftovers = set()
        return config, shared, old

    def _restore(self, shared, old):
        for name, value in zip(("config_editor", "config_entries", "config_dir", "model_dir", "pack_leftovers"), old):
            if value is None:
                shared.__dict__.pop(name, None)
            else:
                setattr(shared, name, value)
        Path(shared.settings_file).unlink(missing_ok=True)

    def test_a_failed_unlink_keeps_the_leftover_folder_across_a_restart(self):
        from serve import model_catalog
        first_dir, second_dir = Path(self.tmp.name) / "rec-keep", Path(self.tmp.name) / "rec-pack"
        first_dir.mkdir()
        second_dir.mkdir()
        keep = first_dir / "Rec-Keep.basalt"
        root, tail = second_dir / "Rec-Parts-01.basalt", second_dir / "Rec-Parts-02.basalt"
        keep.write_bytes(b"k" * 10)
        root.write_bytes(b"1" * 10)
        tail.write_bytes(b"2" * 10)
        config, shared, old = self._config("Recovery", [{"alias": "rec-keep", "model": str(keep)},
                                                        {"alias": "rec-parts", "model": str(root)}])
        real_unlink = Path.unlink

        def fail_on_tail(part, *args, **kwargs):
            if part == tail:
                raise PermissionError(13, "Permission denied")
            return real_unlink(part, *args, **kwargs)

        try:
            with mock.patch.object(Path, "unlink", fail_on_tail):
                status, body = self._post("/api/model-catalog/delete", {"path": str(root)})
            self.assertEqual(status, 500, body)
            self.assertEqual(model_catalog.load_leftovers(shared), {str(second_dir)},
                             "the leftover folder is written to the page's settings")
            restarted = types.SimpleNamespace(settings_file=shared.settings_file, config_dir=shared.config_dir)
            model_catalog.attach(restarted, str(config))
            self.assertEqual(restarted.pack_leftovers, {str(second_dir)})
            entries = model_catalog.read_config(str(config))["models"]
            listed = model_catalog.catalog(entries, shared.config_dir, model_dir=None,
                                           extra=[Path(d) for d in restarted.pack_leftovers])
            self.assertIn(root.name, [p["file"] for p in listed["local"]],
                          "after a restart the leftover pack is still listed")
            status, body = self._post("/api/model-catalog/delete", {"path": str(root)})
            self.assertEqual(status, 200, body)
            self.assertFalse(root.exists() and tail.exists())
            self.assertEqual(model_catalog.load_leftovers(shared), set(),
                             "the leftover folder leaves the settings once its pack is gone")
        finally:
            self._restore(shared, old)

    def test_a_configured_pack_missing_from_disk_can_still_be_removed(self):
        keep = Path(self.tmp.name) / "Gone-Keep.basalt"
        gone = Path(self.tmp.name) / "Gone-Pack.basalt"
        keep.write_bytes(b"k" * 10)
        config, shared, old = self._config("Gone", [{"alias": "gone-keep", "model": str(keep)},
                                                    {"alias": "gone-pack", "model": str(gone)}])
        try:
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                listed = json.loads(r.read())
            row = next(p for p in listed["local"] if p["file"] == gone.name)
            self.assertEqual((row["registered"], row["size"]), (True, None))
            status, body = self._post("/api/model-catalog/delete", {"path": str(gone)})
            self.assertEqual(status, 200, body)
            saved = json.loads(config.read_text(encoding="utf-8"))["models"]
            self.assertEqual(saved, [{"alias": "gone-keep", "model": str(keep)}],
                             "the entry naming the missing pack leaves")
        finally:
            self._restore(shared, old)

if __name__ == "__main__":
    unittest.main()
