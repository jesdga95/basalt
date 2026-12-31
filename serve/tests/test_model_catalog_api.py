"""The models page's catalog routes: the listing, the folder, downloads and pack deletion against a live handler
with a scripted engine (no GPU, no real pack)."""
from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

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
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.tmp = tempfile.TemporaryDirectory()
        cls.httpd.router.shared.settings_file = str(Path(cls.tmp.name) / "serve-settings.json")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def test_the_models_page_with_a_trailing_slash_keeps_its_relative_urls(self):
        with urllib.request.urlopen(self.base + "/model-catalog/?x=1", timeout=30) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(r.geturl(), self.base + "/model-catalog?x=1")
            self.assertIn(b"web/models.js", r.read())

    def test_the_catalog_route_lists_the_documented_models(self):
        with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
            self.assertEqual(r.status, 200)
            body = json.loads(r.read())
        self.assertIn("Qwen4-35B-A3B", [m["id"] for m in body["models"]])
        self.assertIn("configured", body)
        for model in body["models"]:
            self.assertIsInstance(model["downloaded"], bool)
            self.assertIsInstance(model["configured"], bool)
            self.assertIsInstance(model["packs"], list)
            for pack in model["packs"]:
                self.assertIn("size", pack)
                self.assertIsInstance(pack["registered"], bool)

    def _post(self, path, body, content_type="application/json", origin=None):
        data = json.dumps(body).encode() if content_type == "application/json" else body
        headers = {"Content-Type": content_type}
        if origin is None:
            origin = self.base
        if origin:
            headers.update({"Origin": origin, "Sec-Fetch-Site": "same-origin"})
        req = urllib.request.Request(self.base + path, data=data, method="POST", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_the_catalog_mutations_need_the_servers_own_page(self):
        status, _ = self._post("/api/model-catalog/dir", {"dir": None}, origin="")
        self.assertEqual(status, 403)
        status, _ = self._post("/api/model-catalog/download", {"model": "Alpha-Model"},
                               origin="http://elsewhere.example")
        self.assertEqual(status, 403)
        for path in ("/api/model-catalog/config", "/api/model-catalog/delete"):
            status, _ = self._post(path, {"path": "/tmp/x.basalt"}, origin="")
            self.assertEqual(status, 403, path)

    def test_the_config_route_adds_a_pack_on_disk_to_the_config_file(self):
        from serve.config_edit import ConfigEditor
        shared = self.httpd.router.shared
        keep, pack = Path(self.tmp.name) / "Keep-Me.basalt", Path(self.tmp.name) / "Added-Pack.basalt"
        keep.write_bytes(b"k" * 10)
        pack.write_bytes(b"x" * 10)
        config, shared, old = self._with_config([{"model": str(keep), "alias": "keep"}])
        try:
            status, body = self._post("/api/model-catalog/config", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            saved = json.loads(config.read_text(encoding="utf-8"))["models"]
            self.assertIn({"model": str(pack), "alias": "Added-Pack"}, saved)
            row = next(p for p in body["local"] if p["file"] == pack.name)
            self.assertTrue(row["registered"])
            self.assertIsNone(row["serve"], "the next start loads it, so nothing is served yet")
            status, again = self._post("/api/model-catalog/config", {"path": str(pack)})
            self.assertEqual(status, 409, again)
            self.assertIn("names", again["error"]["message"])
            status, body = self._post("/api/model-catalog/config", {"path": str(Path(self.tmp.name) / "No-Such-Pack.basalt")})
            self.assertEqual(status, 404, body)
            status, body = self._post("/api/model-catalog/config", {"path": "../Escape.basalt"})
            self.assertEqual(status, 400, body)
            self.assertIn("a pack's file path", body["error"]["message"])
        finally:
            self._restore_config(shared, old)

    def test_the_config_route_refuses_a_server_whose_settings_are_not_known(self):
        status, body = self._post("/api/model-catalog/config", {"path": str(Path(self.tmp.name) / "Added-Pack.basalt")})
        self.assertEqual(status, 409, body)
        self.assertIn("settings are not known", body["error"]["message"])

    def test_the_pack_routes_take_only_basalt_file_names(self):
        other = Path(self.tmp.name) / "beside.json"
        other.write_text("{}", encoding="utf-8")
        with self._model_dir(Path(self.tmp.name)):
            for path in ("/api/model-catalog/config", "/api/model-catalog/delete"):
                status, body = self._post(path, {"path": str(other)})
                self.assertEqual(status, 400, body)
                self.assertIn("a pack's file path", body["error"]["message"])
            self.assertTrue(other.exists(), "a file beside the packs is out of reach")

    def test_the_pack_routes_refuse_a_later_part_of_a_pack(self):
        first = Path(self.tmp.name) / "Parts-Refuse-01.basalt"
        second = Path(self.tmp.name) / "Parts-Refuse-02.basalt"
        keep = Path(self.tmp.name) / "Keep-Refuse.basalt"
        first.write_bytes(b"1" * 10)
        second.write_bytes(b"2" * 10)
        keep.write_bytes(b"k" * 10)
        config, shared, old = self._with_config([{"model": str(keep), "alias": "keep-refuse"}])
        try:
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                listed = json.loads(r.read())
            files = [p["file"] for m in listed["models"] for p in m["packs"]] + [p["file"] for p in listed["local"]]
            self.assertIn(first.name, files)
            self.assertNotIn(second.name, files, "a later part is no row of its own")
            for path in ("/api/model-catalog/config", "/api/model-catalog/delete"):
                status, body = self._post(path, {"path": str(second)})
                self.assertEqual(status, 404, body)
            self.assertTrue(first.exists() and second.exists(), "a later part is out of reach")
        finally:
            self._restore_config(shared, old)

    def test_the_catalog_reads_the_config_file_the_console_edits(self):
        keep, extra = Path(self.tmp.name) / "Zz-Keep.basalt", Path(self.tmp.name) / "Zz-Extra.basalt"
        keep.write_bytes(b"k" * 10)
        extra.write_bytes(b"e" * 10)
        config, shared, old = self._with_config([{"model": str(keep), "alias": "zz-keep"}])
        try:
            def local_rows():
                with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                    return {p["file"]: p for p in json.loads(r.read())["local"]}
            rows = local_rows()
            self.assertTrue(rows[keep.name]["registered"])
            self.assertFalse(rows[extra.name]["registered"])
            config.write_text(json.dumps({"version": 2, "models": [{"model": str(extra), "alias": "zz-extra"}]}) + "\n",
                              encoding="utf-8")   # a console edit the startup snapshot never saw
            self.assertEqual(shared.config_entries, [{"model": str(keep), "alias": "zz-keep"}], "the snapshot stays")
            rows = local_rows()
            self.assertFalse(rows[keep.name]["registered"], "a removed entry is no longer configured")
            self.assertTrue(rows[extra.name]["registered"], "an added entry shows configured at once")
        finally:
            self._restore_config(shared, old)

    def test_a_pack_in_two_folders_is_deleted_from_its_own_folder(self):
        shared = self.httpd.router.shared
        elsewhere = Path(self.tmp.name) / "other-folder"
        elsewhere.mkdir()
        kept, other = Path(self.tmp.name) / "Same-Name.basalt", elsewhere / "Same-Name.basalt"
        kept.write_bytes(b"k" * 10)
        other.write_bytes(b"o" * 10)
        old = (getattr(shared, "config_entries", None), getattr(shared, "config_dir", None),
               getattr(shared, "model_dir", None))
        shared.config_entries = [{"alias": "same", "model": str(kept)}]
        shared.config_dir = self.tmp.name
        shared.model_dir = elsewhere
        try:
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                listed = json.loads(r.read())
            rows = [p for m in listed["models"] for p in m["packs"] if p["file"] == kept.name] + \
                [p for p in listed["local"] if p["file"] == kept.name]
            self.assertEqual(sorted(p["path"] for p in rows), sorted([str(kept), str(other)]))
            status, body = self._post("/api/model-catalog/delete", {"path": str(other)})
            self.assertEqual(status, 200, body)
            self.assertFalse(other.exists())
            self.assertTrue(kept.exists(), "the pack of the same name in the other folder stays")
        finally:
            shared.config_entries, shared.config_dir = old[0], old[1]
            if old[2] is None:
                shared.__dict__.pop("model_dir", None)
            else:
                shared.model_dir = old[2]

    def test_the_delete_route_removes_a_pack_on_disk(self):
        pack = Path(self.tmp.name) / "Orphan-Delete.basalt"
        pack.write_bytes(b"x" * 10)
        with self._model_dir(Path(self.tmp.name)):
            status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertFalse(pack.exists())
            self.assertNotIn(pack.name, [p["file"] for p in body["local"]])

    def _with_config(self, models, entries=None):
        """A config file holding `models`, and the settings a server started from it has; returns (config path, shared,
        the old settings for _restore_config)."""
        from serve.config_edit import ConfigEditor
        shared = self.httpd.router.shared
        config = Path(self.tmp.name) / f"config-{len(list(Path(self.tmp.name).glob('config-*.json')))}.json"
        config.write_text(json.dumps({"version": 2, "models": models}) + "\n", encoding="utf-8")
        old = (getattr(shared, "config_editor", None), getattr(shared, "config_entries", None),
               getattr(shared, "config_dir", None))
        served = [(m.get("alias") or Path(m["model"]).name, Path(m["model"]).name, str(m["model"])) for m in models]
        shared.config_editor = ConfigEditor(str(config), ["--mock-engine", "--config", str(config)], None, lambda: served)
        shared.config_entries = entries if entries is not None else models
        shared.config_dir = self.tmp.name
        return config, shared, old

    def _restore_config(self, shared, old):
        for name, value in zip(("config_editor", "config_entries", "config_dir"), old):
            if value is None:
                shared.__dict__.pop(name, None)
            else:
                setattr(shared, name, value)

    @contextlib.contextmanager
    def _model_dir(self, folder):
        """Temporarily set `shared.model_dir` to `folder`, restoring the old value or absence afterwards."""
        shared = self.httpd.router.shared
        old = getattr(shared, "model_dir", None)
        shared.model_dir = folder
        try:
            yield shared
        finally:
            if old is None:
                shared.__dict__.pop("model_dir", None)
            else:
                shared.model_dir = old

    def test_the_delete_route_removes_the_config_entries_of_a_configured_pack(self):
        keep, pack = Path(self.tmp.name) / "Keep-Delete.basalt", Path(self.tmp.name) / "Named-Delete.basalt"
        keep.write_bytes(b"k" * 10)
        pack.write_bytes(b"x" * 10)
        config, shared, old = self._with_config([{"model": str(keep), "alias": "keep"},
                                                 {"model": str(pack), "alias": "named-delete"}])
        try:
            status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertFalse(pack.exists())
            saved = json.loads(config.read_text(encoding="utf-8"))["models"]
            self.assertEqual(saved, [{"model": str(keep), "alias": "keep"}])
            self.assertEqual(shared.config_entries, saved, "the page sees the entry leave at once")
            self.assertNotIn(pack.name, [p["file"] for p in body["local"]])
            self.assertIn(keep.name, [p["file"] for p in body["local"]])
        finally:
            self._restore_config(shared, old)

    def test_a_config_save_waits_for_the_pack_deletion_it_would_undo(self):
        import threading
        from serve import model_catalog
        keep, pack = Path(self.tmp.name) / "Txn-Keep.basalt", Path(self.tmp.name) / "Txn-Pack.basalt"
        keep.write_bytes(b"k" * 10)
        pack.write_bytes(b"x" * 10)
        config, shared, old = self._with_config([{"alias": "txn-keep", "model": str(keep)},
                                                 {"alias": "txn-pack", "model": str(pack)}])
        shared.config_editor.cli = ["--config", str(config), "--engine-bin", "engine"]   # a real start's file check
        answer, added = {}, threading.Event()

        def during(path):
            def add():
                answer["config"] = self._post("/api/model-catalog/config", {"path": str(pack)})
                added.set()
            threading.Thread(target=add, daemon=True).start()
            answer["blocked"] = not added.wait(0.3)
            return [path]

        try:
            with mock.patch.object(model_catalog, "pack_files", side_effect=during):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertTrue(added.wait(5), "the config add answers once the deletion is done")
            self.assertTrue(answer["blocked"], "the config add waits for the deletion, not naming the pack again")
            self.assertIn(answer["config"][0], (400, 409), answer["config"][1])
            self.assertEqual(json.loads(config.read_text(encoding="utf-8"))["models"],
                             [{"alias": "txn-keep", "model": str(keep)}])
            self.assertFalse(pack.exists())
        finally:
            self._restore_config(shared, old)

    def test_the_delete_route_removes_every_part_of_a_pack(self):
        first, second = Path(self.tmp.name) / "Parts-Delete-01.basalt", Path(self.tmp.name) / "Parts-Delete-02.basalt"
        first.write_bytes(b"1" * 10)
        second.write_bytes(b"2" * 10)
        with self._model_dir(Path(self.tmp.name)):
            status, body = self._post("/api/model-catalog/delete", {"path": str(first)})
            self.assertEqual(status, 200, body)
            self.assertFalse(first.exists())
            self.assertFalse(second.exists(), "the pack's other parts go with it")
            self.assertNotIn(first.name, [p["file"] for p in body["local"]])

    def test_each_alias_of_a_pack_keeps_its_own_row_and_loaded_state(self):
        router = self.httpd.router
        front, shared = router.front, router.shared
        pack = Path(self.tmp.name) / "Twin-Rows.basalt"
        pack.write_bytes(b"x" * 10)
        old_model = front.model
        front.model = "second"
        old = (getattr(shared, "config_entries", None), getattr(shared, "config_dir", None))
        shared.config_entries = [{"alias": "first", "model": str(pack)}, {"alias": "second", "model": str(pack)}]
        shared.config_dir = self.tmp.name
        try:
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                body = json.loads(r.read())
        finally:
            front.model = old_model
            shared.config_entries, shared.config_dir = old
        rows = [p for p in body["local"] if p["file"] == pack.name]
        self.assertEqual([p["alias"] for p in rows], ["first", "second"])
        self.assertEqual([p["serve"] for p in rows],
                         [None, {"loaded": True, "loading": False, "asleep": False}],
                         "the second alias is listed and carries its loaded state")

    def test_the_delete_route_refuses_a_pack_loaded_under_another_alias(self):
        router = self.httpd.router
        front, shared = router.front, router.shared
        pack = Path(self.tmp.name) / "Twin-Delete.basalt"
        pack.write_bytes(b"x" * 10)
        old_model = front.model
        front.model = "second"
        old = (getattr(shared, "config_entries", None), getattr(shared, "config_dir", None))
        shared.config_entries = [{"alias": "first", "model": str(pack)}, {"alias": "second", "model": str(pack)}]
        shared.config_dir = self.tmp.name
        try:
            status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 409, body)
            self.assertIn("second is loaded: unload it first", body["error"]["message"])
            self.assertTrue(pack.exists())
        finally:
            front.model = old_model
            shared.config_entries, shared.config_dir = old

    def test_a_failed_later_part_leaves_the_root_and_a_retry_finishes(self):
        from unittest import mock
        from serve import model_catalog
        first, second = Path(self.tmp.name) / "Parts-Order-01.basalt", Path(self.tmp.name) / "Parts-Order-02.basalt"
        first.write_bytes(b"1" * 10)
        second.write_bytes(b"2" * 10)
        with self._model_dir(Path(self.tmp.name)):
            real_unlink = Path.unlink

            def fail_on_second(part, *args, **kwargs):
                if part == second:
                    raise PermissionError(13, "Permission denied")
                return real_unlink(part, *args, **kwargs)

            with mock.patch.object(Path, "unlink", fail_on_second):
                status, body = self._post("/api/model-catalog/delete", {"path": str(first)})
            self.assertEqual(status, 500, body)
            self.assertTrue(first.exists(), "the root stays, so the pack is still listed and addressable")
            self.assertTrue(second.exists())
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                listed = json.loads(r.read())
            self.assertIn(first.name, [p["file"] for p in listed["local"]])
            status, body = self._post("/api/model-catalog/delete", {"path": str(first)})
            self.assertEqual(status, 200, body)
            self.assertFalse(first.exists())
            self.assertFalse(second.exists(), "the retry takes the later part and the root")

    def test_a_pack_is_held_for_its_deletion_and_no_turn_can_start_on_it(self):
        from serve import model_catalog
        router = self.httpd.router
        front, shared = router.front, router.shared
        keep, pack = Path(self.tmp.name) / "Hold-Keep.basalt", Path(self.tmp.name) / "Hold-Delete.basalt"
        keep.write_bytes(b"k" * 10)
        pack.write_bytes(b"x" * 10)
        config, shared, old = self._with_config([{"alias": "hold-keep", "model": str(keep)},
                                                 {"alias": "hold-delete", "model": str(pack)}])
        old_model, old_dir = front.model, getattr(shared, "model_dir", None)
        shared.model_dir = Path(self.tmp.name)
        front.model = "hold-delete"
        seen = {}

        def during(path):
            turn = router.join(front)          # a request arriving mid-deletion
            seen["state"], seen["error"] = turn.state, str(turn.error or "")
            return [path]

        try:
            with mock.patch.object(front, "loaded", return_value=False), \
                    mock.patch.object(model_catalog, "pack_files", side_effect=during):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertEqual(seen["state"], "failed", "a turn is refused while the pack is held")
            self.assertIn("is being deleted", seen["error"])
            self.assertNotIn(front, router._deleting, "the claim is gone after the deletion")
            self.assertIn(front, router._deleted, "the deleted model stays shut for this process")
            status, body = self._post("/models/load", {"model": "hold-delete"})
            self.assertEqual(status, 503, body)
            self.assertIn("was deleted", body["error"]["message"])
            later = router.join(front)
            self.assertEqual(later.state, "failed", "a request after the deletion is refused too")
            self.assertIn("was deleted", str(later.error))
        finally:
            router._deleted.discard(front)
            front.model = old_model
            self._restore_config(shared, old)
            if old_dir is None:
                shared.__dict__.pop("model_dir", None)
            else:
                shared.model_dir = old_dir

    def test_a_pack_readded_under_a_deleted_alias_is_not_served_and_deletes_again(self):
        router = self.httpd.router
        front, shared = router.front, router.shared
        keep, pack = Path(self.tmp.name) / "Ready-Keep.basalt", Path(self.tmp.name) / "Ready-Pack.basalt"
        keep.write_bytes(b"k" * 10)
        pack.write_bytes(b"x" * 10)
        config, shared, old = self._with_config([{"alias": "ready-keep", "model": str(keep)},
                                                 {"alias": "ready-pack", "model": str(pack)}])
        old_model, old_dir = front.model, getattr(shared, "model_dir", None)
        shared.model_dir = Path(self.tmp.name)
        front.model = "ready-pack"
        entries = [{"alias": "ready-keep", "model": str(keep)}, {"alias": "ready-pack", "model": str(pack)}]
        try:
            with mock.patch.object(front, "loaded", return_value=False):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertIn(front, router._deleted)
            # the pack is downloaded again and added to the config under the deleted alias, before any restart
            pack.write_bytes(b"x" * 10)
            config.write_text(json.dumps({"version": 2, "models": entries}) + "\n", encoding="utf-8")
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                listed = json.loads(r.read())
            row = next(p for p in listed["local"] if p["file"] == pack.name)
            self.assertTrue(row["registered"])
            self.assertIsNone(row["serve"], "the tombstoned alias is not a model the server can load")
            with mock.patch.object(front, "loaded", return_value=False):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertFalse(pack.exists(), "a pack added back under a deleted alias can be deleted again")
        finally:
            router._deleted.discard(front)
            front.model = old_model
            self._restore_config(shared, old)
            if old_dir is None:
                shared.__dict__.pop("model_dir", None)
            else:
                shared.model_dir = old_dir

    def test_a_folder_change_and_a_download_start_do_not_race(self):
        import threading
        from serve import model_catalog, pack_download
        shared = self.httpd.router.shared
        old_dir = getattr(shared, "model_dir", None)
        old_manager = getattr(shared, "pack_downloads", None)
        old_settings = getattr(shared, "settings_file", None)
        old_entries = (getattr(shared, "config_entries", None), getattr(shared, "config_dir", None))
        old_folder = Path(self.tmp.name) / "race-old"
        old_folder.mkdir()
        new_folder = Path(self.tmp.name) / "race-new"
        shared.model_dir = old_folder
        shared.pack_downloads = pack_download.Manager()
        shared.settings_file = str(Path(self.tmp.name) / "race-settings.json")
        shared.config_entries = []
        shared.config_dir = None
        entered, release = threading.Event(), threading.Event()
        real_checked = model_catalog.checked_dir

        def checking(value):
            entered.set()
            release.wait(5)
            return real_checked(value)

        pick = mock.Mock(return_value=[("Race-Pack.basalt", 10)])
        answers = {}

        def change():
            answers["dir"] = self._post("/api/model-catalog/dir", {"dir": str(new_folder)})

        def download():
            answers["download"] = self._post("/api/model-catalog/download", {"model": "Qwen3.8-Flash-Next"})

        try:
            with mock.patch.object(model_catalog, "checked_dir", side_effect=checking), \
                    mock.patch.object(pack_download, "pick_pack", pick), \
                    mock.patch.object(pack_download.Manager, "_run", lambda *a, **k: None):
                t1 = threading.Thread(target=change)
                t1.start()
                self.assertTrue(entered.wait(5), "the folder change reached its folder check")
                t2 = threading.Thread(target=download)
                t2.start()
                for _ in range(50):
                    if pick.called:
                        break
                    threading.Event().wait(0.02)
                self.assertFalse(pick.called, "the download start waits for the folder change to settle")
                release.set()
                t1.join(5)
                t2.join(5)
            self.assertEqual(answers["dir"][0], 200, answers["dir"][1])
            self.assertEqual(answers["download"][0], 202, answers["download"][1])
            record = shared.pack_downloads.records["Qwen3.8-Flash-Next"]
            self.assertEqual(record["dir"], str(new_folder.resolve()),
                             "the download starts in the folder the change just saved")
        finally:
            shared.model_dir = old_dir
            if old_manager is None:
                shared.__dict__.pop("pack_downloads", None)
            else:
                shared.pack_downloads = old_manager
            if old_settings is None:
                shared.__dict__.pop("settings_file", None)
            else:
                shared.settings_file = old_settings
            shared.config_entries, shared.config_dir = old_entries
            if old_dir is None:
                shared.__dict__.pop("model_dir", None)

    def test_a_blocked_pack_lookup_does_not_hold_the_download_routes(self):
        import threading
        import time
        from serve import pack_download
        shared = self.httpd.router.shared
        old_manager = getattr(shared, "pack_downloads", None)
        old_entries = (getattr(shared, "config_entries", None), getattr(shared, "config_dir", None))
        old_dir = getattr(shared, "model_dir", None)
        shared.pack_downloads = pack_download.Manager()
        shared.config_entries = []
        shared.config_dir = None
        shared.model_dir = Path(self.tmp.name)
        entered, release, done = threading.Event(), threading.Event(), threading.Event()
        answers = {}

        def slow_pick(repo, model_id, timeout=30.0):
            entered.set()
            release.wait(10)
            return [("Slow-Pack.basalt", 10)]

        def lookup():
            answers["download"] = self._post("/api/model-catalog/download", {"model": "Qwen3.8-Flash-Next"})

        def probe():
            t0 = time.monotonic()
            with urllib.request.urlopen(self.base + "/api/model-catalog/downloads", timeout=30) as r:
                polled = json.loads(r.read())
            cancel = self._post("/api/model-catalog/download/cancel", {"model": "Qwen3.8-Flash-Next"})
            folder = self._post("/api/model-catalog/dir", {"dir": str(Path(self.tmp.name) / "other")})
            answers["probe"] = (time.monotonic() - t0, polled, cancel, folder)
            done.set()

        try:
            with mock.patch.object(pack_download, "pick_pack", side_effect=slow_pick), \
                    mock.patch.object(pack_download.Manager, "_run", lambda *a, **k: None):
                t1 = threading.Thread(target=lookup)
                t1.start()
                self.assertTrue(entered.wait(5), "the pack lookup started")
                t2 = threading.Thread(target=probe)
                t2.start()
                answered = done.wait(2.0)
                release.set()
                t2.join(5)
                t1.join(5)
            self.assertTrue(answered, "the download routes answer while the pack lookup runs")
            elapsed, polled, cancel, folder = answers["probe"]
            self.assertLess(elapsed, 1.0, f"downloads, cancel and dir took {elapsed:.2f}s during the lookup")
            self.assertEqual(polled["downloads"]["Qwen3.8-Flash-Next"]["state"], "resolving")
            self.assertEqual(cancel[0], 202, cancel[1])
            self.assertEqual(folder[0], 409, folder[1])
        finally:
            if old_manager is None:
                shared.__dict__.pop("pack_downloads", None)
            else:
                shared.pack_downloads = old_manager
            shared.config_entries, shared.config_dir = old_entries
            if old_dir is None:
                shared.__dict__.pop("model_dir", None)
            else:
                shared.model_dir = old_dir

    def test_the_delete_route_refuses_a_loading_or_busy_pack(self):
        router = self.httpd.router
        front, shared = router.front, router.shared
        keep, pack = Path(self.tmp.name) / "Busy-Keep.basalt", Path(self.tmp.name) / "Busy-Delete.basalt"
        keep.write_bytes(b"k" * 10)
        pack.write_bytes(b"x" * 10)
        config, shared, old = self._with_config([{"alias": "busy-keep", "model": str(keep)},
                                                 {"alias": "busy-delete", "model": str(pack)}])
        old_model, old_dir = front.model, getattr(shared, "model_dir", None)
        shared.model_dir = Path(self.tmp.name)
        front.model = "busy-delete"
        try:
            front.loading = True
            with mock.patch.object(front, "loaded", return_value=False):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 409, body)
            self.assertIn("busy-delete is loading: try again in a moment", body["error"]["message"])
            front.loading = False
            with mock.patch.object(front, "loaded", return_value=False):
                router.busy[front] = 1
                try:
                    status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
                finally:
                    router.busy[front] = 0
            self.assertEqual(status, 409, body)
            self.assertIn("has a request running or queued: try again in a moment", body["error"]["message"])
            self.assertTrue(pack.exists())
        finally:
            front.loading = False
            front.model = old_model
            self._restore_config(shared, old)
            if old_dir is None:
                shared.__dict__.pop("model_dir", None)
            else:
                shared.model_dir = old_dir

    def test_a_failed_unlink_keeps_the_pack_addressable_after_its_entry_is_gone(self):
        first_dir, second_dir = Path(self.tmp.name) / "left-keep", Path(self.tmp.name) / "left-pack"
        first_dir.mkdir()
        second_dir.mkdir()
        keep = first_dir / "Left-Keep.basalt"
        root, tail = second_dir / "Left-Parts-01.basalt", second_dir / "Left-Parts-02.basalt"
        keep.write_bytes(b"k" * 10)
        root.write_bytes(b"1" * 10)
        tail.write_bytes(b"2" * 10)
        config, shared, old = self._with_config([{"alias": "left-keep", "model": str(keep)},
                                                 {"alias": "left-parts", "model": str(root)}])
        real_unlink = Path.unlink

        def fail_on_tail(part, *args, **kwargs):
            if part == tail:
                raise PermissionError(13, "Permission denied")
            return real_unlink(part, *args, **kwargs)

        with self._model_dir(None):             # the pack's folder relies on its own config entry
            try:
                with mock.patch.object(Path, "unlink", fail_on_tail):
                    status, body = self._post("/api/model-catalog/delete", {"path": str(root)})
                self.assertEqual(status, 500, body)
                self.assertTrue(root.exists() and tail.exists())
                entries = json.loads(config.read_text(encoding="utf-8"))["models"]
                self.assertEqual([e["alias"] for e in entries], ["left-keep"], "the entry is gone already")
                with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                    listed = json.loads(r.read())
                self.assertIn(root.name, [p["file"] for p in listed["local"]],
                              "the leftover's folder is still scanned after its config entry went")
                status, body = self._post("/api/model-catalog/delete", {"path": str(root)})
                self.assertEqual(status, 200, body)
                self.assertFalse(root.exists())
                self.assertFalse(tail.exists())
                with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                    listed = json.loads(r.read())
                self.assertNotIn(root.name, [p["file"] for p in listed["local"]])
                self.assertNotIn(str(second_dir), getattr(shared, "pack_leftovers", set()),
                                 "the leftover folder is dropped once its pack is gone")
            finally:
                shared.__dict__.pop("pack_leftovers", None)
                self._restore_config(shared, old)

    def test_the_delete_route_refuses_the_only_model_of_the_config(self):
        pack = Path(self.tmp.name) / "Only-Delete.basalt"
        pack.write_bytes(b"x" * 10)
        config, shared, old = self._with_config([{"model": str(pack), "alias": "only"}])
        try:
            before = config.read_text(encoding="utf-8")
            status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 400, body)
            self.assertIn("only model", body["error"]["message"])
            self.assertTrue(pack.exists())
            self.assertEqual(config.read_text(encoding="utf-8"), before)
        finally:
            self._restore_config(shared, old)

    def test_the_delete_route_refuses_a_pack_the_server_serves_now(self):
        router = self.httpd.router
        front, shared = router.front, router.shared
        pack = Path(self.tmp.name) / "Loaded-Delete.basalt"
        pack.write_bytes(b"x" * 10)
        old_model = front.model
        front.model = "loaded-delete"
        old = (getattr(shared, "config_entries", None), getattr(shared, "config_dir", None))
        shared.config_entries = [{"alias": "loaded-delete", "model": str(pack)}]
        shared.config_dir = self.tmp.name
        try:
            status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 409, body)
            self.assertIn("is loaded: unload it first", body["error"]["message"])
            self.assertTrue(pack.exists())
        finally:
            front.model = old_model
            shared.config_entries, shared.config_dir = old
        status, body = self._post("/api/model-catalog/delete", {"path": str(Path(self.tmp.name) / "No-Such-Pack.basalt")})
        self.assertEqual(status, 404, body)

    def test_the_pack_routes_follow_a_config_edit_the_page_made(self):
        # the console's editor moved the entry to another folder after the start: the row's Delete acts on the file
        # the live config names, not on the startup snapshot's folders
        dir_a, dir_b = Path(self.tmp.name) / "folder-a", Path(self.tmp.name) / "folder-b"
        dir_a.mkdir()
        dir_b.mkdir()
        keep, moved = dir_a / "Edit-Keep.basalt", dir_b / "Edit-Moved.basalt"
        keep.write_bytes(b"k" * 10)
        moved.write_bytes(b"m" * 10)
        config, shared, old = self._with_config([{"model": str(keep), "alias": "edit-keep"},
                                                 {"model": str(dir_a / "Edit-Old.basalt"), "alias": "edit-old"}])
        config.write_text(json.dumps({"version": 2, "models": [{"model": str(keep), "alias": "edit-keep"},
                                                               {"model": str(moved), "alias": "edit-moved"}]}) + "\n",
                          encoding="utf-8")   # a console edit the startup snapshot never saw
        try:
            status, body = self._post("/api/model-catalog/delete", {"path": str(moved)})
            self.assertEqual(status, 200, body)
            self.assertFalse(moved.exists())
            saved = json.loads(config.read_text(encoding="utf-8"))["models"]
            self.assertEqual(saved, [{"model": str(keep), "alias": "edit-keep"}])
        finally:
            self._restore_config(shared, old)

    def test_a_failed_unlink_keeps_the_model_shut_and_a_retry_deletes_the_file(self):
        from serve import model_catalog
        router = self.httpd.router
        front = router.front
        pack = Path(self.tmp.name) / "Unlink-Retry.basalt"
        junk = Path(self.tmp.name) / "Unlink-Retry-dir"
        pack.write_bytes(b"x" * 10)
        junk.mkdir()
        keep = Path(self.tmp.name) / "Unlink-Keep.basalt"
        keep.write_bytes(b"k" * 10)
        config, shared, old = self._with_config([{"model": str(keep), "alias": "unlink-keep"},
                                                 {"model": str(pack), "alias": "unlink-retry"}])
        old_model = front.model
        front.model = "unlink-retry"
        try:
            with mock.patch.object(front, "loaded", return_value=False), \
                    mock.patch.object(model_catalog, "pack_files", return_value=[junk]):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 500, body)
            self.assertIn("its config entries are already removed", body["error"]["message"])
            self.assertTrue(pack.exists())
            self.assertEqual(json.loads(config.read_text(encoding="utf-8"))["models"],
                             [{"model": str(keep), "alias": "unlink-keep"}],
                             "the entries left before the file, so no entry names a pack that is going")
            self.assertIn(front, router._deleted, "its entry is gone, so the model stays shut until the restart")
            self.assertNotIn(front, router._deleting)
            with mock.patch.object(front, "loaded", return_value=False):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertFalse(pack.exists())
            self.assertNotIn(pack.name, [p["file"] for p in body["local"]])
        finally:
            router._deleted.discard(front)
            front.model = old_model
            self._restore_config(shared, old)

    def test_deleting_a_pack_named_by_two_aliases_passes_the_model_file_checks(self):
        from unittest import mock
        from serve.config_edit import ConfigEditor
        keep, pack = Path(self.tmp.name) / "Real-Keep.basalt", Path(self.tmp.name) / "Real-Pack.basalt"
        keep.write_bytes(b"k" * 10)
        pack.write_bytes(b"x" * 10)
        config = Path(self.tmp.name) / "config-real.json"
        models = [{"model": str(keep), "alias": "real-keep"},
                  {"model": str(pack), "alias": "real-a"}, {"model": str(pack), "alias": "real-b"}]
        config.write_text(json.dumps({"version": 2, "models": models}) + "\n", encoding="utf-8")
        shared = self.httpd.router.shared
        old = (getattr(shared, "config_editor", None), getattr(shared, "config_entries", None),
               getattr(shared, "config_dir", None))
        # an editor that checks the model files exist, as a server started without --mock-engine does
        shared.config_editor = ConfigEditor(str(config), ["--config", str(config), "--engine-bin", "basalt"],
                                            "basalt", lambda: [])
        shared.config_entries = models
        shared.config_dir = self.tmp.name
        try:
            with mock.patch("serve.config_edit.flag_refused", return_value=False), \
                    mock.patch("serve.config_check.engine_flags_of", return_value=None):
                status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertFalse(pack.exists())
            self.assertEqual(json.loads(config.read_text(encoding="utf-8"))["models"],
                             [{"model": str(keep), "alias": "real-keep"}],
                             "both aliases leave while the file is still there")
        finally:
            self._restore_config(shared, old)

    def test_deleting_a_pack_the_whole_config_names_refuses_before_any_file_goes(self):
        pack = Path(self.tmp.name) / "Sole-Pack.basalt"
        pack.write_bytes(b"x" * 10)
        config, shared, old = self._with_config([{"model": str(pack), "alias": "sole-a"},
                                                 {"model": str(pack), "alias": "sole-b"}])
        try:
            before = config.read_text(encoding="utf-8")
            status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 400, body)
            self.assertIn("only model", body["error"]["message"])
            self.assertTrue(pack.exists(), "no file goes when the config cannot let every entry of the pack go")
            self.assertEqual(config.read_text(encoding="utf-8"), before)
        finally:
            self._restore_config(shared, old)

    def test_deleting_a_pack_named_by_two_aliases_takes_both_entries(self):
        keep, pack = Path(self.tmp.name) / "Twin-Keep.basalt", Path(self.tmp.name) / "Twin-Pack.basalt"
        keep.write_bytes(b"k" * 10)
        pack.write_bytes(b"x" * 10)
        config, shared, old = self._with_config([{"model": str(keep), "alias": "twin-keep"},
                                                 {"model": str(pack), "alias": "twin-a"},
                                                 {"model": str(pack), "alias": "twin-b"}])
        try:
            status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 200, body)
            self.assertFalse(pack.exists())
            self.assertEqual(json.loads(config.read_text(encoding="utf-8"))["models"],
                             [{"model": str(keep), "alias": "twin-keep"}])
        finally:
            self._restore_config(shared, old)

    def test_the_delete_guard_knows_a_pack_served_under_a_bare_file_name(self):
        # the served model's file is recorded as a bare name, which resolves against the process's working directory
        # and never equals the pack's path: the guard matches the file's own name, so the loaded pack stays protected
        from serve.config_edit import ConfigEditor
        router = self.httpd.router
        front, shared = router.front, router.shared
        pack = Path(self.tmp.name) / "Ghost-Served.basalt"
        keep = Path(self.tmp.name) / "Ghost-Keep.basalt"
        pack.write_bytes(b"x" * 10)
        keep.write_bytes(b"k" * 10)
        config = Path(self.tmp.name) / "config-ghost.json"
        config.write_text(json.dumps({"version": 2, "models": [{"model": str(keep), "alias": "ghost-keep"}]}) + "\n",
                          encoding="utf-8")
        old = (getattr(shared, "config_editor", None), getattr(shared, "config_entries", None),
               getattr(shared, "config_dir", None), front.model)
        shared.config_editor = ConfigEditor(str(config), ["--mock-engine", "--config", str(config)], None,
                                            lambda: [("ghost", "Ghost-Served.basalt")])
        shared.config_entries = [{"model": str(keep), "alias": "ghost-keep"}]
        shared.config_dir = self.tmp.name
        front.model = "ghost"
        try:
            status, body = self._post("/api/model-catalog/delete", {"path": str(pack)})
            self.assertEqual(status, 409, body)
            self.assertIn("ghost is loaded: unload it first", body["error"]["message"])
            self.assertTrue(pack.exists())
        finally:
            front.model = old[3]
            for name, value in zip(("config_editor", "config_entries", "config_dir"), old[:3]):
                if value is None:
                    shared.__dict__.pop(name, None)
                else:
                    setattr(shared, name, value)

    def test_the_folder_route_changes_the_folder_and_scans_it(self):
        folder = Path(self.tmp.name) / "chosen"
        status, body = self._post("/api/model-catalog/dir", {"dir": str(folder)})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["dir"], str(folder.resolve()))
        self.assertTrue(body["custom"])
        self.assertEqual(body["found"], 0)
        try:
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                listed = json.loads(r.read())
            self.assertEqual(listed["dir"], str(folder.resolve()))
            self.assertTrue(listed["custom"])
            status, body = self._post("/api/model-catalog/dir", {"dir": None})
            self.assertEqual(status, 200, body)
            self.assertFalse(body["custom"])
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                listed = json.loads(r.read())
            self.assertFalse(listed["custom"])
        finally:
            self.httpd.router.shared.model_dir = None

    def test_the_folder_route_refuses_a_bad_folder(self):
        status, body = self._post("/api/model-catalog/dir", {"dir": "relative/packs"})
        self.assertEqual(status, 400, body)
        self.assertIn("an absolute path", body["error"]["message"])
        status, body = self._post("/api/model-catalog/dir", {"dir": 12})
        self.assertEqual(status, 400, body)
        self.assertIn("a folder path", body["error"]["message"])

    def test_the_folder_route_needs_json(self):
        status, body = self._post("/api/model-catalog/dir", b"dir=/tmp", content_type="text/plain")
        self.assertEqual(status, 415, body)

    def test_the_folder_route_refuses_while_a_download_is_running_or_paused(self):
        from serve.pack_download import Manager
        shared = self.httpd.router.shared
        old_manager, old_dir = getattr(shared, "pack_downloads", None), getattr(shared, "model_dir", None)
        manager = Manager()
        manager.records["Alpha-Model"] = {"state": "paused", "file": "Alpha.basalt", "done": 0, "total": 1,
                                          "speed": 0, "error": None, "repo": "org/Alpha", "dir": self.tmp.name,
                                          "paused": True, "cancel": False}
        shared.pack_downloads = manager
        try:
            status, body = self._post("/api/model-catalog/dir", {"dir": str(Path(self.tmp.name) / "other")})
            self.assertEqual(status, 409, body)
            self.assertIn("Alpha-Model", body["error"]["message"])
            self.assertEqual(getattr(shared, "model_dir", None), old_dir)
            manager.records["Alpha-Model"]["state"] = "downloading"
            status, body = self._post("/api/model-catalog/dir", {"dir": None})
            self.assertEqual(status, 409, body)
            self.assertEqual(getattr(shared, "model_dir", None), old_dir)
            manager.records["Alpha-Model"]["state"] = "done"
            status, body = self._post("/api/model-catalog/dir", {"dir": None})
            self.assertEqual(status, 200, body)
        finally:
            shared.pack_downloads = old_manager
            if old_dir is None:
                shared.__dict__.pop("model_dir", None)
            else:
                shared.model_dir = old_dir

    def test_the_catalog_says_which_packs_the_server_can_load(self):
        router = self.httpd.router
        front = router.front
        old = front.model
        pack = Path(self.tmp.name) / "Qwen4-35B-A3B-NVFP4.basalt"
        pack.write_bytes(b"x" * 10)
        front.model = "Qwen4-35B-A3B-NVFP4"
        router.shared.config_entries = [{"alias": "Qwen4-35B-A3B-NVFP4", "model": str(pack)}]
        router.shared.config_dir = self.tmp.name
        try:
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                body = json.loads(r.read())
        finally:
            front.model = old
            router.shared.config_entries = []
            router.shared.config_dir = ""
        for model in body["models"]:
            for pack in model["packs"]:
                self.assertIn("serve", pack)
        row = next(m for m in body["models"] if m["id"] == "Qwen4-35B-A3B")
        self.assertTrue(row["downloaded"] and row["configured"], row)
        self.assertEqual([p["serve"] for p in row["packs"]],
                         [{"loaded": True, "loading": False, "asleep": False}])
        unserved = [p for m in body["models"] if m["id"] != "Qwen4-35B-A3B" for p in m["packs"]]
        self.assertTrue(all(p["serve"] is None for p in unserved), unserved)

    def test_an_unaliased_entry_finds_its_runtime_row_through_the_pack_id(self):
        # an entry without an alias is listed by the pack's file name but its runtime id is the id the pack names
        # itself: the served state is found through router.service_for(file name) and that service's model id
        router = self.httpd.router
        front = router.front
        old = front.model
        had_path = hasattr(front.engine, "model_path")
        old_path = getattr(front.engine, "model_path", None)
        pack = Path(self.tmp.name) / "Qwen4-35B-A3B-NVFP4.basalt"
        pack.write_bytes(b"x" * 10)
        front.model = "Qwen4-35B-A3B-NVFP4-Pack"
        front.engine.model_path = str(pack)       # the service answers to the pack's file name too
        router.shared.config_entries = [{"model": str(pack)}]
        router.shared.config_dir = self.tmp.name
        try:
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                body = json.loads(r.read())
        finally:
            front.model = old
            if had_path:
                front.engine.model_path = old_path
            else:
                del front.engine.model_path
            router.shared.config_entries = []
            router.shared.config_dir = ""
        row = next(m for m in body["models"] if m["id"] == "Qwen4-35B-A3B")
        self.assertTrue(row["downloaded"] and row["configured"], row)
        listed = next(p for p in row["packs"] if p["file"] == pack.name)
        self.assertEqual(listed["alias"], pack.name)
        self.assertEqual(listed["serve"], {"loaded": True, "loading": False, "asleep": False},
                         "the unaliased pack's serve state comes from its runtime row")

    def test_the_local_packs_carry_their_serve_state(self):
        router = self.httpd.router
        front = router.front
        old = front.model
        pack = Path(self.tmp.name) / "Orphan-Local.basalt"
        pack.write_bytes(b"x" * 10)
        front.model = "Orphan-Local"
        router.shared.config_entries = [{"alias": "Orphan-Local", "model": str(pack)}]
        router.shared.config_dir = self.tmp.name
        try:
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                body = json.loads(r.read())
        finally:
            front.model = old
            router.shared.config_entries = []
            router.shared.config_dir = ""
        row = next(p for p in body["local"] if p["file"] == "Orphan-Local.basalt")
        self.assertTrue(row["registered"])
        self.assertEqual(row["serve"], {"loaded": True, "loading": False, "asleep": False})

    def test_a_gone_pack_entry_does_not_break_the_catalog(self):
        self.httpd.router.shared.config_entries = [{"alias": "gone", "model": "/no/such/dir/gone.basalt"}]
        self.httpd.router.shared.config_dir = "/no/such/dir"
        try:
            with urllib.request.urlopen(self.base + "/api/model-catalog", timeout=30) as r:
                body = json.loads(r.read())
        finally:
            self.httpd.router.shared.config_entries = []
            self.httpd.router.shared.config_dir = ""
        self.assertGreaterEqual(len(body["models"]), 10)


if __name__ == "__main__":
    unittest.main()
