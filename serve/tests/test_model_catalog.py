"""The models page's catalog: the docs' model list and the local packs of each (no GPU, no engine)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.model_catalog import (attach, belongs, catalog, checked_dir, clear_dir, load_dir, load_leftovers,  # noqa: E402
                                pack_count, pack_dir, save_dir, save_leftovers)


class Belongs(unittest.TestCase):
    def test_a_pack_variant_takes_its_model(self):
        for model, pack in [
            ("Qwen4-35B-A3B", "Qwen4-35B-A3B-NVFP4"),
            ("Qwen3.8-Flash-Next", "Qwen3.8-FN-NVFP4-DQ6_K"),
            ("Qwen3.8-Flash-Next", "Qwen3.8-FN-UD-IQ3_XXS"),
            ("Qwen3.8-Flash-Next", "Qwen3.8-FN-EXL3-2.68"),
            ("Inkling-2-Mini", "Inkling-2-Mini-NVFP4-dflash2"),
            ("GLM-5.3-Flash", "GLM5.3-Flash-UD-IQ1_S"),
            ("Gemma-4-12B", "Gemma-4-12B-it-F8"),
        ]:
            self.assertTrue(belongs(model, pack + ".basalt"), f"{pack} is a pack of {model}")

    def test_another_models_pack_does_not_take_it(self):
        for model, pack in [
            ("Qwen3.8-27B", "Qwen3.8-FN-NVFP4-DQ6_K"),
            ("Qwen3.8-27B", "Qwen3.8-FN-UD-IQ3_XXS"),
            ("Gemma-4-26B-A4B", "Gemma-4-31B-it-NVFP4-F8"),
            ("Qwen4-35B-A3B", "Qwen3.6-35B-A3B-NVFP4"),
        ]:
            self.assertFalse(belongs(model, pack + ".basalt"), f"{pack} is not a pack of {model}")


    def test_a_pack_named_after_no_model_is_nobodys(self):
        for model in ("Qwen4-35B-A3B", "Qwen3.8-27B", "Gemma-4-12B", "Gemma-4-31B"):
            for pack in ("Qwen.basalt", "Gemma-4.basalt", "Qwen3.8.basalt"):
                self.assertFalse(belongs(model, pack), f"{pack} is no pack of {model}")


class Catalog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.docs = self.dir / "docs.json"
        self.docs.write_text(json.dumps({"models": [
            {"id": "Qwen4-35B-A3B", "name": "Qwen4 35B A3B", "type": "moe", "maxContext": 1048576,
             "input": ["text", "image"], "maxGpus": 1, "expertsInRam": True, "pack": "https://huggingface.co/x",
             "guide": "qwen4.md"},
            {"id": "Qwen3.8-Flash-Next", "name": "Qwen3.8 Flash-Next", "type": "moe", "maxContext": 262144,
             "input": ["text"], "maxGpus": 8, "expertsInRam": True, "pack": None, "guide": "qwen38.md"},
            {"id": "Gemma-4-12B", "name": "Gemma 4 12B", "type": "dense", "maxContext": 262144,
             "input": ["text"], "maxGpus": 1, "expertsInRam": False, "pack": None, "guide": "gemma4.md"},
        ]}), encoding="utf-8")
        self.packs = self.dir / "packs"
        self.packs.mkdir()
        (self.packs / "Qwen4-35B-A3B-NVFP4.basalt").write_bytes(b"x" * 10)
        (self.packs / "Qwen3.8-FN-UD-IQ3_XXS.basalt").write_bytes(b"y" * 20)
        (self.packs / "Other-7B-NVFP4.basalt").write_bytes(b"z" * 30)

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_documented_model_is_listed_with_its_packs(self):
        out = catalog([{"alias": "Q4", "model": "packs/Qwen4-35B-A3B-NVFP4.basalt"}], self.dir, docs=self.docs)
        rows = {m["id"]: m for m in out["models"]}
        self.assertEqual(list(rows), ["Qwen4-35B-A3B", "Qwen3.8-Flash-Next", "Gemma-4-12B"])
        self.assertTrue(out["configured"])
        self.assertTrue(rows["Qwen4-35B-A3B"]["downloaded"])
        self.assertTrue(rows["Qwen4-35B-A3B"]["configured"])
        self.assertEqual(rows["Qwen4-35B-A3B"]["packs"], [
            {"alias": "Q4", "file": "Qwen4-35B-A3B-NVFP4.basalt", "path": str(self.packs / "Qwen4-35B-A3B-NVFP4.basalt"),
             "size": 10, "registered": True}])
        self.assertTrue(rows["Qwen3.8-Flash-Next"]["downloaded"])
        self.assertFalse(rows["Qwen3.8-Flash-Next"]["configured"])
        self.assertFalse(rows["Gemma-4-12B"]["downloaded"])
        self.assertEqual(rows["Gemma-4-12B"]["packs"], [])
        self.assertEqual([p["file"] for p in out["local"]], ["Other-7B-NVFP4.basalt"])

    def test_an_unaliased_entry_is_listed_under_the_name_the_server_registers(self):
        # serve/server.py registers a model without an alias as the file's full name, .basalt included, and
        # router.models() reports that name: the catalog's pack alias must be that same string to match its state.
        out = catalog([{"model": "packs/Qwen4-35B-A3B-NVFP4.basalt"}], self.dir, docs=self.docs)
        rows = {m["id"]: m for m in out["models"]}
        self.assertEqual(rows["Qwen4-35B-A3B"]["packs"], [
            {"alias": "Qwen4-35B-A3B-NVFP4.basalt", "file": "Qwen4-35B-A3B-NVFP4.basalt",
             "path": str(self.packs / "Qwen4-35B-A3B-NVFP4.basalt"),
             "size": 10, "registered": True}])
        local = {item["file"]: item for item in out["local"]}
        self.assertEqual(local["Other-7B-NVFP4.basalt"]["alias"], "Other-7B-NVFP4")
        self.assertFalse(local["Other-7B-NVFP4.basalt"]["registered"])

    def test_no_config_starts_from_the_repository_model_directory(self):
        out = catalog(None, None, docs=self.docs)
        self.assertFalse(out["configured"])
        self.assertEqual(len(out["models"]), 3)
        for model in out["models"]:
            self.assertFalse(model["configured"])




    def test_two_aliases_of_one_pack_are_two_rows(self):
        out = catalog([{"alias": "Q4", "model": "packs/Qwen4-35B-A3B-NVFP4.basalt"},
                       {"alias": "Q4-alt", "model": "packs/Qwen4-35B-A3B-NVFP4.basalt"}], self.dir, docs=self.docs)
        row = next(m for m in out["models"] if m["id"] == "Qwen4-35B-A3B")
        self.assertEqual([p["alias"] for p in row["packs"]], ["Q4", "Q4-alt"])
        self.assertEqual([p["file"] for p in out["local"]], ["Other-7B-NVFP4.basalt"],
                         "the scan adds no unregistered row for a pack the config names")

    def test_a_pack_in_parts_is_listed_once_with_the_bytes_of_every_part(self):
        for n, size in ((1, 10), (2, 20)):
            (self.packs / f"Gemma-4-12B-it-{n:02d}.basalt").write_bytes(b"p" * size)
        out = catalog([{"alias": "G", "model": "packs/Gemma-4-12B-it-01.basalt"}], self.dir, docs=self.docs)
        row = next(m for m in out["models"] if m["id"] == "Gemma-4-12B")
        self.assertEqual(row["packs"], [{"alias": "G", "file": "Gemma-4-12B-it-01.basalt",
                                         "path": str(self.packs / "Gemma-4-12B-it-01.basalt"), "size": 30,
                                         "registered": True}])
        self.assertTrue(row["downloaded"] and row["configured"])
        self.assertEqual([p["file"] for p in out["local"] if p["file"].startswith("Gemma-4-12B")], [],
                         "the parts after the first are no packs of their own")

    def test_a_configured_pack_missing_from_disk_still_counts_as_configured(self):
        # the config names a pack whose file is gone: the model is configured though nothing is downloaded, as its
        # pack row (registered: true, size: null) already says
        out = catalog([{"alias": "G", "model": "packs/Gemma-4-12B-it-Gone.basalt"}], self.dir, docs=self.docs)
        row = next(m for m in out["models"] if m["id"] == "Gemma-4-12B")
        self.assertEqual(row["packs"], [{"alias": "G", "file": "Gemma-4-12B-it-Gone.basalt",
                                         "path": str(self.packs / "Gemma-4-12B-it-Gone.basalt"), "size": None,
                                         "registered": True}])
        self.assertFalse(row["downloaded"])
        self.assertTrue(row["configured"], "the config names the pack even though its file is missing")


class Shared:
    """The fields the folder code reads: the --config file directory and the models page settings file."""
    def __init__(self, settings_file: str):
        self.config_dir = ""
        self.settings_file = settings_file
        self.model_dir = None


class Folder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.shared = Shared(str(self.dir / "serve-settings.json"))
        self.packs = self.dir / "packs"
        self.packs.mkdir()
        (self.packs / "Qwen4-35B-A3B-NVFP4.basalt").write_bytes(b"x" * 10)
        (self.packs / "Qwen4-35B-A3B-NVFP4.basalt.part").write_bytes(b"p" * 4)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_checked_folder_is_made_absolute_and_created(self):
        path = checked_dir(str(self.dir / "new" / "packs"))
        self.assertEqual(path, (self.dir / "new" / "packs").resolve())
        self.assertTrue(path.is_dir())

    def test_a_checked_folder_refuses_bad_values(self):
        with self.assertRaisesRegex(ValueError, "a folder path"):
            checked_dir("")
        with self.assertRaisesRegex(ValueError, "an absolute path"):
            checked_dir("relative/packs")
        plain = self.dir / "plain.txt"
        plain.write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "is not a folder"):
            checked_dir(str(plain))

    def test_the_chosen_folder_is_saved_loaded_and_cleared(self):
        self.assertIsNone(load_dir(self.shared))
        path = checked_dir(str(self.packs))
        save_dir(self.shared, path)
        self.assertEqual(self.shared.model_dir, path)
        self.assertEqual(json.loads(Path(self.shared.settings_file).read_text()), {"model_dir": str(path)})
        other = Shared(self.shared.settings_file)
        self.assertEqual(load_dir(other), path)
        clear_dir(self.shared)
        self.assertIsNone(self.shared.model_dir)
        self.assertIsNone(load_dir(self.shared))
        self.assertFalse(Path(self.shared.settings_file).exists())

    def test_the_leftover_folders_are_kept_in_the_settings_across_restarts(self):
        leftover = self.dir / "leftover-packs"
        leftover.mkdir()
        (leftover / "Left-Pack.basalt").write_bytes(b"l" * 10)
        save_leftovers(self.shared, {str(leftover)})
        self.assertEqual(load_leftovers(self.shared), {str(leftover)})
        self.assertEqual(json.loads(Path(self.shared.settings_file).read_text()), {"pack_leftovers": [str(leftover)]})
        path = checked_dir(str(self.packs))
        save_dir(self.shared, path)
        self.assertEqual(load_leftovers(self.shared), {str(leftover)}, "choosing a folder keeps the leftovers")
        clear_dir(self.shared)
        self.assertEqual(load_leftovers(self.shared), {str(leftover)}, "clearing the folder keeps the leftovers")
        fresh = Shared(self.shared.settings_file)
        attach(fresh, None)
        self.assertEqual(fresh.pack_leftovers, {str(leftover)}, "a start scans the leftover folder again")
        (leftover / "Left-Pack.basalt").unlink()
        self.assertEqual(load_leftovers(self.shared), set(), "a folder that holds no pack any more is dropped")
        save_leftovers(self.shared, set())
        self.assertFalse(Path(self.shared.settings_file).exists(), "no setting left, so the settings file goes")

    def test_a_folder_change_and_a_leftover_update_do_not_lose_each_others_key(self):
        import threading
        from unittest import mock
        from serve import model_catalog
        leftover = self.dir / "leftover-race"
        leftover.mkdir()
        (leftover / "Left-Pack.basalt").write_bytes(b"l" * 10)
        entered, release = threading.Event(), threading.Event()
        real_write = model_catalog.write_settings
        calls = []

        def slow_first_write(path, data):
            calls.append(dict(data))
            if len(calls) == 1:
                entered.set()
                release.wait(10)
            return real_write(path, data)

        answers = {}

        def change_dir():
            answers["dir"] = save_dir(self.shared, checked_dir(str(self.packs)))

        def add_leftover():
            save_leftovers(self.shared, {str(leftover)})
            answers["leftover"] = True

        with mock.patch.object(model_catalog, "write_settings", side_effect=slow_first_write):
            t1 = threading.Thread(target=change_dir)
            t1.start()
            self.assertTrue(entered.wait(5), "the folder change reached its write")
            t2 = threading.Thread(target=add_leftover)
            t2.start()
            threading.Event().wait(0.3)
            self.assertEqual(len(calls), 1, "the leftover update waits for the folder change to write")
            release.set()
            t1.join(5)
            t2.join(5)
        self.assertTrue(answers.get("leftover"), "the leftover update finished")
        saved = json.loads(Path(self.shared.settings_file).read_text())
        self.assertEqual(saved, {"model_dir": str(answers["dir"]), "pack_leftovers": [str(leftover)]},
                         "both keys are in the settings file, neither lost to the other update")

    def test_pack_count_counts_a_pack_in_parts_once(self):
        for n in (1, 2):
            (self.packs / f"Split-Model-{n:02d}.basalt").write_bytes(b"s" * 10)
        self.assertEqual(pack_count(self.packs), 2, "the single pack and the pack in parts are two packs")
        (self.packs / "Split-Model-02.basalt").unlink()
        self.assertEqual(pack_count(self.packs), 2, "the first part alone is still one pack")

    def test_a_bad_settings_file_reads_as_empty(self):
        Path(self.shared.settings_file).write_text("not json", encoding="utf-8")
        self.assertIsNone(load_dir(self.shared))

    def test_the_chosen_folder_is_scanned_and_becomes_the_download_directory(self):
        out = catalog(None, None, docs=self._docs(), model_dir=self.packs)
        self.assertEqual(out["dir"], str(self.packs))
        self.assertTrue(out["custom"])
        row = next(m for m in out["models"] if m["id"] == "Qwen4-35B-A3B")
        self.assertTrue(row["downloaded"])
        self.assertFalse(row["configured"])
        self.assertEqual([p["file"] for p in row["packs"]], ["Qwen4-35B-A3B-NVFP4.basalt"])
        self.assertEqual(pack_dir(None, None, self.packs), self.packs)
        self.assertEqual(pack_count(self.packs), 1)

    def _docs(self):
        docs = self.dir / "docs.json"
        docs.write_text(json.dumps({"models": [
            {"id": "Qwen4-35B-A3B", "name": "Qwen4 35B A3B", "type": "moe", "maxContext": 1048576,
             "input": ["text"], "maxGpus": 1, "expertsInRam": True, "pack": None, "guide": "qwen4.md"},
        ]}), encoding="utf-8")
        return docs
