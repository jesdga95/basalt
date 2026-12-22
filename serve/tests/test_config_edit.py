"""Salty's config changes: the text edit, what may be proposed, and the file on disk."""
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import config_edit, flag_table
from serve.config import read_config, settings_view
from serve.config_edit import MODEL_KEYS, SERVER_KEYS, Conflict, ConfigEditor, changed_lines, checked_changes, edit_text
from tools.flags.table import ACCESS, problems

TEXT = """// my box
{
  "version": 2,
  "engine": {
    "kv": "int8", // half of fp16
    "max-context": 32768 // plenty
  },
  "models": [
    // the big one
    { "model": "a/Big.basalt", "alias": "big", "gpu": 0 },
    {
      "model": "b/Small.basalt",
      "temperature": 0.6,   // calm

      // a note at the end
    },
    { "model": "b/Small.basalt", "alias": "twin" }
  ]
}
""".replace('0.6,   // calm', '0.6   // calm')


def lines(old, new):
    return [(x["op"], x["text"].strip()) for x in changed_lines(old, new)]


class Text(unittest.TestCase):
    def edit(self, target, changes, text=TEXT):
        new = edit_text(text, target, changes)
        read_config("x.json", new) if "models" in text else None
        return new

    def test_a_value_changes_alone(self):
        self.assertEqual(self.edit("engine", {"kv": "nvfp4"}), TEXT.replace('"int8", // half', '"nvfp4", // half'))
        self.assertEqual(self.edit(0, {"gpu": 1}), TEXT.replace('"gpu": 0 }', '"gpu": 1 }'))

    def test_a_new_key_joins_the_block_the_way_it_is_written(self):
        # on its own line, after the last key's comment
        self.assertEqual(self.edit("engine", {"spec": 6}),
                         TEXT.replace("32768 // plenty\n", '32768, // plenty\n    "spec": 6\n'))
        self.assertEqual(self.edit(0, {"gpu": "0,1", "gpu-mode": "peer"}),
                         TEXT.replace('"gpu": 0 }', '"gpu": "0,1", "gpu-mode": "peer" }'))
        self.assertEqual(self.edit(1, {"top-k": 40}), TEXT.replace("0.6   // calm\n", '0.6,   // calm\n      "top-k": 40\n'))
        self.assertEqual(self.edit(2, {"top-k": 40}), TEXT.replace('"twin" }', '"twin", "top-k": 40 }'))

    def test_removing_a_key(self):
        self.assertEqual(self.edit("engine", {"kv": None}), TEXT.replace('    "kv": "int8", // half of fp16\n', ""))
        self.assertEqual(self.edit("engine", {"max-context": None}),
                         TEXT.replace('"int8", //', '"int8" //').replace('    "max-context": 32768 // plenty\n', ""))
        self.assertEqual(self.edit(0, {"gpu": None}), TEXT.replace(', "gpu": 0 }', " }"))
        self.assertEqual(edit_text('{"engine": {"kv": "int8", "spec": 4}}', "engine", {"kv": None}), '{"engine": {"spec": 4}}')
        self.assertEqual(edit_text('{"engine": {"kv": "int8"}}', "engine", {"kv": None}), '{"engine": {}}')
        self.assertEqual(json.loads(edit_text('{"engine": {"kv": "int8",\n "spec": 4}}', "engine", {"spec": None})),
                         {"engine": {"kv": "int8"}})

    def test_missing_and_empty_blocks(self):
        self.assertEqual(self.edit("server", {"lazy": True, "max-queue": 4}),
                         TEXT.replace("\n  ]\n}", '\n  ],\n  "server": { "lazy": true, "max-queue": 4 }\n}'))
        one = '{"version":2,"models":[{"model":"m"}]}'
        self.assertEqual(self.edit("engine", {"kv": "int8"}, one), one[:-1] + ', "engine": { "kv": "int8" }}')
        self.assertEqual(edit_text('{"engine": {}}', "engine", {"kv": "int8"}), '{"engine": { "kv": "int8" }}')
        self.assertEqual(edit_text('{\n  "engine": {\n    // none yet\n  }\n}', "engine", {"kv": "int8"}),
                         '{\n  "engine": {\n    "kv": "int8"\n    // none yet\n  }\n}')
        self.assertEqual(edit_text('{\n  "engine": {\n    "a": 1 }\n}', "engine", {"kv": "int8"}),
                         '{\n  "engine": {\n    "a": 1,\n    "kv": "int8" }\n}')

    def test_windows_line_ends_and_paths(self):
        text = '{\r\n  "models": [\r\n    {\r\n      "model": "C:\\\\packs\\\\{Big}, \\"v2\\" // x.basalt", // drive C\r\n      "kv": "int8"\r\n    }\r\n  ]\r\n}\r\n'
        new = self.edit(0, {"spec": 6, "kv": "fp8"}, text)
        self.assertEqual(new, text.replace('"kv": "int8"\r\n', '"kv": "fp8",\r\n      "spec": 6\r\n'))
        self.assertNotIn("\n", new.replace("\r\n", ""))

    def test_other_spellings_of_a_key(self):
        self.assertEqual(edit_text('{"engine": {"max_context": 1}}', "engine", {"max-context": 2}), '{"engine": {"max_context": 2}}')
        with self.assertRaisesRegex(ValueError, "twice"):
            edit_text('{"engine": {"max_context": 1, "max-context": 3}}', "engine", {"max-context": 2})

    def test_every_edit_keeps_the_rest(self):
        # each key of each block set, added and removed: the file parses, and only that block's object changed
        before = read_config("x", TEXT)
        for target in ("engine", "server", 0, 1, 2):
            for changes in ({"kv": "fp8"}, {"spec": 3, "kv": None}, {"gpu": None}, {"temperature": None, "a": 1, "b": 2}):
                with self.subTest(target=target, changes=changes):
                    after = read_config("x", self.edit(target, changes))
                    block = dict(before["models"][target] if isinstance(target, int) else before.get(target, {}))
                    block.update({k: v for k, v in changes.items() if v is not None})
                    for k in [k for k, v in changes.items() if v is None]:
                        block.pop(k, None)
                    want = json.loads(json.dumps(before))
                    if isinstance(target, int):
                        want["models"][target] = block
                    elif block or target in want:
                        want[target] = block
                    self.assertEqual(after, want)


class Allowed(unittest.TestCase):
    def refused(self, why, changes, block="entry"):
        with self.assertRaisesRegex(ValueError, why):
            checked_changes(block, changes)

    def test_nothing_about_files_programs_or_access_is_on_the_list(self):
        keys = {*SERVER_KEYS, *MODEL_KEYS}
        self.assertFalse(keys & ACCESS)
        table = flag_table.load()
        for key in ACCESS:
            if key in table["server"]:
                for block in ("engine", "server", "entry"):
                    self.refused("can't be changed from the chat", {key: "x"}, block)
        # everything not marked is refused, engine flags too
        for section in ("server", "engine"):
            for key in set(table[section]) - keys:
                self.refused("can't be changed from the chat", {key: 1})
        # spellings the config reader accepts do not get around it
        for key in ("--engine-bin", "ENGINE_BIN", " api_key ", "vision_exe", "Control-Vector"):
            self.refused("can't be changed|not a setting", {key: "x"})

    def test_the_table_refuses_the_marker_on_a_path_or_access_flag(self):
        import copy
        for section, key in (("server", "engine-bin"), ("server", "cors-origin"), ("server", "vision-exe"), ("server", "image-dir"),
                             ("engine", "conversation-cache-dir"), ("engine", "control-vector"), ("engine", "exp"),
                             ("engine", "diag-gpu-check"), ("engine", "trace-dir"), ("engine", "expert-profile")):
            table = copy.deepcopy(flag_table.load())
            table[section][key].setdefault("flag", {})["salty"] = True
            with self.subTest(key=key):
                self.assertTrue([p for p in problems(table, ["x"]) if key in p and "salty" in p])

    def test_wrong_keys_are_explained(self):
        self.refused("did you mean max-context", {"max-contxt": 1})
        self.refused("target server", {"max-queue": 1})
        self.refused("target engine", {"kv": "int8"}, "server")
        self.refused("object of config keys", '{"kv": "int8"}')
        self.refused("object of config keys", {})
        self.refused("given twice", {"max-context": 1, "max_context": 2})
        self.refused("at most", {f"k{i}": 1 for i in range(17)})

    def test_wrong_values(self):
        for value in ("/etc/passwd", "../x", "--no-pool", "-1", "a b", "", "x\ny", "C:\\x", "http://a", "\u202eint8", "a" * 65):
            self.refused("not a value", {"kv": value})
        for value in ({"a": 1}, [], [["x"]], [True], ["0", "1"], float("nan"), float("inf")):
            self.refused("give one value", {"gpu": value})
        self.refused("is not one of fp16", {"kv": "q8_0"})
        self.refused("is not one of", {"drafter": "eagle"})
        self.refused("takes a value", {"max-context": True})
        self.refused("is a switch", {"resident-experts": "yes"})
        self.refused("takes a number", {"rope-scale": "two"})
        self.assertEqual(checked_changes("entry", {"--Max_Context": 65536, "gpu": [0, 1], "relaxed-drafting": True, "kv": None}),
                         {"max-context": 65536, "gpu": [0, 1], "relaxed-drafting": True, "kv": None})


class File(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.path = self.dir / "basalt_config.json"
        self.path.write_text(TEXT)

    def editor(self, *cli, path=None, **kw):
        path = str(path or self.path)
        return ConfigEditor(path, ["--mock-engine", "--config", path, *cli], **kw)

    def save(self, editor, target, changes):
        return editor.save(target, changes, editor.propose(target, changes, True)["revision"])

    def test_a_proposal_writes_nothing(self):
        p = self.editor().propose("big", {"gpu": [0, 1], "gpu-mode": "peer"}, True)
        self.assertEqual((p["target"], p["block"], p["name"], p["file"]), ("models[0]", "entry", "big", "basalt_config.json"))
        self.assertEqual([x["op"] for x in p["lines"]], ["-", "+"])
        self.assertIn('"gpu": [0, 1], "gpu-mode": "peer"', p["lines"][1]["text"])
        self.assertEqual(p["changes"], [{"key": "gpu", "from": 0, "to": [0, 1]}, {"key": "gpu-mode", "from": None, "to": "peer"}])
        self.assertEqual((self.path.read_text(), os.listdir(self.dir)), (TEXT, ["basalt_config.json"]))

    def test_targets(self):
        e = self.editor(served=lambda: [("Served Big", "Big.basalt"), ("s1", "Small.basalt"), ("twin", "Small.basalt")])
        for name, want in (("BIG", 0), ("a/Big.basalt", 0), ("Big.basalt", 0), ("big", 0), ("served big", 0), ("s1", 1),
                           ("models[1]", 1), ("twin", 2), ("engine", None)):
            with self.subTest(name=name):
                got = e.propose(name, {"spec": 3}, True)["target"]
                self.assertEqual(got, "engine" if want is None else f"models[{want}]")
        with self.assertRaisesRegex(ValueError, r"2 entries are called Small.basalt.*models\[1\] \(Small.basalt\), models\[2\] \(twin\)"):
            e.propose("Small.basalt", {"spec": 3}, True)
        with self.assertRaisesRegex(ValueError, "no model is called.*engine, server, big, Small.basalt, twin"):
            e.propose("models[7]", {"spec": 3}, True)
        for bad in (None, "", 3, ["engine"]):
            with self.assertRaisesRegex(ValueError, "target must be"):
                e.propose(bad, {"spec": 3}, True)

    def test_the_starts_own_checks(self):
        e = self.editor()
        for target, changes, why in (("big", {"gpu": [0, 1]}, "set gpu-mode"), ("engine", {"max-context": "lots"}, "integer"),
                                     ("engine", {"max-context": 32768.0}, "integer"), ("big", {"top-p": 3}, "top_p"),
                                     ("server", {"max-loaded-models": 0}, "at least 1"), ("big", {"max-running": 999}, "1..64"),
                                     ("server", {"model-cache-mib": 1000}, "model-cache")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, f"would not start.*{why}"):
                e.propose(target, changes, True)
        with self.assertRaisesRegex(ValueError, "already says so"):
            e.propose("engine", {"kv": "int8"}, True)
        with self.assertRaisesRegex(ValueError, "already says so"):
            e.propose("engine", {"spec": None}, True)
        self.path.write_text(TEXT.replace('"gpu": 0', '"gpu": "0,1"'))
        with self.assertRaisesRegex(ValueError, "already has an error.*gpu-mode"):
            e.propose("engine", {"spec": 6}, True)
        self.path.write_text(TEXT.replace('"twin" }', '"twin", }'))         # the reader takes no trailing comma
        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            e.propose("engine", {"spec": 6}, True)
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "can't be read"):
            e.propose("engine", {"spec": 6}, True)

    def test_a_flag_the_model_lacks(self):
        with mock.patch.object(config_edit, "flag_refused", return_value=True) as ask, \
                mock.patch("serve.config_check.engine_flags_of", return_value=None):
            with self.assertRaisesRegex(ValueError, "this model has no setting drafter"):
                self.editor(engine_bin="basalt").propose("big", {"drafter": "mtp"}, True)
        self.assertEqual(ask.call_args[0], ("basalt", str(self.dir / "a/Big.basalt"), ["--drafter", "mtp"]))

    def test_what_keeps_a_change_from_working(self):
        p = self.editor("--max-context=8192", "--kv", "fp8").propose("engine", {"kv": "nvfp4", "max-context": 65536, "temperature": 1}, True)
        self.assertEqual(p["notes"], [{"kind": "command-line", "key": "kv"}, {"kind": "command-line", "key": "max-context"},
                                      {"kind": "own", "key": "temperature", "names": ["Small.basalt"]}])

    def test_save_keeps_the_file_and_a_backup(self):
        os.chmod(self.path, 0o640)
        raw = b"\xef\xbb\xbf" + TEXT.encode()
        self.path.write_bytes(raw)
        e = self.editor()
        done = self.save(e, "engine", {"max-context": 65536})
        self.assertEqual((done["status"], done["backup"]), ("saved", "basalt_config.prev.json"))
        self.assertEqual(self.path.read_bytes(), raw.replace(b"32768", b"65536"))
        prev = self.dir / "basalt_config.prev.json"
        self.assertEqual(prev.read_bytes(), raw)
        for f in (self.path, prev):
            self.assertEqual(stat.S_IMODE(os.stat(f).st_mode), 0o640)
        self.assertEqual(sorted(os.listdir(self.dir)), ["basalt_config.json", "basalt_config.prev.json"])
        # a second save keeps the version from before the first; an edit by hand in between is kept instead
        self.save(e, "engine", {"spec": 6})
        self.assertEqual(prev.read_bytes(), raw)
        mine = self.path.read_text("utf-8-sig") + "// by hand\n"
        self.path.write_text(mine)
        self.save(e, "engine", {"spec": 7})
        self.assertEqual(prev.read_text(), mine)
        # and so is the file a new start read
        now = self.path.read_text()
        self.save(self.editor(), "engine", {"spec": 8})
        self.assertEqual(prev.read_text(), now)

    def test_a_file_changed_since_is_a_conflict(self):
        e = self.editor()
        revision = e.propose("engine", {"spec": 6}, True)["revision"]
        self.path.write_text(TEXT + "\n")
        for r in (revision, None, "", 5):
            with self.assertRaises(Conflict):
                e.save("engine", {"spec": 6}, r)
        self.assertEqual((self.path.read_text(), len(os.listdir(self.dir))), (TEXT + "\n", 1))

    def test_a_change_between_the_check_and_the_write_is_a_conflict(self):
        e = self.editor()
        revision = e.propose("engine", {"spec": 6}, True)["revision"]
        edit = e._edit

        def late(*a):
            out = edit(*a)
            self.path.write_text("other")
            return out
        with mock.patch.object(e, "_edit", late), self.assertRaises(Conflict):
            e.save("engine", {"spec": 6}, revision)
        self.assertEqual(self.path.read_text(), "other")

    def test_a_failed_write_leaves_the_file(self):
        e = self.editor()
        revision = e.propose("engine", {"spec": 6}, True)["revision"]
        with mock.patch("serve.config_edit.os.replace", side_effect=PermissionError(13, "denied")), self.assertRaises(OSError):
            e.save("engine", {"spec": 6}, revision)
        self.assertEqual((self.path.read_text(), os.listdir(self.dir)), (TEXT, ["basalt_config.json"]))

    @unittest.skipIf(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0, "needs file modes that bind")
    def test_a_read_only_file_or_folder_gives_lines_to_paste(self):
        for what in (self.path, self.dir):
            mode = stat.S_IMODE(os.stat(what).st_mode)
            os.chmod(what, mode & ~0o222)
            try:
                p = self.editor().propose("engine", {"spec": 6, "kv": None}, True)
            finally:
                os.chmod(what, mode)
            self.assertEqual(p["paste"], "read-only")
            self.assertNotIn("revision", p)
            self.assertEqual(p["lines"], [{"op": "+", "text": '"spec": 6'}, {"op": "-", "text": '"kv"'}])

    def test_a_caller_who_may_not_save_sees_no_line_of_the_file(self):
        self.path.write_text(TEXT.replace("half of fp16", "token s3cret"))
        self.assertIn("s3cret", json.dumps(self.editor().propose("engine", {"kv": "fp8"}, True)))
        p = self.editor().propose("engine", {"kv": "fp8"}, False)
        self.assertEqual((p["paste"], p["lines"]), ("remote", [{"op": "+", "text": '"kv": "fp8"'}]))
        self.assertNotIn("s3cret", json.dumps(p))

    @unittest.skipIf(os.name == "nt", "symlinks need a right on Windows")
    def test_a_symlink_stays_and_its_target_changes(self):
        (self.dir / "dots").mkdir()
        real = self.dir / "dots" / "basalt.json"
        self.path.rename(real)
        self.path.symlink_to(real)
        self.save(self.editor(), "engine", {"spec": 6})
        self.assertTrue(self.path.is_symlink())
        self.assertIn('"spec": 6', real.read_text())
        self.assertEqual((self.dir / "dots" / "basalt.prev.json").read_text(), TEXT)

    def test_no_config_file(self):
        e = ConfigEditor(None, ["--model", "m.basalt", "--engine-bin", "basalt"])
        p = e.propose("m", {"gpu": [0, 1], "gpu-mode": "peer", "kv": "int8", "resident-experts": True}, True)
        self.assertEqual((p["paste"], p["lines"]), ("no-file", [{"op": "+", "text": "--gpu 0,1 --gpu-mode peer --kv int8 --resident-experts"}]))
        with self.assertRaisesRegex(ValueError, "set gpu-mode"):
            e.propose("m", {"gpu": [0, 1]}, True)
        with self.assertRaisesRegex(ValueError, "integer"):
            e.propose("m", {"max-context": "lots"}, True)
        with self.assertRaisesRegex(ValueError, "leave out"):
            e.propose("m", {"kv": None}, True)
        with self.assertRaisesRegex(ValueError, "without a config file"):
            e.save("m", {"kv": "int8"}, "x")

    def test_the_view_shows_a_saved_change_beside_the_running_settings(self):
        e = self.editor()
        started = settings_view(str(self.path), [])
        self.assertNotIn("config_on_disk", e.view(started))
        self.assertIn("max-context", e.view(started)["editable"]["model"])
        self.save(e, "engine", {"spec": 6})
        view = e.view(started)
        self.assertEqual((view["config"]["engine"].get("spec"), view["config_on_disk"]["engine"]["spec"]), (None, 6))


if __name__ == "__main__":
    unittest.main()
