"""Salty's config changes: the text edit, what may be proposed, and the file on disk."""
import json
import os
import shlex
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import config_edit, flag_table
from serve.config import read_config, settings_view
from serve.config_edit import BY_HAND, ENGINE_KEYS, ENTRY_KEYS, SERVER_KEYS, Conflict, ConfigEditor, checked_changes, edit_text, remove_block
from tools.flags.table import problems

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
        twice = '{"engine": {"max_context": 1, "max-context": 3}}'      # the last one counts
        self.assertEqual(edit_text(twice, "engine", {"max-context": 2}), '{"engine": {"max-context": 2}}')
        self.assertEqual(edit_text(twice, "engine", {"max-context": None}), '{"engine": {}}')

    def test_adding_an_entry(self):
        new = {"model": "c/N\u00eb//w {1}.basalt", "alias": "n"}
        line = '{ "model": "c/N\u00eb//w {1}.basalt", "alias": "n" }'
        self.assertEqual(self.edit("new", new), TEXT.replace('"twin" }\n', f'"twin" }},\n    {line}\n'))
        for before, after in (('{"models": []}', f'{{"models": [{line}]}}'),
                              ('{\n  "models": [] // none\n}', f'{{\n  "models": [\n    {line}\n  ] // none\n}}'),
                              ('{\r\n  "models": [\r\n    // none\r\n  ]\r\n}', f'{{\r\n  "models": [\r\n    {line}\r\n    // none\r\n  ]\r\n}}'),
                              ('{"models": [{"model": "a"}]}', f'{{"models": [{{"model": "a"}}, {line}]}}')):
            self.assertEqual(self.edit("new", new, before), after)

    def test_a_new_entry_is_written_like_the_one_before_it(self):
        new = {"model": "n.basalt", "alias": "n"}
        for nl in ("\n", "\r\n"):
            for before, after in (('{\n  "models": [\n    { // big\n      "model": "a" // x\n    } // last\n  ]\n}',
                                   '{\n  "models": [\n    { // big\n      "model": "a" // x\n    }, // last\n    {\n      "model": "n.basalt",\n      "alias": "n"\n    }\n  ]\n}'),
                                  ('{ "models": [{\n\t"model": "a"\n}] }',
                                   '{ "models": [{\n\t"model": "a"\n}, {\n\t"model": "n.basalt",\n\t"alias": "n"\n}] }'),
                                  ('{\n  "models": [\n    { "model": "a",\n      "gpu": 0 }\n  ]\n}',
                                   '{\n  "models": [\n    { "model": "a",\n      "gpu": 0 },\n    { "model": "n.basalt", "alias": "n" }\n  ]\n}')):
                self.assertEqual(self.edit("new", new, before.replace("\n", nl)), after.replace("\n", nl))

    def test_removing_an_entry_or_a_block(self):
        self.assertEqual(remove_block(TEXT, 0), TEXT.replace('    { "model": "a/Big.basalt", "alias": "big", "gpu": 0 },\n', ""))
        i, j = TEXT.index('    {\n      "model": "b/Small'), TEXT.index('    { "model": "b/Small.basalt", "alias": "twin"')
        self.assertEqual(remove_block(TEXT, 1), TEXT[:i] + TEXT[j:])
        self.assertEqual(remove_block(TEXT, 2), TEXT.replace('    },\n    { "model": "b/Small.basalt", "alias": "twin" }\n', "    }\n"))
        self.assertEqual(remove_block('{"models": [{"model": "a"}, {"model": "b"}]}', 0), '{"models": [{"model": "b"}]}')
        self.assertEqual(remove_block('{"models": [{"model": "a"}, {"model": "b"}]}', 1), '{"models": [{"model": "a"}]}')
        for i in range(3):
            left = read_config("x", TEXT)["models"]
            del left[i]
            self.assertEqual(read_config("x", remove_block(TEXT, i))["models"], left)
        gone = remove_block(TEXT, "engine")
        self.assertNotIn("engine", read_config("x", gone))
        self.assertIn("// my box", gone)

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

    def test_every_key_is_either_open_or_refused_with_where_to_set_it(self):
        table = flag_table.load()
        for block, keys in (("server", SERVER_KEYS), ("engine", ENGINE_KEYS), ("entry", ENTRY_KEYS)):
            for key in keys:
                with self.subTest(block=block, key=key):
                    if key in BY_HAND:
                        where = 'under "server"' if block == "server" else 'in the model\'s entry or under "engine"'
                        self.refused(f"^{key} can't be changed from the chat. Tell the user to set it by hand in the config file {where}, "
                                     f"or on the command line with --{key}$", {key: "x"}, block)
                        self.refused("can't be changed from the chat", {key: None}, block)
                    else:
                        self.assertEqual(checked_changes(block, {key: None}) if key != "model" else {key: None}, {key: None})
        for block in ("server", "engine", "entry"):
            for key in ("api-key", "api-key-file"):
                self.refused("by hand only on the command line, with --api-key or --api-key-file; a config file can't hold an API key$", {key: "x"}, block)
            self.refused("by hand on the command line only$", {"engine-bin": "x"}, block)
        # who gets in, programs and diagnostics, by name: a mark that goes missing shows here
        self.assertLessEqual({"api-key", "api-key-file", "host", "web-host", "listen-fd", "allowed-host", "cors-origin", "image-url-host", "image-dir",
                              "image-remote-only", "vision-exe", "engine-bin", "debug", "trace-dir", "draft-log", "exp", "totals-file",
                              *(k for k in table["engine"] if k.startswith(("diag-", "dump-", "trace-")))}, BY_HAND)
        self.assertFalse({"port", "conversation-cache-disk-mib", "conversation-cache-dir", "idle-unload", "kv", "alias", "model",
                          "max-context", "gpu", "spec", "max-queue", "request-lines"} & BY_HAND)
        # spellings the config reader accepts do not get around it
        for key in ("--host", "HOST", " vision_exe ", "Cors_Origin", "--API-KEY"):
            self.refused("can't be changed from the chat", {key: "x"}, "server")

    def test_a_new_path_access_or_diagnostic_flag_needs_a_mark_and_is_refused_until_then(self):
        import copy
        table = copy.deepcopy(flag_table.load())
        for section in ("server", "engine"):
            for key, flag in (("new-exe", {"value": "PATH"}), ("extra-origin", {"value": "X"}), ("dump-new", {}), ("notes", {"value": "FILE"})):
                table[section][key] = {"flag": {**flag, **({"type": "string"} if flag and section == "engine" else {})}, "help": "x"}
                self.assertTrue(flag_table.by_hand(key, table[section][key]))
                self.assertTrue([p for p in problems(table, ["x"]) if key in p and "by_hand" in p], key)
                table[section][key]["flag"]["by_hand"] = False
                self.assertFalse([p for p in problems(table, ["x"]) if key in p and "by_hand" in p], key)

    def test_wrong_keys_are_explained(self):
        self.refused("did you mean max-context", {"max-contxt": 1})
        self.refused("target server", {"max-queue": 1})
        self.refused("target engine", {"kv": "int8"}, "server")
        self.refused("object of config keys", '{"kv": "int8"}')
        self.refused("object of config keys", {})
        self.refused("given twice", {"max-context": 1, "max_context": 2})
        self.refused("at most", {f"k{i}": 1 for i in range(65)})
        self.refused("use its name as target", {"alias": "x"}, "engine")
        self.refused("remove: true", {"model": None})

    def test_wrong_values(self):
        for value in ("--no-pool", "-x", "- a", "--model=/x"):
            self.refused("can't start with a dash", {"alias": value})
        for value in ("a\nb", "a\x00", "a\u202eb", "a\u200bb", "a\u2028b"):
            self.refused("does not show", {"alias": value})
        for value in ("", "  ", "a" * 5000):
            self.refused("empty or too long", {"alias": value})
        for value in ({"a": 1}, [], [["x"]], [True], float("nan"), float("inf")):
            self.refused("give a number", {"gpu": value})
        for value in ('x", "vision-exe": "/bin/sh', "a // b", "C:\\x\\y", "/m/Mod\u00e8le (1).basalt", "http://a", "-1"):
            self.assertEqual(checked_changes("entry", {"alias": value}), {"alias": value})      # one value, whatever it holds
            text = edit_text('{"models": [{"model": "m"}]}', 0, {"alias": value})
            self.assertEqual(read_config("x", text)["models"], [{"model": "m", "alias": value}])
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
        self.assertNotIn("paste", p)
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

    def test_targets_match_a_full_served_pack_path(self):
        from serve.config_edit import served_matches
        path = self.dir / "paths.json"
        path.write_text(json.dumps({"version": 2, "models": [{"model": "one/Same.basalt", "alias": "one"},
                                                             {"model": "two/Same.basalt", "alias": "two"}]}) + "\n")
        one, two = self.dir / "one/Same.basalt", self.dir / "two/Same.basalt"
        e = self.editor(path=path, served=lambda: [("two-live", "Same.basalt", str(two)),
                                                   ("one-live", "Same.basalt", str(one))])
        self.assertEqual(e.propose("one-live", {"spec": 3}, True)["target"], "models[0]")
        self.assertEqual(e.propose("two-live", {"spec": 3}, True)["target"], "models[1]")
        self.assertTrue(served_matches(("one-live", "Same.basalt", str(one)), one))
        self.assertFalse(served_matches(("one-live", "Same.basalt", str(one)), two))
        self.assertTrue(served_matches(("bare", "Same.basalt"), two))  # no full path recorded: the name still guards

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

    def test_add_rename_and_remove_a_model(self):
        e = self.editor()
        p = e.propose("new", {"alias": "third", "kv": "int8", "model": "c/Third.basalt"}, True)
        self.assertEqual((p["op"], p["target"], p["name"], [c["key"] for c in p["changes"]]), ("add", "new", "third", ["model", "alias", "kv"]))
        e.save("new", {c["key"]: c["to"] for c in p["changes"]}, p["revision"])
        self.assertIn('\n    { "model": "c/Third.basalt", "alias": "third", "kv": "int8" }\n', self.path.read_text())
        self.save(e, "third", {"alias": "coder", "model": "d/Other.basalt"})
        self.assertEqual(read_config(str(self.path))["models"][3], {"model": "d/Other.basalt", "alias": "coder", "kv": "int8"})
        with self.assertRaisesRegex(ValueError, "names two models"):
            e.propose("coder", {"alias": "big"}, True)
        for name in ("coder", "twin", "big"):
            p = e.propose(name, None, True, True)
            self.assertEqual((p["op"], {c["to"] for c in p["changes"]}), ("remove", {None}))
            e.save(name, None, p["revision"], True)
        self.assertEqual([m["model"] for m in read_config(str(self.path))["models"]], ["b/Small.basalt"])
        self.assertIn("// the big one", self.path.read_text())
        with self.assertRaisesRegex(ValueError, "only model"):
            e.propose("Small.basalt", None, True, True)
        for target, changes, why in (("new", {"alias": "x"}, 'needs "model"'), ("new", {"model": None}, "remove: true"), ("nope", None, "no model is called")):
            with self.assertRaisesRegex(ValueError, why):
                e.propose(target, changes, True, changes is None)
        for target, changes in (("new", None), ("server", None), ("Small.basalt", {"kv": "int8"})):
            with self.assertRaises(ValueError):
                e.propose(target, changes, True, True)

    def test_adding_to_an_empty_list(self):
        self.path.write_text('{\n  "version": 2,\n  "models": []\n}\n')
        self.save(self.editor(), "new", {"model": "a.basalt"})
        self.assertEqual(self.path.read_text(), '{\n  "version": 2,\n  "models": [\n    { "model": "a.basalt" }\n  ]\n}\n')

    def test_a_block_with_settings_only_a_person_changes_stays(self):
        self.path.write_text(TEXT.replace('  "engine": {', '  "server": { "port": 81, "host": "0.0.0.0" },\n  "engine": {'))
        with self.assertRaisesRegex(ValueError, "^host can't be changed"):
            self.editor().propose("server", None, True, True)
        p = self.editor().propose("server", {"port": 82}, True)
        self.assertEqual(p["changes"], [{"key": "port", "from": 81, "to": 82}])

    def test_packs_on_disk(self):
        (self.dir / "a").mkdir()
        for n in ("Big.basalt", "Other.basalt", "Split-01.basalt", "Split-02.basalt", "notes.txt"):
            (self.dir / "a" / n).touch()
        e, a = self.editor(), str(self.dir / "a")
        packs = [os.path.join(a, "Other.basalt"), os.path.join(a, "Split-01.basalt")]
        self.assertEqual(e.view(settings_view(str(self.path), []))["packs"], packs)
        # a name alone finds the one pack it can mean; not for a caller who may not save, who learns nothing about the disk
        self.assertEqual(e.propose("new", {"model": "other"}, True)["changes"][0]["to"], packs[0])
        self.assertEqual(e.propose("new", {"model": "other"}, False)["changes"][0]["to"], "other")

    def test_a_model_file_that_is_not_there(self):
        (self.dir / "a").mkdir()
        (self.dir / "b").mkdir()
        for n in ("a/Big.basalt", "b/Small.basalt"):
            (self.dir / n).touch()
        e = ConfigEditor(str(self.path), ["--config", str(self.path), "--engine-bin", "basalt"], "basalt")
        with mock.patch.object(config_edit, "flag_refused", return_value=False) as ask, \
                mock.patch("serve.config_check.engine_flags_of", return_value=None):
            with self.assertRaisesRegex(ValueError, "would not start.*file not found.*gone.basalt"):
                e.propose("big", {"model": "a/gone.basalt"}, True)
            self.assertFalse(ask.called)
            self.assertEqual(e.propose("big", {"model": "/etc/gone", "kv": "int8"}, False)["paste"], "remote")
            self.assertFalse(ask.called, "nothing runs or is looked up for a caller who may not save")
            self.assertEqual(e.propose("big", {"spec": 6}, True)["changes"][0]["to"], 6)

    CARDS = [{"index": 0, "name": "RTX 5090", "gib": 32}, {"index": 1, "name": "RTX 5060 Ti", "gib": 16}]

    def test_a_card_this_machine_does_not_have(self):
        e = self.editor(cards=lambda: self.CARDS)
        for changes, n in (({"gpu": [0, 2], "gpu-mode": "peer"}, 2), ({"gpu": "3"}, 3), ({"gpu": 7}, 7)):
            with self.assertRaisesRegex(ValueError, rf"^gpu: this machine has no card {n}\. Its cards: 0 \(RTX 5090, 32 GiB\), 1 \(RTX 5060 Ti, 16 GiB\)$"):
                e.propose("big", changes, True)
            self.assertEqual(e.propose("big", changes, False)["paste"], "remote")        # who may not save is told nothing
            self.assertNotIn("paste", self.editor().propose("big", changes, True))       # cards not known: nothing to say
        self.assertEqual(e.propose("big", {"gpu": "0,1", "gpu-mode": "peer"}, True)["op"], "set")
        self.assertEqual(e.propose("big", {"gpu": "all", "gpu-mode": "peer"}, True)["op"], "set")
        self.assertEqual(e.view({})["cards"], self.CARDS)
        with mock.patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with self.assertRaisesRegex(ValueError, "vision: this machine has no card 4"):
                e.propose("big", {"vision": 4}, True)

    def test_the_size_of_a_new_pack(self):
        (self.dir / "p").mkdir()
        sizes = {"One.basalt": 3, "Two-01.basalt": 2, "Two-02.basalt": 1.5, "Twofold-02.basalt": 9}
        for name in sizes:
            (self.dir / "p" / name).touch()
        # Keep real part discovery without allocating giant files on non-sparse filesystems.
        real_stat = Path.stat

        def pack_stat(path, *args, **kwargs):
            info = real_stat(path, *args, **kwargs)
            if path.parent == self.dir / "p" and path.name in sizes:
                return os.stat_result((*info[:6], int(sizes[path.name] * 2**30), *info[7:]))
            return info

        e = self.editor(cards=lambda: self.CARDS)
        with mock.patch.object(Path, "stat", pack_stat):
            for name, gib in (("One", 3.0), ("Two-01", 3.5)):
                self.assertEqual(e.propose("new", {"model": f"p/{name}.basalt"}, True)["pack"], {"gib": gib, "cards": self.CARDS})
        self.assertNotIn("pack", e.propose("new", {"model": "p/One.basalt"}, False))
        self.assertNotIn("pack", e.propose("big", {"spec": 6}, True))

    def test_the_cards_of_this_machine(self):
        from serve.util import telemetry

        class Card:
            def __init__(self, i): self.i = i
            def ok(self): return self.i != 2
            def name(self): return f"NVIDIA GeForce RTX {self.i}"
            def read(self): return {"mem_total": 32 * 2**30 - 5}
        card = lambda place, n: {"index": place, "name": f"RTX {n}", "gib": 32}

        class Lib:
            @staticmethod
            def nvmlDeviceGetCount_v2(out):
                out._obj.value = 4
                return 0
        with mock.patch.dict(os.environ), mock.patch.object(telemetry, "_load_nvml", return_value=Lib):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(telemetry.machine_cards(Card), [card(0, 0), card(1, 1), card(3, 3)])
            os.environ["CUDA_VISIBLE_DEVICES"] = "3,0"                                   # numbers count within the list
            self.assertEqual(telemetry.machine_cards(Card), [card(0, 3), card(1, 0)])
            for unknown in ("", "GPU-1234"):
                os.environ["CUDA_VISIBLE_DEVICES"] = unknown
                self.assertEqual(telemetry.machine_cards(Card), [])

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
        if os.name == "posix":                            # Windows chmod keeps only the read-only bit, so the mode is not its own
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
            self.assertEqual(p["add"], '"spec": 6')
            self.assertEqual(p["changes"], [{"key": "spec", "from": None, "to": 6}, {"key": "kv", "from": "int8", "to": None}])

    def test_a_proposal_carries_no_other_text_of_the_file(self):
        self.path.write_text(TEXT.replace("half of fp16", "token s3cret"))
        self.assertNotIn("s3cret", json.dumps(self.editor().propose("engine", {"kv": "fp8"}, True)))
        p = self.editor().propose("engine", {"kv": "fp8", "spec": 6}, False)
        self.assertEqual((p["paste"], p["add"]), ("remote", '"kv": "fp8",\n"spec": 6'))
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
        pack = self.dir / "m.basalt"
        pack.touch()
        e = ConfigEditor(None, ["--model", str(pack), "--engine-bin", "basalt"])
        p = e.propose("m", {"gpu": [0, 1], "gpu-mode": "peer", "kv": "int8", "resident-experts": True}, True)
        self.assertEqual((p["paste"], p["add"]), ("no-file", "--gpu 0,1 --gpu-mode peer --kv int8 --resident-experts"))
        with self.assertRaisesRegex(ValueError, "set gpu-mode"):
            e.propose("m", {"gpu": [0, 1]}, True)
        with self.assertRaisesRegex(ValueError, "integer"):
            e.propose("m", {"max-context": "lots"}, True)
        with self.assertRaisesRegex(ValueError, "leave out"):
            e.propose("m", {"kv": None}, True)
        self.assertEqual(e.propose("m", {"alias": "my model"}, True)["add"],
                         (subprocess.list2cmdline if os.name == "nt" else shlex.join)(["--alias", "my model"]))
        for target, changes, remove in (("new", {"model": "x"}, False), ("m", None, True)):
            with self.assertRaisesRegex(ValueError, "without a config file"):
                e.propose(target, changes, True, remove)
        with self.assertRaisesRegex(ValueError, "without a config file"):
            e.save("m", {"kv": "int8"}, "x")

    def test_the_view_shows_a_saved_change_beside_the_running_settings(self):
        e = self.editor()
        started = settings_view(str(self.path), [])
        self.assertNotIn("config_on_disk", e.view(started))
        self.save(e, "engine", {"spec": 6})
        view = e.view(started)
        self.assertEqual((view["config"]["engine"].get("spec"), view["config_on_disk"]["engine"]["spec"]), (None, 6))


if __name__ == "__main__":
    unittest.main()
