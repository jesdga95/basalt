"""The config editor's server side (serve/config_text.py): problems by line, hidden values, the lines of a change, the write."""
import http.client
import itertools
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.config_edit import BY_HAND, ConfigEditor, Conflict
from serve.config_text import DOTS, ConfigText, bare, commas, hide, merge, unhide
from serve.tests import test_salty_api

TEXT = """{
  "version": 2, // two
  "server": { "port": 8080 },
  "engine": {
    "kv": "fp8"
  },
  // "api-key": "s3cret",
  "models": [
    { "model": "m.basalt", "alias": "a" }
  ]
}
"""


class Text(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "basalt_config.json"
        self.path.write_text(TEXT)
        self.tab = ConfigText(ConfigEditor(str(self.path), ["--mock-engine", "--config", str(self.path)]))

    def read(self, local=True, revision=None):
        return self.tab.read(revision, local)

    def problems(self, old, new, here=True):
        self.assertIn(old, TEXT)
        return [(p["line"], p["message"]) for p in self.tab.check(TEXT.replace(old, new), True, here)["problems"]]

    def merged(self, mine, disk, *picks):
        """What becomes of an edit of TEXT when the file changed to `disk`."""
        self.path.write_text(TEXT)
        base = self.read()["text"]
        self.path.write_text(disk(TEXT))
        got = self.tab.merge(base, mine(base), list(picks), True)
        self.assertEqual(got["revision"], self.read()["revision"])
        return got

    def test_problems_by_line(self):
        self.assertEqual(self.problems("8080", "8081"), [])
        self.assertEqual(self.problems('"port"', '"prot"'), [(3, "prot: not a setting; did you mean port?")])
        self.assertEqual(self.problems('"alias": "a"', '"gpu-mod": "peer"'), [(9, "gpu-mod: not a setting; did you mean gpu-mode?")])
        self.assertEqual(self.problems("2, //", "2 //"), [(2, "a comma is missing after this")])
        self.assertEqual(self.problems('"fp8"', '"fp8'), [(5, "this text has no closing quote")])
        self.assertEqual(self.problems("8080", '"x"')[0][0], 3)
        self.assertEqual([line for line, _ in self.problems('"kv": "fp8"', '"port": 1,\n"nonsense-key": 1')], [5, 6])
        self.assertEqual(self.problems('"kv": "fp8"', '"kv": "fp8",\n"kv": "int8"'), [(6, "kv: already set in this block")])

    def test_repeated_top_level_keys_cannot_silently_replace_a_section(self):
        for key, first, line in (("version", "2", 3), ("server", '{"port": 9000}', 4), ("engine", '{"spec": 3}', 5),
                                 ("models", '[{"model": "other.basalt"}]', 9)):
            with self.subTest(key):
                name = f'"{key}":'
                self.assertEqual(self.problems(name, f"{name} {first},\n  {name}"), [(line, f"{key}: already set in this block")])
        got = self.read()
        text = got["text"].replace('"server":', '"server": {},\n  "s\\u0065rver":')
        with self.assertRaisesRegex(ValueError, "line 4: server: already set in this block"):
            self.tab.save(text, got["revision"], True)
        self.assertEqual(self.path.read_text(), TEXT)

    def test_a_missing_model_file(self):
        self.tab.editor.cli, self.tab.editor.engine_bin = ["--engine-bin", "/no/basalt", "--config", str(self.path)], None
        self.assertEqual(self.problems("8080", "8081"), [(9, f"model: file not found: {self.path.parent / 'm.basalt'}")])

    def test_secrets_are_dots_and_come_back(self):
        got = self.read()
        self.assertNotIn("s3cret", json.dumps(got))
        self.assertIn(DOTS, got["text"])
        self.tab.save(got["text"].replace("8080", "8081"), got["revision"], True)
        self.assertEqual(self.path.read_text(), TEXT.replace("8080", "8081"))
        # under another key the dots stay dots, and the text is refused
        dots = got["text"].split('"api-key": ')[1].split(",")[0]
        moved = got["text"].replace('"alias": "a"', f'"alias": {dots}')
        self.assertEqual(self.tab.check(moved, True, True)["problems"], [{"line": 9, "message": "a hidden value can't move to another key"}])
        for text in ('{"key": ["a", "b"], "token": 12, "turn-token": 5}', '{"password": "a\\"b", "secret": "x"}'):
            hidden, values = hide(text)
            self.assertEqual((unhide(hidden, values), len(values)), (text, 2))
            self.assertNotIn("12]", hidden.replace("}", "]"))
        # a value that changed on disk is the new one, not what the dots stood for
        got = self.merged(lambda t: t.replace("8080", "8082"), lambda t: t.replace("s3cret", "n3w"))
        self.tab.save(got["text"], got["revision"], True)
        self.assertEqual(self.path.read_text(), TEXT.replace("8080", "8082").replace("s3cret", "n3w"))

    def test_a_browser_that_may_not_save_gets_no_comments(self):
        got = self.read(local=False)
        self.assertEqual((got["why"], "//" in got["text"]), ("remote", False))
        self.assertEqual(json.loads(got["text"]), json.loads(bare(TEXT)))
        for call in (lambda: self.tab.check(TEXT, False, False), lambda: self.tab.merge(TEXT, TEXT, [], False)):
            self.assertRaises(ValueError, call)

    def test_a_change_of_saltys(self):
        got = self.tab.preview("engine", {"kv": "int8", "max-context": 4096}, False, True)
        self.assertEqual(unhide(got["text"], hide(TEXT)[1]), TEXT.replace('"fp8"', '"int8",\n    "max-context": 4096'))
        self.assertEqual(got["revision"], self.read()["revision"])

    def test_an_edit_and_salty_on_the_lines_beside_it(self):
        got = self.merged(lambda t: t.replace("fp8", "nvfp4"), lambda t: t.replace('"fp8"', '"fp8",\n    "max-context": 4096'))
        self.assertIn('    "kv": "nvfp4",\n    "max-context": 4096\n  },', got["text"])
        self.assertEqual(got["base"], self.read()["text"])
        # both add at one place
        got = self.merged(lambda t: t.replace('"fp8"', '"fp8",\n    "spec": 4'), lambda t: t.replace('"fp8"', '"fp8",\n    "max-context": 4096'))
        self.assertIn('    "kv": "fp8",\n    "max-context": 4096,\n    "spec": 4\n  },', got["text"])
        # a file that says what the edit says leaves nothing to save
        got = self.merged(lambda t: t.replace("8080", "1"), lambda t: t.replace("8080", "1"))
        self.assertEqual(got["text"], got["base"])

    def test_saltys_change_on_an_unsaved_edit(self):
        base = self.read()["text"]
        change = ("engine", {"kv": "int8", "max-context": 4096}, False)
        got = self.tab.merge(base, base.replace("8080", "1"), [], True, change)
        self.assertIn('"port": 1', got["text"])
        self.assertIn('    "kv": "int8",\n    "max-context": 4096\n  },', got["text"])
        self.assertEqual((got["base"], self.path.read_text()), (base, TEXT), "nothing is written, and the file is still the base")
        both = base.replace("fp8", "nvfp4")
        self.assertIn(["?", "0"], self.tab.merge(base, both, [], True, change)["rows"])
        self.assertIn('"kv": "nvfp4",\n    "max-context": 4096', self.tab.merge(base, both, ["mine"], True, change)["text"])
        # the file changed too: all three
        self.path.write_text(TEXT.replace("two", "zwei"))
        got = self.tab.merge(base, base.replace("8080", "1"), [], True, change)["text"]
        self.assertTrue(all(x in got for x in ("zwei", '"port": 1', "int8")), got)

    def test_the_same_line_changed_twice(self):
        mine, disk = lambda t: t.replace("fp8", "nvfp4").replace("8080", "1"), lambda t: t.replace("fp8", "int8")
        rows = self.merged(mine, disk)["rows"]
        at = rows.index(["?", "0"])
        self.assertEqual(rows[at - 2:at], [["-", '    "kv": "int8"'], ["+", '    "kv": "nvfp4"']])
        self.assertIn([" ", '  "server": { "port": 1 },'], rows)
        for pick, kv in (("mine", "nvfp4"), ("file", "int8")):
            got = self.merged(mine, disk, pick)["text"]
            self.assertEqual((f'"kv": "{kv}"' in got, '"port": 1' in got), (True, True))

    def test_an_edit_inside_what_went_is_asked_about(self):
        two = TEXT.replace('"a" }', '"a" },\n    {\n      "model": "n.basalt",\n      "spec": 3\n    }')
        self.path.write_text(two)
        base = self.read()["text"]
        self.path.write_text(TEXT)
        self.assertEqual(sum(op == "?" for op, _ in self.tab.merge(base, base.replace('"spec": 3', '"spec": 4'), [], True)["rows"]), 1)

    def test_an_edit_that_cannot_be_read_waits(self):
        self.assertTrue(self.merged(lambda t: t.replace("2, //", "2 //"), lambda t: t.replace("fp8", "int8"))["wait"])

    def test_random_edits_keep_both_sides(self):
        """Edits of different keys both stand after the merge, and the text reads."""
        rnd, keys = random.Random(3), [f"k{i}" for i in range(12)]
        for _ in range(200):
            cfg = {k: rnd.randrange(9) for k in keys}
            base = json.dumps(cfg, indent=2)
            sides = []
            for own in (keys[::2], keys[1::2]):
                new = {k: v for k, v in cfg.items() if k not in own or rnd.random() > .2}
                new.update({k: 99 for k in own if k in new and rnd.random() < .4})
                sides.append((own, new))
            parts = merge(base, json.dumps(sides[0][1], indent=2), json.dumps(sides[1][1], indent=2))
            if any(p[0] for p in parts):
                continue
            got = json.loads(commas("\n".join(x for p in parts for x in p[1])))
            for own, new in sides:
                self.assertEqual({k: got.get(k) for k in own}, {k: new.get(k) for k in own})

    def test_save(self):
        first = self.read()["revision"]
        new = TEXT.replace("fp8", "int8")
        with self.assertRaises(ValueError):
            self.tab.save(TEXT.replace('"port"', '"prot"'), first, True)
        self.assertFalse(self.read(revision=first)["restart"])
        done = self.tab.save(new, first, True)
        self.assertEqual((self.path.read_text(), (self.path.parent / done["backup"]).read_text()), (new, TEXT))
        with self.assertRaises(Conflict):
            self.tab.save(TEXT, first, True)
        self.assertEqual(self.path.read_text(), new)
        self.assertTrue(self.read(revision=first)["restart"])
        self.path.write_text("// new\n" + TEXT)
        self.assertFalse(self.read()["restart"], "a comment needs no restart")

    def test_a_restart_is_pending_while_the_file_sets_other_things(self):
        reads = []
        real = self.tab._settings
        self.tab._settings = lambda: reads.append(1) or real()
        self.assertEqual([self.tab.pending() for _ in range(5)], [False] * 5)
        self.assertEqual(len(reads), 1, "read once for one state of the file")
        for text, want in ((TEXT.replace("8080", "80801"), True), ("// a comment\n" + TEXT, False), (TEXT + "x", True), (TEXT, False)):
            self.path.write_text(text)
            self.assertEqual((self.tab.pending(), self.tab.pending()), (want, want))
        self.assertEqual(len(reads), 5)
        self.path.unlink()
        self.assertTrue(self.tab.pending())
        self.assertFalse(ConfigText(ConfigEditor(None, [])).pending())

    def test_windows_line_ends_stay(self):
        self.path.write_bytes(TEXT.replace("\n", "\r\n").encode())
        got = self.read()
        self.assertNotIn("\r", got["text"])
        self.tab.save(got["text"].replace("8080", "8081"), got["revision"], True)
        self.assertEqual(self.path.read_bytes(), TEXT.replace("8080", "8081").replace("\n", "\r\n").encode())

    def test_what_only_the_servers_machine_changes(self):
        """Every by_hand flag, in every block and spelling, set, changed and taken out."""
        places = {"server": ('"port": 8080', '"port": 8080, '), "engine": ('"kv": "fp8"', '"kv": "fp8", '), "entry": ('"alias": "a"', '"alias": "a", ')}
        self.assertLessEqual({"host", "allowed-host", "cors-origin", "image-dir", "vision-exe", "engine-bin", "totals-file", "trace-dir",
                              "dump-final-r"}, BY_HAND)
        for key in sorted(BY_HAND):
            for block, (old, new) in places.items():
                for name in (key, "--" + key.title().replace("-", "_")):
                    with self.subTest(key=key, block=block, name=name):
                        one, two = (TEXT.replace(old, f'{new}"{name}": "{v}"') for v in "xy")
                        refused = {"line": {"server": 3, "engine": 5, "entry": 9}[block], "by_hand": key,
                                   "message": f"{key} can only be changed on the server's machine"}
                        for before, after in ((TEXT, one), (one, two)):
                            self.assertIn(refused, self.tab._problems(after, before, False))
                            self.assertNotIn(refused, self.tab._problems(after, before, True))
                        self.assertIn(key, [p.get("by_hand") for p in self.tab._problems(TEXT, one, False)])
                        self.assertNotIn(key, [p.get("by_hand") for p in self.tab._problems(one, one.replace("two", "2"), False)])
        got = self.read()
        with self.assertRaisesRegex(ValueError, "only be changed"):
            self.tab.save(got["text"].replace("8080", '8080, "host": "0.0.0.0"'), got["revision"], False)
        self.assertEqual(self.problems("8080", "8081", here=False), [])

    def test_no_file_and_read_only(self):
        self.assertEqual(ConfigText(ConfigEditor(None, [])).read(None, True), {"why": "no-file"})
        with mock.patch.object(ConfigEditor, "writable", return_value=False):
            self.assertEqual(self.read()["why"], "read-only")


class Frames(unittest.TestCase):
    """The state stream says that a restart is pending, to a client that may edit the config only."""
    start = test_salty_api.Changes.start

    def frames(self, peer):
        """The state frames one client gets, as they come."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(c.close)
        with mock.patch("serve.security.peer_of", return_value=peer):
            c.request("GET", "/api/state/stream", headers={"Host": self.own})
            r = c.getresponse()
        return (json.loads(line[6:]) for line in iter(r.readline, b"") if line.startswith(b"data: "))

    def test_who_hears_of_it(self):
        test_salty_api.Changes.setUp(self)
        self.start()
        shared = self.httpd.router.shared
        shared.config_text = ConfigText(shared.config_editor)
        here, near, far = (self.frames(p) for p in ("127.0.0.1", "192.168.1.20", "8.8.8.8"))
        for client in (here, near, far):
            self.assertNotIn("config_restart", next(client))
        self.path.write_text(self.path.read_text().replace("fp8", "int8"))
        for client in (here, near):
            self.assertTrue(any(f.get("config_restart") for f in itertools.islice(client, 5)))
        self.assertFalse(any("config_restart" in f for f in itertools.islice(far, 4)))
        self.path.write_text(self.path.read_text().replace("int8", "fp8"))
        self.assertTrue(any("config_restart" not in f for f in itertools.islice(here, 8)))


class Routes(unittest.TestCase):
    """Who reaches the tab's routes: the rules of the Salty card's, tested in test_salty_api; here what differs."""
    post, start = test_salty_api.Changes.post, test_salty_api.Changes.start

    def start_editor(self, web_port=None):
        test_salty_api.Changes.setUp(self)
        self.start(web_port=web_port)
        shared = self.httpd.router.shared
        shared.config_text = ConfigText(shared.config_editor)

    def test_config_paths_on_split_ports(self):
        self.start_editor(web_port=0)
        api = self.httpd.server_address[1]
        code, mine = self.post("/api/config/read", {})
        self.assertEqual(code, 200)
        body = {"text": mine["text"].replace('"a"', '"b"'), "revision": mine["revision"]}
        before = self.path.read_bytes()
        for action in ("read", "check", "merge", "save"):
            with self.subTest(action=action):
                self.assertEqual(self.post("/api/config/" + action, body, port=api)[0], 404)
                self.assertEqual(self.post("/api/config/extra/" + action, body, port=api)[0], 404)
        self.assertEqual(self.post("/api/config/invalid", body)[0], 404)
        self.assertEqual(self.path.read_bytes(), before)

    def test_unknown_config_action_never_saves(self):
        self.start_editor()
        before = self.path.read_bytes()
        mine = self.post("/api/config/read", {})[1]
        body = {"text": mine["text"].replace('"a"', '"b"'), "revision": mine["revision"]}
        for path in ("/api/config/", "/api/config/invalid"):
            with self.subTest(path=path), mock.patch.object(self.httpd.router, "await_model") as lookup:
                self.assertEqual(self.post(path, body)[0], 404)
                lookup.assert_not_called()
                self.assertEqual(self.path.read_bytes(), before)

    def test_who_reads_shows_and_saves(self):
        self.start_editor()
        code, mine = self.post("/api/config/read", {})
        self.assertEqual((code, mine["why"]), (200, ""))
        code, far = self.post("/api/config/read", {}, peer="8.8.8.8")
        self.assertEqual((code, far["why"], "//" in far["text"], "s3cret" in json.dumps(far)), (200, "remote", False, False))
        # the private network edits as the machine itself, but for the by_hand settings; it reads the comments, never a secret
        lan = {"peer": "192.168.1.20", "Host": "192.168.1.5:8080", "Origin": "http://192.168.1.5:8080"}
        self.path.write_text(TEXT)
        near = self.post("/api/config/read", {}, **lan)[1]
        self.assertEqual((near["why"], "//" in near["text"], "s3cret" in json.dumps(near)), ("", True, False))
        for old, new, key in (('"port": 8080', '"port": 8080, "host": "0.0.0.0"', "host"), ('"alias": "a"', '"vision-exe": "/bin/x"', "vision-exe")):
            body = {"text": near["text"].replace(old, new), "revision": near["revision"]}
            self.assertIn(key, [p.get("by_hand") for p in self.post("/api/config/check", body, **lan)[1]["problems"]])
            self.assertEqual(self.post("/api/config/save", body, **lan)[0], 400)
        self.assertEqual(self.path.read_text(), TEXT)
        self.assertEqual(self.post("/api/config/save", {"text": near["text"].replace("8080", "8081"), "revision": near["revision"]}, **lan)[0], 200)
        self.path.write_text(test_salty_api.CONFIG)
        self.assertEqual(self.post("/api/config/read", {}, drop=("Origin",))[0], 403)
        body = {"text": mine["text"].replace("fp8", "int8"), "revision": mine["revision"]}
        self.assertEqual(self.post("/api/config/save", body, peer="8.8.8.8")[0], 403)
        self.assertEqual(self.post("/api/config/save", body)[0], 200)
        self.assertEqual(self.post("/api/config/save", body)[0], 409)
        code, got = self.post("/api/config/merge", {"base": mine["text"], "text": mine["text"].replace('"a"', '"b"')})
        self.assertEqual((code, "int8" in got["text"], '"b"' in got["text"]), (200, True, True))


if __name__ == "__main__":
    unittest.main()
