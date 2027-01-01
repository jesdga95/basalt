"""`python -m serve.config_check`: every setting of a --config file the server would refuse, with the place it is about."""
from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import ROOT, config, config_check
from tools.model_file import ENTRY, HEADER, ModelWriter


class ConfigCheck(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)

    def write(self, text) -> str:
        path = self.here / "basalt_config.json"
        path.write_text(text if isinstance(text, str) else json.dumps(text), encoding="utf-8")
        return str(path)

    def check(self, doc, engine_flags=None):
        with mock.patch.object(config_check, "engine_flags_of", return_value=engine_flags):
            return config_check.problems(self.write(doc), "engine" if engine_flags is not None else None)

    def test_a_good_file_has_no_errors(self):
        self.assertEqual(self.check({"version": 2, "server": {"port": 8081}, "engine": {"kv": "int8"},
                                     "models": [{"model": "m.basalt"}]}, {"--kv"}), [])

    def test_every_unknown_key_is_named_with_its_place(self):
        errors = self.check({"version": 2, "server": {"nope": 1, "also": 2}, "models": [{"model": "m", "gpu-mode": 1,
                                                                                         "x": True}]}, {"--gpu"})
        self.assertEqual([e["path"] for e in errors], ["server.nope", "server.also", "models[0]"])
        self.assertIn("not a server option", errors[0]["message"])
        self.assertIn("--x is not an engine flag", errors[2]["message"])

    def test_an_engine_flag_is_checked_once_however_many_models_have_it(self):
        errors = self.check({"version": 2, "engine": {"nonesuch": 1}, "models": [{"model": "a"}, {"model": "b"}]}, {"--kv"})
        self.assertEqual([(e["path"], e["message"]) for e in errors], [("engine", "--nonesuch is not an engine flag")])

    def test_invalid_values_are_named_with_their_flag(self):
        errors = self.check({"version": 2, "server": {"port": "abc"}, "models": [{"model": "m"}]})
        self.assertEqual(errors, [{"path": "--port", "message": "invalid int value: 'abc'"}])

    def test_a_value_of_the_wrong_kind_in_the_file(self):
        errors = self.check({"version": 2, "server": {"port": [1, 2]}, "models": [{"model": "m"}, {"model": ""}]})
        self.assertEqual([e["path"] for e in errors], ["server.port", "models[1]"])

    def test_an_engine_integer_that_is_not_one_is_named_with_its_flag(self):
        # `--max-context 8k` ends a start in "needs an integer within range"; the check says it before a start
        errors = self.check({"version": 2, "engine": {"max-context": "8k", "kv": "int8"},
                             "models": [{"model": "m"}]})
        self.assertEqual([(e["path"], e["message"]) for e in errors],
                         [("engine", "--max-context needs an integer within range")])
        self.assertEqual(self.check({"version": 2, "engine": {"max-context": 8192, "max-running": 4},
                                     "models": [{"model": "m"}]}), [])

    def test_a_model_entrys_own_integer_is_checked_too(self):
        errors = self.check({"version": 2, "models": [{"model": "m", "max-context": "1.5"}]})
        self.assertEqual([e["path"] for e in errors], ["models[0]"])

    def test_a_negative_int_is_left_to_the_engines_minimum(self):
        # the engine raises a value under the flag's minimum to it; the check must not refuse it
        self.assertEqual(self.check({"version": 2, "engine": {"prompt-cache": -4},
                                     "models": [{"model": "m"}]}), [])

    def test_an_engine_integer_overflow_or_non_decimal_word_is_refused(self):
        for bad in ("999999999999999999999999", "+2", "1_000"):
            errors = self.check({"version": 2, "engine": {"max-new": bad}, "models": [{"model": "m"}]})
            self.assertEqual([(e["path"], e["message"]) for e in errors],
                             [("engine", "--max-new needs an integer within range")], bad)

    def test_an_engine_count_uses_the_nonnegative_message(self):
        for bad in ("8k", -1, 9999999999999):
            errors = self.check({"version": 2, "engine": {"ram-reserve-mib": bad}, "models": [{"model": "m"}]})
            self.assertEqual([(e["path"], e["message"]) for e in errors],
                             [("engine", "--ram-reserve-mib needs a nonnegative integer within range")], bad)
        self.assertEqual(self.check({"version": 2, "engine": {"ram-reserve-mib": 0, "conversation-cache-slots": 4},
                                     "models": [{"model": "m"}]}), [])

    def test_an_engine_integer_without_its_value_is_refused(self):
        # true is a bare flag, and a word that starts with "--" is the next flag
        for key, value in (("max-context", True), ("max-context", "--kv"), ("ram-reserve-mib", True)):
            for where, doc in (("engine", {"engine": {key: value}, "models": [{"model": "m"}]}),
                               ("models[0]", {"models": [{"model": "m", key: value}]})):
                with self.subTest(key=key, value=value, where=where):
                    errors = self.check({"version": 2, **doc})
                    self.assertEqual([(e["path"], e["message"]) for e in errors], [(where, f"--{key} needs a value")])
        self.assertEqual(self.check({"version": 2, "engine": {"max-context": False, "route-prior": True},
                                     "models": [{"model": "m"}]}), [])

    def pack(self, arch):
        path = self.here / f"{arch}.basalt"
        writer = ModelWriter(str(path))
        writer.add_bytes("meta", json.dumps({"gguf_kv": {"general.architecture": arch}}).encode())
        writer.close()
        return path.name

    def test_missing_draft_vocab_is_reported_at_its_effective_setting(self):
        model = self.pack("qwen4exp")
        vocab = self.here / "missing.bin"
        for engine, own, where in (({"draft-vocab": str(vocab)}, {}, "engine"),
                                   ({}, {"draft-vocab": str(vocab)}, "models[0]")):
            with self.subTest(where=where):
                doc = {"version": 2, "engine": engine, "models": [{"model": model, **own}]}
                self.assertEqual(self.check(doc, {"--draft-vocab"}),
                                 [{"path": f"{where}.draft-vocab", "message": f"file not found: {vocab}"}])

    def test_draft_vocab_uses_the_launch_directory_and_model_override(self):
        model = self.pack("qwen4exp")
        launch = self.here / "launch"
        launch.mkdir()
        (launch / "ids.bin").write_bytes(b"ids")
        doc = {"version": 2, "engine": {"draft-vocab": "missing.bin"},
               "models": [{"model": model, "draft-vocab": "ids.bin"}]}
        with contextlib.chdir(launch):
            self.assertEqual(self.check(doc), [])
            # A readable file's format belongs to the model's loader.
            doc["models"][0]["draft-vocab"] = False
            self.assertEqual(self.check(doc), [])
            del doc["models"][0]["draft-vocab"]
            (self.here / "missing.bin").touch()
            self.assertEqual(self.check(doc),
                             [{"path": "engine.draft-vocab", "message": f"file not found: {launch / 'missing.bin'}"}])

    def test_draft_vocab_directories_and_unreadable_files_are_refused(self):
        model = self.pack("qwen4exp")
        vocab = self.here / "ids.bin"
        vocab.mkdir()
        doc = {"version": 2, "models": [{"model": model, "draft-vocab": str(vocab)}]}
        self.assertEqual(self.check(doc),
                         [{"path": "models[0].draft-vocab", "message": f"not a regular file: {vocab}"}])
        vocab.rmdir()
        vocab.touch()
        open_path = os.open

        def refuse_vocab(path, *args, **kwargs):
            if path == str(vocab):
                raise PermissionError(errno.EACCES, "Permission denied")
            return open_path(path, *args, **kwargs)

        with mock.patch.object(os, "open", refuse_vocab):
            self.assertEqual(self.check(doc), [{"path": "models[0].draft-vocab",
                                               "message": f"cannot read {vocab}: Permission denied"}])

    @unittest.skipUnless(hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "needs POSIX FIFO support")
    def test_draft_vocab_replaced_by_a_fifo_is_refused(self):
        model = self.pack("qwen4exp")
        vocab = self.here / "ids.bin"
        vocab.touch()
        doc = {"version": 2, "models": [{"model": model, "draft-vocab": str(vocab)}]}
        open_path = os.open

        def replace_vocab(path, flags, *args, **kwargs):
            if path == str(vocab):
                self.assertTrue(flags & os.O_NONBLOCK)
                vocab.unlink()
                os.mkfifo(vocab)
            return open_path(path, flags, *args, **kwargs)

        with mock.patch.object(os, "open", replace_vocab):
            self.assertEqual(self.check(doc), [{"path": "models[0].draft-vocab",
                                               "message": f"not a regular file: {vocab}"}])

    @unittest.skipUnless(os.name == "posix", "POSIX rejects file paths with directory suffixes")
    def test_draft_vocab_keeps_directory_suffixes_from_the_engine_argument(self):
        model = self.pack("qwen4exp")
        (self.here / "ids.bin").touch()
        for value in ("ids.bin/", "ids.bin/."):
            with self.subTest(value=value), contextlib.chdir(self.here):
                errors = self.check({"version": 2, "models": [{"model": model, "draft-vocab": value}]})
                self.assertEqual(len(errors), 1)
                self.assertEqual(errors[0]["path"], "models[0].draft-vocab")
                self.assertTrue(errors[0]["message"].startswith(f"cannot read {os.path.join(str(self.here), value)}:"))

    def test_a_flag_spelling_inside_another_value_does_not_hide_the_vocabulary(self):
        model = self.pack("qwen4exp")
        vocab = self.here / "missing.bin"
        doc = {"version": 2, "engine": {"draft-vocab": str(vocab)},
               "models": [{"model": model, "draft-log": "--draft-vocab"}]}
        self.assertEqual(self.check(doc),
                         [{"path": "engine.draft-vocab", "message": f"file not found: {vocab}"}])
        del doc["engine"]["draft-vocab"]
        self.assertEqual(self.check(doc), [])

    def test_oversized_metadata_does_not_abort_config_check(self):
        model = self.pack("qwen4exp")
        with (self.here / model).open("r+b") as f:
            f.seek(HEADER.size)
            name, offset, _, digest, part, reserved = ENTRY.unpack(f.read(ENTRY.size))
            f.seek(HEADER.size)
            f.write(ENTRY.pack(name, offset, 1 << 63, digest, part, reserved))
        with mock.patch.object(config_check.ModelFile, "read") as read:
            self.assertEqual(self.check({"version": 2, "models": [{"model": model, "draft-vocab": "missing.bin"}]}), [])
            read.assert_not_called()

    def test_cli_checks_the_vocabulary_without_site_packages(self):
        model = self.pack("qwen4exp")
        vocab = self.here / "missing.bin"
        path = self.write({"version": 2, "models": [{"model": model, "draft-vocab": str(vocab)}]})
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        proc = subprocess.run([sys.executable, "-B", "-S", "-m", "serve.config_check", path, "--json"],
                              cwd=ROOT, env=env, text=True, capture_output=True, timeout=20)
        self.assertEqual((proc.returncode, proc.stderr), (1, ""))
        self.assertEqual(json.loads(proc.stdout)["errors"],
                         [{"path": "models[0].draft-vocab", "message": f"file not found: {vocab}"}])

    def test_draft_vocab_file_scope_comes_from_the_flag_table(self):
        doc = {"version": 2, "models": [{"model": self.pack("qwen4exp"), "draft-vocab": "missing.bin"}]}
        facts = config.flag_table.facts(config.ENGINE_FLAGS["draft-vocab"])
        with mock.patch.dict(facts, file_check_models=[]):
            self.assertEqual(self.check(doc), [])

    def test_disabled_draft_vocab_and_edited_text_do_not_check_a_file(self):
        model = self.pack("mistral5")
        doc = {"version": 2, "models": [{"model": model, "draft-vocab": "none"}]}
        self.assertEqual(self.check(doc), [])
        doc["models"][0] = {"model": self.pack("qwen4exp"), "draft-vocab": "none"}
        with contextlib.chdir(self.here):
            self.assertEqual(self.check(doc),
                             [{"path": "models[0].draft-vocab", "message": f"file not found: {self.here / 'none'}"}])
        with mock.patch.object(config_check, "draft_vocab_file_problems") as check_files:
            self.assertEqual(config_check.problems(self.write(doc), text=json.dumps(doc)), [])
            check_files.assert_not_called()

    def test_mock_engine_does_not_check_draft_vocabulary(self):
        model = self.pack("qwen4exp")
        doc = {"version": 2, "server": {"mock-engine": True},
               "models": [{"model": model, "draft-vocab": "missing.bin"}]}
        with mock.patch.object(config_check, "draft_vocab_file_problems") as check_files:
            self.assertEqual(self.check(doc), [])
            check_files.assert_not_called()

    def test_a_file_that_cannot_be_read(self):
        self.assertEqual(self.check("{")[0]["path"], None)
        self.assertIn("not valid JSON", self.check("{")[0]["message"])
        self.assertIn("cannot read", config_check.problems(str(self.here / "gone.json"))[0]["message"])

    def test_the_server_still_refuses_at_the_first_error(self):
        path = self.write({"version": 2, "server": {"nope": 1, "also": 2}, "models": [{"model": "m"}]})
        with self.assertRaisesRegex(ValueError, "server.nope"):
            config.load_config_file(path, config.build_parser())

    def test_json_output_and_exit_codes(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = config_check.main([self.write({"version": 2, "server": {"nope": 1}, "models": [{"model": "m"}]}), "--json"])
        doc = json.loads(out.getvalue())
        self.assertEqual((code, doc["ok"], err.getvalue()), (1, False, ""))
        self.assertEqual(doc["errors"][0]["path"], "server.nope")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(config_check.main([self.write({"version": 2, "models": [{"model": "m"}]}), "--json"]), 0)

    def test_text_output_is_one_line_per_error(self):
        err = io.StringIO()
        path = self.write({"version": 2, "server": {"nope": 1}, "models": [{"model": "m"}]})
        with contextlib.redirect_stderr(err):
            self.assertEqual(config_check.main([path]), 1)
        self.assertEqual(err.getvalue().splitlines(), [f'{path}: server.nope: not a server option (engine flags go under "engine")'])

    def test_tls_settings_the_server_accepts(self):
        good = ({"tls-cert": "c.pem", "tls-key": "k.pem"},
                {"tls": "on", "tls-cert": "c.pem", "tls-key": "k.pem"},
                {"tls": "off", "tls-cert": "c.pem"})
        for server in good:
            with self.subTest(server=server):
                self.assertEqual(self.check({"version": 2, "server": server,
                                             "models": [{"model": "m.basalt"}]}), [])

    def test_tls_settings_the_server_refuses(self):
        bad = (({"tls": "on"}, "--tls on needs --tls-cert FILE and --tls-key FILE"),
               ({"tls-cert": "c.pem"}, "--tls-cert needs --tls-key FILE"),
               ({"tls-key": "k.pem"}, "--tls-key needs --tls-cert FILE"))
        for server, why in bad:
            with self.subTest(server=server):
                errors = self.check({"version": 2, "server": server, "models": [{"model": "m.basalt"}]})
                self.assertEqual([e["path"] for e in errors], ["server.tls"])
                self.assertIn(why, errors[0]["message"])

    def test_an_unknown_tls_mode_is_named_by_its_flag(self):
        errors = self.check({"version": 2, "server": {"tls": "bogus"}, "models": [{"model": "m.basalt"}]})
        self.assertEqual([e["path"] for e in errors], ["--tls"])
        self.assertTrue(errors[0]["message"].startswith("invalid choice"), errors[0]["message"])
        self.assertIn("bogus", errors[0]["message"])


if __name__ == "__main__":
    unittest.main()
