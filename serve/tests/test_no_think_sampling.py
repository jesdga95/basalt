"""The no-think-sampling option: its parsing and refusals, the defaults a reply with thinking off takes over the entry's,
and its config-file entry."""
import argparse
import contextlib
import io
import json
import os
import tempfile
import threading
import unittest

from serve.config import build_parser, load_config_file, model_settings, no_think_sampling_setting, parse_settings
from serve.engine.mock import MockEngine
from serve.models.qwen import Qwen
from serve.service import Service
from serve.util.text import ByteTokenizer

DEFAULTS = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
NO_THINK = {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}


def service(no_think=NO_THINK):
    tok = ByteTokenizer()
    return Service(MockEngine(tok, "ok", max_context=4096), tok, Qwen().template("{{ x }}"), dialect=Qwen(),
                   sampling_defaults=DEFAULTS, no_think_sampling=no_think)


def config(entry: dict) -> str:
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump({"version": 2, "models": [{"model": "m.basalt", **entry}]}, f)
    return path


class Parsing(unittest.TestCase):
    def test_keys_and_values(self):
        self.assertEqual(no_think_sampling_setting("temperature=0.7,top-p=0.8,presence-penalty=1.5"),
                         {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5})

    def test_underscore_and_integer(self):
        self.assertEqual(no_think_sampling_setting("top_k=20"), {"top_k": 20})
        self.assertIsInstance(no_think_sampling_setting("top-k=20")["top_k"], int)

    def test_empty_means_not_set(self):
        self.assertEqual(no_think_sampling_setting(""), {})
        self.assertEqual(no_think_sampling_setting("   "), {})

    def test_refusals(self):
        for bad in ("nope=1", "top-p=0.8,top_p=0.9", "temperature", "temperature=", "temperature=hot", "top-p=2",
                    "temperature=0.7,,top-p=0.8", "seed=1", "penalty-last-n=64", "temperature=-1"):
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                no_think_sampling_setting(bad)

    def test_the_command_line_names_the_option(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            parse_settings(build_parser(), ["--no-think-sampling", "top-p=2"])
        self.assertIn("--no-think-sampling: top-p: expected 0 < top_p <= 1, not '2'", err.getvalue())
        a = parse_settings(build_parser(), ["--no-think-sampling", "temperature=0.7,top-p=0.8"])[0]
        self.assertEqual(a.no_think_sampling, {"temperature": 0.7, "top_p": 0.8})


class Defaults(unittest.TestCase):
    def sent(self, sampling, thinking):
        svc = service()
        ids = svc.tok.encode("x")
        svc.engine.requests.clear()
        list(svc.run(ids, thinking, None, 4, sampling, threading.Event()))
        return svc.engine.requests[-1][1]

    def test_thinking_on_keeps_the_entry_defaults(self):
        self.assertEqual(service().with_defaults(None, thinking=True), DEFAULTS)
        self.assertEqual(service().with_defaults(None), DEFAULTS)

    def test_thinking_off_takes_the_no_think_values(self):
        s = service().with_defaults(None, thinking=False)
        self.assertEqual((s["temperature"], s["top_p"], s["presence_penalty"]), (0.7, 0.8, 1.5))
        self.assertEqual(s["top_k"], 20)

    def test_a_request_field_wins(self):
        s = service().with_defaults({"temperature": 0.2}, thinking=False)
        self.assertEqual(s["temperature"], 0.2)
        self.assertEqual(s["top_p"], 0.8)

    def test_a_greedy_request_with_thinking_off_drops_the_penalties(self):
        s = service().with_defaults({"temperature": 0}, thinking=False)
        self.assertEqual(s["temperature"], 0)
        self.assertNotIn("presence_penalty", s)

    def test_run_passes_the_no_think_defaults_only_with_thinking_off(self):
        self.assertEqual(self.sent(None, False)["presence_penalty"], 1.5)
        self.assertEqual(self.sent(None, False)["top_p"], 0.8)
        self.assertEqual(self.sent(None, True)["top_p"], 0.95)

    def test_without_the_option_thinking_off_is_unchanged(self):
        s = service(no_think=None)
        self.assertEqual(s.with_defaults(None, thinking=False), DEFAULTS)


class ConfigFile(unittest.TestCase):
    def test_an_entry_loads(self):
        path = config({"no-think-sampling": "temperature=0.7"})
        try:
            a = model_settings(build_parser(), ["--config", path])[0][0]
        finally:
            os.unlink(path)
        self.assertEqual(a.no_think_sampling, {"temperature": 0.7})

    def test_an_object_loads_the_same(self):
        path = config({"no-think-sampling": {"temperature": 0.7, "top-p": 0.8}})
        try:
            a = model_settings(build_parser(), ["--config", path])[0][0]
        finally:
            os.unlink(path)
        self.assertEqual(a.no_think_sampling, {"temperature": 0.7, "top_p": 0.8})

    def test_one_object_member_cannot_set_two_defaults(self):
        for value in ({"temperature": "0.7,top-p=0.8"}, {"temperature=0.7,top-p": 0.8}, {"temperature": True}):
            with self.subTest(value=value):
                path = config({"no-think-sampling": value})
                errors = []
                try:
                    load_config_file(path, build_parser(), errors)
                finally:
                    os.unlink(path)
                self.assertTrue(any("models[0].no-think-sampling" in e for e in errors))

    def test_a_bad_value_is_reported_by_name(self):
        path = config({"no-think-sampling": "top-p=2"})
        errors = []
        try:
            load_config_file(path, build_parser(), errors)
        finally:
            os.unlink(path)
        self.assertEqual(len(errors), 1)
        self.assertIn("models[0].no-think-sampling", errors[0])
        self.assertIn("0 < top_p <= 1", errors[0])


if __name__ == "__main__":
    unittest.main()
