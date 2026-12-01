"""A request names the model it wants. With one model configured, a request with no name or any non-blank name gets that
model (#456), while an empty/blank name is a 404; with several, a missing or unknown name is a 404 (mock engines)."""
from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ALIAS, FILE = "Qwen 3.8 FN", "Qwen3.8-FN-NVFP4.basalt"
MSGS = [{"role": "user", "content": "hi"}]
PATHS = {"/v1/chat/completions": {"messages": MSGS, "max_tokens": 8},
         "/v1/messages": {"messages": MSGS, "max_tokens": 8},
         "/v1/messages/count_tokens": {"messages": MSGS},
         "/v1/responses": {"input": "hi", "max_output_tokens": 8}}


class Base(unittest.TestCase):
    """One server per subclass: the models it serves are `MODELS`, one entry per model file."""
    MODELS = ((ALIAS, FILE),)

    def setUp(self):
        tok = ByteTokenizer()
        svcs = []
        for alias, file in self.MODELS:
            engine = MockEngine(tok, ["Hello."], max_context=4096)
            engine.model_path = "/packs/" + file
            svcs.append(Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name=alias))
        self.httpd = serve(svcs[0] if len(svcs) == 1 else Router(svcs), port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", path, body=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def assert_name_404(self, path, name):
        """A name of its own that serves nothing: the 404 in the shape of the API called."""
        status, raw = self.post(path, {"model": name, **PATHS[path]})
        self.assertEqual(status, 404, raw)
        want = f"model: {name}" if path.startswith("/v1/messages") else f"The model '{name}' does not exist"
        err = json.loads(raw)
        if path.startswith("/v1/messages"):
            self.assertEqual(err, {"type": "error", "error": {"type": "not_found_error", "message": want}})
        else:
            self.assertEqual(err, {"error": {"message": want, "type": "invalid_request_error",
                                             "param": "model", "code": "model_not_found"}})

    def assert_no_name_404(self, path, body):
        """No name of any kind: the request says which model it wants, and here it does not."""
        status, raw = self.post(path, {**body, **PATHS[path]})
        self.assertEqual(status, 404, raw)
        err = json.loads(raw)
        if path.startswith("/v1/messages"):
            self.assertEqual(err["error"], {"type": "not_found_error", "message": "model: required"})
        else:
            self.assertEqual(err["error"]["message"], "model is required")
            self.assertEqual(err["error"]["param"], "model")


class ModelName(Base):
    def test_the_listed_name_and_the_file_name_are_served(self):
        for path, body in PATHS.items():
            for name in (ALIAS, FILE):
                with self.subTest(path=path, name=name):
                    status, _ = self.post(path, {"model": name, **body})
                    self.assertEqual(status, 200)

    def test_an_unknown_name_is_served_by_the_one_model(self):
        # #456: one model loaded cannot route anywhere else, so any non-blank name is served by it, as Strata does.
        for path, body in PATHS.items():
            with self.subTest(path=path):
                status, raw = self.post(path, {"model": "本机-anything", **body})
                self.assertEqual(status, 200, raw)

    def test_the_fallback_reply_names_the_served_model_not_the_requested(self):
        _, raw = self.post("/v1/chat/completions", {"model": "gpt-x", **PATHS["/v1/chat/completions"]})
        self.assertIn(f'"model": "{ALIAS}"', raw)
        self.assertNotIn("gpt-x", raw)
        _, raw = self.post("/v1/messages", {"model": "gpt-x", **PATHS["/v1/messages"]})
        self.assertIn(f'"model": "{ALIAS}"', raw)
        self.assertNotIn("gpt-x", raw)

    def test_blank_is_404_in_the_api_shape(self):
        for path in PATHS:
            with self.subTest(path=path):
                self.assert_name_404(path, "  ")

    def test_an_empty_name_is_not_a_name(self):
        for path in PATHS:
            with self.subTest(path=path):
                self.assert_name_404(path, "")

    def test_no_name_or_a_null_one_goes_to_the_only_model(self):
        for path, body in PATHS.items():
            for extra in ({}, {"model": None}):
                with self.subTest(path=path, extra=extra):
                    status, raw = self.post(path, {**extra, **body})
                    self.assertEqual(status, 200, raw)
                    if path != "/v1/messages/count_tokens":     # it answers a count, not a message
                        self.assertIn(f'"model": "{ALIAS}"', raw)

    def test_the_response_names_the_served_model(self):
        for stream in (False, True):
            _, raw = self.post("/v1/chat/completions", {"model": FILE, "stream": stream, **PATHS["/v1/chat/completions"]})
            self.assertIn(f'"model": "{ALIAS}"', raw)
            self.assertNotIn(FILE, raw)
            _, raw = self.post("/v1/messages", {"model": FILE, "stream": stream, **PATHS["/v1/messages"]})
            self.assertIn(f'"model": "{ALIAS}"', raw)
            self.assertNotIn(FILE, raw)
            _, raw = self.post("/v1/responses", {"model": FILE, "stream": stream, **PATHS["/v1/responses"]})
            self.assertIn(f'"model": "{ALIAS}"', raw)
            self.assertNotIn(FILE, raw)


class SameFileTwice(Base):
    """Two profiles of one pack: each alias reaches its own entry, and the file's name reaches the first (#985)."""
    MODELS = (("qwen-text", "same.basalt"), ("qwen-vision", "same.basalt"))

    def test_each_alias_reaches_its_own_profile(self):
        for path, body in PATHS.items():
            for name in ("qwen-text", "qwen-vision"):
                with self.subTest(path=path, name=name):
                    status, raw = self.post(path, {"model": name, **body})
                    self.assertEqual(status, 200, raw)
                    if path != "/v1/messages/count_tokens":     # it answers a count, not a message
                        self.assertIn(f'"model": "{name}"', raw)

    def test_the_files_own_name_reaches_the_first_profile(self):
        _, raw = self.post("/v1/chat/completions", {"model": "same.basalt", **PATHS["/v1/chat/completions"]})
        self.assertIn('"model": "qwen-text"', raw)

    def test_an_alias_wins_over_a_file_that_carries_that_name(self):
        # a second model whose basename happens to be another entry's alias: the alias still settles it
        _, raw = self.post("/v1/chat/completions", {"model": "qwen-vision", **PATHS["/v1/chat/completions"]})
        self.assertIn('"model": "qwen-vision"', raw)


class SameFileCheck(unittest.TestCase):
    def service(self, tok, alias, path="/packs/same.basalt"):
        engine = MockEngine(tok, ["Hello."], max_context=4096)
        engine.model_path = path
        return Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name=alias)

    def test_the_start_accepts_two_profiles_of_one_file(self):
        import io
        from serve import server
        tok = ByteTokenizer()
        svcs = [self.service(tok, "qwen-text"), self.service(tok, "qwen-vision")]
        with mock.patch("sys.stdout", io.StringIO()) as out:
            server.check_models(svcs)                       # no SystemExit
        self.assertIn("same.basalt names qwen-text and qwen-vision", out.getvalue())

    def test_two_entries_without_their_own_alias_are_still_refused(self):
        import io
        from serve import server
        tok = ByteTokenizer()
        # what the server computes for two entries of one file with no alias: the file's name for both
        with mock.patch("sys.stderr", io.StringIO()) as err, self.assertRaises(SystemExit):
            server.check_models([self.service(tok, "same.basalt"), self.service(tok, "same.basalt")])
        self.assertIn("names two models", err.getvalue())


class SeveralModels(Base):
    MODELS = (("First", "first.basalt"), ("Second", "second.basalt"))

    def test_every_name_still_routes(self):
        for path, body in PATHS.items():
            for name in ("First", "second.basalt"):
                with self.subTest(path=path, name=name):
                    status, raw = self.post(path, {"model": name, **body})
                    self.assertEqual(status, 200, raw)

    def test_missing_or_null_is_404(self):
        for path in PATHS:
            for body in ({}, {"model": None}):
                with self.subTest(path=path, body=body):
                    self.assert_no_name_404(path, body)

    def test_an_empty_name_is_not_a_name(self):
        for path in PATHS:
            with self.subTest(path=path):
                self.assert_name_404(path, "")


if __name__ == "__main__":
    unittest.main()
