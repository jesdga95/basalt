"""The engine's ERR reaches the client by cause: 400 when the request caused it, 500 when the engine failed."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.errors import EngineError  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import request_err  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096
FAILED = "verify: a device wait timed out (mid chain: kind 2, line 69, block 3); the window is discarded; restart the engine"
REFUSED = "prompt (5000 tokens) + max_new (20) exceeds the context (4096)"
KV_WHY = ("elastic KV: 700416 cells of KV (+8017 MiB) would take the expert cache below the 452 slots the next prompt "
          "chunk needs (9734 now, 112 MiB free above the reserve)")
KV_ROOM = f"context_kv_room prompt=700000: prompt (700000 tokens) exceeds the context the KV pool has room for ({KV_WHY})"
BODIES = [("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}),
          ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}),
          ("/v1/responses", {"input": "hi", "max_output_tokens": 20})]


class ErrEngine(MockEngine):
    err = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield None
        raise request_err(self.err)


class GrammarEndEngine(MockEngine):
    """A reply the engine ends itself: tokens, then a DONE whose finish is "error" (the grammar allowed no token)."""
    last = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield from self.tok.encode("{\"a\":")
        self.last = {"generated": 3, "prompt_tokens": len(ids), "prompt_ms": 1.0, "decode_ms": 1.0, "finish": "error"}


class EngineErrStatus(unittest.TestCase):
    def test_request_err_classifies_the_text(self):
        self.assertIsInstance(request_err(FAILED), EngineError)
        self.assertIsInstance(request_err("verify: launch: an illegal instruction was encountered"), EngineError)
        for text in (REFUSED, "grammar: bad rule", "logit_bias: id out of range", "bad request: max_new"):
            e = request_err(text)
            self.assertIs(type(e), ValueError, text)

    def statuses(self, err):
        tok = ByteTokenizer()
        eng = ErrEngine(tok, "xy", max_context=CTX)
        eng.err = err
        return self.serve_statuses(tok, eng)

    def serve_statuses(self, tok, eng):
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        out = []
        try:
            for path, body in BODIES:
                req = urllib.request.Request(base + path, data=json.dumps({"model": "basalt", **body}).encode(),
                                             headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        out.append((path, r.status, r.read().decode()))
                except urllib.error.HTTPError as e:
                    out.append((path, e.code, e.read().decode()))
        finally:
            httpd.shutdown()
            httpd.server_close()
        return out

    def test_an_engine_failure_is_a_500(self):
        for path, code, text in self.statuses(FAILED):
            self.assertEqual(code, 500, (path, text))
            self.assertIn("device wait timed out", text, path)
            self.assertIn("server_error", text, path)

    def test_a_reply_the_engine_ends_as_an_error_is_a_500(self):
        tok = ByteTokenizer()
        for path, code, text in self.serve_statuses(tok, GrammarEndEngine(tok, "xy", max_context=CTX)):
            self.assertEqual(code, 500, (path, text))
            self.assertIn("grammar allowed no token", text, path)

    def test_a_request_error_is_a_400(self):
        for path, code, text in self.statuses(REFUSED):
            self.assertEqual(code, 400, (path, text))
            self.assertIn("exceeds the context", text, path)

    def test_a_prompt_the_kv_pool_cannot_back_is_a_400_with_the_pools_reason(self):
        for path, code, text in self.statuses(KV_ROOM):
            self.assertEqual(code, 400, (path, text))
            error = json.loads(text)["error"]
            self.assertEqual(error["type"], "invalid_request_error", path)
            self.assertIn("request exceeds the context window: prompt (700000 tokens)", error["message"], path)
            self.assertIn(KV_WHY, error["message"], path)
            if path == "/v1/responses":
                self.assertEqual(error["code"], "context_length_exceeded")


if __name__ == "__main__":
    unittest.main()
