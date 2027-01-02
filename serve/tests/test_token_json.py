"""Large token batches have the same route, errors and JSON as the ordinary reader."""
import http.client
import json
import random
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from serve.handler import serve
from serve.handler_body import _json_object
from serve.router import Router
from serve.server import tokenizer_of
from serve.tests.test_compact_vocabulary import vocabulary
from serve.tests.test_reasoning_effort import deepseek_service, qwen_service
from serve.token_json import PackedIds, detokenize_body, encode_reply
from serve.util.text import ByteTokenizer

try:
    import _basalt_compact_bpe as native
except (ImportError, OSError):
    native = None


def padded(body):
    return body + b" " * max(0, 4096 - len(body))


class TokenJsonFallback(unittest.TestCase):
    def test_short_arrays_keep_the_regular_reader(self):
        self.assertEqual(detokenize_body(b'{"tokens":[3]}'), {"tokens": [3]})
        self.assertIsNone(encode_reply([1] * 1023))

    def test_without_matching_extension(self):
        body = padded(b'{"tokens":[3]}')
        def reject(*args):
            raise AssertionError("incompatible extension was called")
        incompatible = SimpleNamespace(API_VERSION=99, parse_token_body=reject, token_reply=reject)
        for module in (None, SimpleNamespace(API_VERSION=4), incompatible):
            with patch.dict(sys.modules, {"_basalt_compact_bpe": module}):
                self.assertEqual(detokenize_body(body), {"tokens": [3]})
                self.assertIsNone(encode_reply([123] * 1024))

    def test_unusual_json_keeps_reference_validation(self):
        for body in (b'{"tokens":[3],"other":null}', b'{"tokens":[3],"tokens":[0]}',
                     b'{"tokens":[0], "model":"abc", "model":null}', b'{"tokens":[true]}',
                     b'{"tokens":[3.0]}', b'{"tokens":["3"]}', b'{"tokens":[-1]}',
                     b'{"tokens":[4294967296]}', b'{"tokens":[1e400]}', b'{"tokens":[NaN]}',
                     b'{"tokens":[1]} {}', b'{"tokens":null}', b'[null,[3]]', b'{"model":"x"}',
                     b'{"tokens":[1,]}', b'{"tokens":[[3]]}', b'{"model":1, "tokens":[3]}',
                     b'{"tokens":' + b'[' * 101 + b']' * 101 + b'}'):
            raw = padded(body)
            with self.subTest(body=body):
                try:
                    expected = _json_object(raw)
                except ValueError as exc:
                    with self.assertRaises(ValueError) as actual:
                        detokenize_body(raw)
                    self.assertEqual(str(actual.exception), str(exc))
                else:
                    self.assertEqual(detokenize_body(raw), expected)


@unittest.skipUnless(hasattr(native, "parse_token_body"), "build the optional token JSON extension")
class TokenJson(unittest.TestCase):
    def test_named_model_null_and_escaped_field(self):
        for name in (None, "локальная 🧩"):
            raw = padded(b'{"to\\u006bens":[97,98],"model":' + json.dumps(name).encode() + b'}')
            req = detokenize_body(raw)
            self.assertEqual(req["model"], name)
            self.assertIsInstance(req["tokens"], PackedIds)
            self.assertEqual(req["tokens"].decode(ByteTokenizer()), "ab")

    def test_exact_json_and_id_bounds(self):
        rng = random.Random(4)
        ids = [0, 1, 10, 248319, 2**32-1] + [rng.randrange(248320) for _ in range(5000)]
        reply = encode_reply(ids)
        self.assertEqual(reply, json.dumps({"tokens": ids}))
        request = detokenize_body(reply.encode())
        self.assertEqual(request["tokens"].batch.as_list(), ids)
        with self.assertRaises(IndexError):
            request["tokens"].decode(tokenizer_of(vocabulary()[0]))

    def test_routing_uses_the_selected_vocabulary(self):
        qwen, other = qwen_service(), deepseek_service()
        qwen.tok = tokenizer_of(vocabulary()[0])
        router = Router([qwen, other])
        server = serve(router, port=0)
        try:
            ids = [65, 66, 67, 68] * 512
            self.assertNotEqual(qwen.tok.decode(ids), other.tok.decode(ids))
            for name, tokenizer in (("ds", other.tok), ("qwen", qwen.tok), ("missing", None)):
                with self.subTest(name=name):
                    body = json.dumps({"tokens": ids, "model": name})
                    self.assertGreater(len(body), 4096)
                    c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
                    try:
                        c.request("POST", "/detokenize", body, {"Content-Type": "application/json"})
                        reply = c.getresponse()
                        decoded = json.loads(reply.read())
                        if tokenizer is None:
                            self.assertEqual(reply.status, 404)
                        else:
                            self.assertEqual(reply.status, 200)
                            self.assertEqual(decoded, {"content": tokenizer.decode(ids)})
                    finally:
                        c.close()
        finally:
            router.stop()
            server.shutdown()
            server.server_close()

    def test_large_http_requests_and_concurrent_clients(self):
        svc = qwen_service()
        svc.tok = tok = tokenizer_of(vocabulary()[0])
        server = serve(svc, port=0)

        def post(path, body):
            c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
            try:
                c.request("POST", path, body, {"Content-Type": "application/json"})
                r = c.getresponse()
                data = r.read()
                self.assertEqual(int(r.getheader("Content-Length")), len(data))
                return r.status, data
            finally:
                c.close()

        def run(k):
            text = (f"ab{k} 💻 русский <think>\n" * 140)
            ids = tok.encode(text, parse_special=True)
            encoded = json.dumps({"tokens": ids}).encode()
            self.assertGreater(len(encoded), 4096)
            self.assertEqual(post("/tokenize", json.dumps({"content": text})), (200, encoded))
            status, reply = post("/detokenize", encoded)
            self.assertEqual((status, json.loads(reply)), (200, {"content": text}))

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(run, range(6)))
            invalid = (b'-1', b'true', b'2.0', b'4294967295', b'9999999999999999999999999999')
            for tail in invalid:
                body = b'{"tokens":[' + b'18,' * 2000 + tail + b']}'
                self.assertEqual(post("/detokenize", body)[0], 400)
        finally:
            svc.stop()
            server.shutdown()
            server.server_close()
