"""The OpenAPI document and the /docs and /redoc pages: what a client reads of the server's API."""
import json
import unittest
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from serve.api import openapi
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import POST_ONLY_PATHS, serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve/chat_template.jinja"

# What the document names: every POST route of the server, the model list and one model, the tokenizer, the
# server's own figures and the controls. A route added without a word in the document fails the drift check.
COVERED = set(POST_ONLY_PATHS) | {
    "/v1/models", "/v1/models/{model}", "/health", "/metrics", "/props", "/slots", "/status", "/v1/status",
    "/v1/load", "/v1/unload", "/sleep", "/wake", "/pause", "/v1/vram", "/v1/trace", "/v1/cache/clear",
    "/v1/answer_now", "/apply-template", "/v1/conversations", "/v1/responses/{response_id}",
}


def _refs(node, seen):
    """Every $ref in the document and whether it resolves."""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
            seen.append(ref)
        for v in node.values():
            _refs(v, seen)
    elif isinstance(node, list):
        for v in node:
            _refs(v, seen)


class Spec(unittest.TestCase):
    def test_the_document_is_a_whole_openapi_one(self):
        s = openapi.spec("1.2.3")
        self.assertEqual(s["openapi"], "3.1.0")
        self.assertEqual(s["info"]["version"], "1.2.3")
        self.assertEqual(openapi.spec()["info"]["version"], "0")   # the release version is the engine's
        self.assertEqual(s["servers"], [{"url": "./"}])            # the document's own place: a proxy prefix keeps working
        seen = []
        _refs(s, seen)
        self.assertTrue(seen)
        for ref in seen:
            self.assertIn(ref.rsplit("/", 1)[1], s["components"]["schemas"], ref)

    def test_the_spec_covers_the_routes(self):
        s = openapi.spec()
        self.assertTrue(COVERED <= set(s["paths"]), sorted(COVERED - set(s["paths"])))
        self.assertTrue(set(s["paths"]) <= COVERED, sorted(set(s["paths"]) - COVERED))
        for path, ops in s["paths"].items():
            for method, op in ops.items():
                self.assertIn("operationId", op, f"{method} {path}")
                self.assertIn("responses", op, f"{method} {path}")
        self.assertIn("post", s["paths"]["/v1/chat/completions"])
        self.assertIn("get", s["paths"]["/v1/models"])

    def test_the_pages_render_the_spec_by_a_relative_url(self):
        for kind, marker in (("/docs", "swagger-ui-bundle"), ("/redoc", "redoc.standalone")):
            html = openapi.docs_page(kind)
            self.assertIn("openapi.json", html)
            self.assertIn(marker, html)
            self.assertNotIn("http://127.0.0.1", html)          # a proxy prefix keeps working

    def test_the_pages_pin_cdn_assets_with_sri(self):
        class Assets(HTMLParser):
            def handle_starttag(self, tag, attrs):
                values = dict(attrs)
                if (tag == "link" and values.get("rel") == "stylesheet") or (tag == "script" and "src" in values):
                    assets.append(values)

        for kind, count in (("/docs", 2), ("/redoc", 1)):
            assets = []
            Assets().feed(openapi.docs_page(kind))
            self.assertEqual(len(assets), count)
            for tag in assets:
                url = tag.get("href") or tag.get("src", "")
                self.assertRegex(url, r"^https://unpkg\.com/[a-z0-9-]+@\d+\.\d+\.\d+/\S+$")
                self.assertEqual(tag.get("crossorigin"), "anonymous")
                self.assertRegex(tag.get("integrity", ""), r"^sha384-[A-Za-z0-9+/]{64}$")

    def test_chat_reasoning_budget_has_no_request_default(self):
        chat = openapi.spec()["components"]["schemas"]["ChatRequest"]
        budget = chat["properties"]["reasoning_budget_tokens"]
        self.assertEqual(budget["type"], "integer")
        self.assertNotIn("reasoning_budget_tokens", chat["required"])
        self.assertNotIn("default", budget)  # sending zero would opt out of the answer reserve

    def test_the_schemas_hold_what_the_server_accepts(self):
        # #2613's review: a text part matches two of ContentPart's branches, a completion names its prompt, and a
        # chat tool names its function inside "function"
        s = openapi.spec()
        schemas = s["components"]["schemas"]
        self.assertIn("anyOf", schemas["ContentPart"])
        self.assertNotIn("oneOf", schemas["ContentPart"])
        self.assertEqual(schemas["ContentPart"]["anyOf"][0], schemas["TextPart"])
        body = lambda path: s["paths"][path]["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"]
        self.assertEqual(body("/v1/chat/completions").rsplit("/", 1)[1], "ChatRequest")
        self.assertEqual(body("/v1/completions").rsplit("/", 1)[1], "CompletionRequest")
        self.assertEqual(schemas["ChatRequest"]["properties"]["tools"]["items"]["$ref"].rsplit("/", 1)[1], "ChatTool")
        nested, flat = schemas["ChatTool"]["anyOf"]
        self.assertEqual(nested["required"], ["type", "function"])
        self.assertEqual(nested["properties"]["function"]["required"], ["name"])
        self.assertEqual(flat["required"], ["name"])
        self.assertEqual(schemas["CompletionRequest"]["properties"]["prompt"]["oneOf"][1]["minItems"], 1)
        self.assertEqual(schemas["CompletionRequest"]["properties"]["prompt"]["oneOf"][1]["maxItems"], 1)
        content_types = [b.get("type") for b in schemas["ChatMessage"]["properties"]["content"]["oneOf"]]
        self.assertIn("null", content_types)
        self.assertEqual(body("/v1/messages/count_tokens").rsplit("/", 1)[1], "CountTokensRequest")
        self.assertNotIn("max_tokens", schemas["CountTokensRequest"]["required"])
        self.assertEqual(s["paths"]["/health"]["get"]["security"], [])
        tok_ok = s["paths"]["/tokenize"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]
        self.assertEqual(tok_ok["$ref"], "#/components/schemas/Tokens")


class OverHttp(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "Hi.", max_context=4096)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.svc.build = {"version": "1.2.3", "commit": "4503d9a78a"}     # the binary's --version, read once at start
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, r.read()

    def post(self, path, payload):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())

    def test_stored_responses_http_lifecycle(self):
        from serve.api.response_store import ResponseStore
        self.svc.response_store = ResponseStore(1 << 20)
        status, conv = self.post("/v1/conversations", {"model": "basalt"})
        self.assertEqual(status, 200)
        _, response = self.post("/v1/responses", {"model": "basalt", "conversation": conv["id"], "input": "hello"})
        self.assertTrue(response["store"])
        status, body = self.get("/v1/responses/" + response["id"])
        self.assertEqual(json.loads(body)["id"], response["id"])
        _, second = self.post("/v1/responses", {"model": "basalt", "previous_response_id": response["id"], "input": "again"})
        self.assertEqual(second["previous_response_id"], response["id"])
        request = urllib.request.Request(self.base + "/v1/responses/" + response["id"], method="DELETE")
        with urllib.request.urlopen(request) as result:
            self.assertTrue(json.load(result)["deleted"])
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post("/v1/conversations", {"metadata": {"x": "y"}})
        self.assertEqual(error.exception.code, 400)

    def test_the_server_answers_the_spec_and_the_pages(self):
        status, body = self.get("/openapi.json")
        self.assertEqual(status, 200)
        s = json.loads(body)
        self.assertEqual(s["openapi"], "3.1.0")
        self.assertEqual(s["info"]["version"], "1.2.3")          # the binary's build, when the server read one
        self.assertIn("/v1/chat/completions", s["paths"])
        for path, marker in (("/docs", "swagger-ui-bundle"), ("/redoc", "redoc.standalone")):
            status, body = self.get(path)
            self.assertEqual(status, 200)
            self.assertIn(marker.encode(), body)

    def test_the_pages_need_no_key_but_the_api_does(self):
        self.svc.api_key = "k3y"
        self.assertEqual(self.get("/openapi.json")[0], 200)
        self.assertEqual(self.get("/docs")[0], 200)
        self.assertEqual(self.get("/redoc")[0], 200)
        try:
            urllib.request.urlopen(self.base + "/v1/models", timeout=10)
            self.fail("the keyed API answered without its key")
        except urllib.error.HTTPError as e:
            e.close()
            self.assertEqual(e.code, 401)

    def test_documented_payloads_succeed_against_server(self):
        status, body = self.post("/v1/chat/completions", {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "pong"},
            ],
            "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "Hi.")

        for prompt in ("Hi", ["Hi"]):
            status, body = self.post("/v1/completions", {"prompt": prompt})
            self.assertEqual(status, 200)
            self.assertEqual(body["choices"][0]["text"], "Hi.")

        status, _ = self.get("/v1/status")
        self.assertEqual(status, 200)

        status, body = self.post("/v1/messages/count_tokens", {
            "model": "mock",
            "messages": [{"role": "user", "content": "Hi"}],
        })
        self.assertEqual(status, 200)
        self.assertIn("input_tokens", body)


if __name__ == "__main__":
    unittest.main()
