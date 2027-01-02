"""The OpenAPI document and the /docs and /redoc pages: what a client reads of the server's API."""
import json
import unittest
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

from serve.api import openapi
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import POST_ONLY_PATHS, serve
from serve.service import Service
from serve.tests.test_loading import GatedEngine
from serve.tests.test_startup import Up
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

    def test_messages_tool_result_error_flag(self):
        blocks = openapi.spec()["components"]["schemas"]["MessagesBlock"]["oneOf"]
        result, = [b["properties"] for b in blocks if b["properties"]["type"]["const"] == "tool_result"]
        self.assertEqual(result["is_error"]["type"], "boolean")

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

    def test_chat_and_responses_explain_model_specific_effort(self):
        schemas = openapi.spec()["components"]["schemas"]
        chat = schemas["ChatRequest"]["properties"]["reasoning_effort"]
        responses = schemas["ResponsesRequest"]["properties"]["reasoning"]["properties"]["effort"]
        self.assertEqual(chat["description"], responses["description"])
        self.assertIn("reasoning.supported_efforts", chat["description"])
        self.assertIn("may still produce reasoning tokens", chat["description"])

    def test_chat_reasoning_budget_has_no_request_default(self):
        chat = openapi.spec()["components"]["schemas"]["ChatRequest"]
        budget = chat["properties"]["reasoning_budget_tokens"]
        self.assertEqual(budget["type"], "integer")
        self.assertNotIn("reasoning_budget_tokens", chat["required"])
        self.assertNotIn("default", budget)  # sending zero would opt out of the answer reserve

    def test_raw_completion_advertises_only_its_own_stream_controls(self):
        schemas = openapi.spec()["components"]["schemas"]
        raw = schemas["CompletionRequest"]
        chat = schemas["ChatRequest"]["properties"]
        for key in ("logprobs", "top_logprobs", "stream_options"):
            self.assertNotIn(key, raw["properties"])
            self.assertIn(key, chat)
        self.assertIn("usage", raw["properties"]["stream"]["description"])
        self.assertTrue(raw["additionalProperties"])   # existing clients may still send extra fields

    def test_response_timings_match_the_engine_fields(self):
        from jsonschema import Draft202012Validator
        from serve.service_core import request_timings

        spec = openapi.spec()
        response = spec["components"]["schemas"]["ResponseObject"]
        self.assertNotIn("timings", response.get("required", []))
        self.assertEqual(response["properties"]["timings"]["$ref"], "#/components/schemas/ResponseTimings")
        field = spec["components"]["schemas"]["ResponseTimings"]
        last = {"prompt_ms": 0, "reused": 8, "read_ms": 0, "drafts_offered": 3, "drafts_accepted": 2}
        timing = request_timings(8, 0, last, windows=1, window_tokens=3)
        self.assertEqual(set(field["properties"]), set(timing))
        Draft202012Validator(field).validate(timing)
        Draft202012Validator(field).validate(request_timings(8, 4, {"prompt_ms": 10, "decode_ms": 20}))
        content = spec["paths"]["/v1/responses"]["post"]["responses"]["200"]["content"]
        self.assertIn("beside `response`", content["text/event-stream"]["schema"]["description"])

    def test_sleep_wait_is_for_the_whole_server(self):
        spec = openapi.spec()
        body = spec["paths"]["/sleep"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema = Draft202012Validator(spec["components"]["schemas"][body["$ref"].split("/")[-1]])
        for req in ({}, {"model": "A"}, {"wait_s": 0}, {"wait_s": 0.25}, {"wait_s": 3600}):
            schema.validate(req)
        for req in ({"model": "A", "wait_s": 1}, {"wait_s": -1}, {"wait_s": 3601}, {"wait_s": True}, {"x": 1}):
            self.assertFalse(schema.is_valid(req), req)
        wake = spec["paths"]["/wake"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        wake_schema = Draft202012Validator(spec["components"]["schemas"][wake["$ref"].split("/")[-1]])
        self.assertFalse(wake_schema.is_valid({"wait_s": 1}))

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


class ModelDiscovery(Up):
    def setUp(self):
        super().setUp()
        self.spec = self.call("GET", "/openapi.json")[1]

    def response(self, path, code=200):
        status, body, _ = self.call("GET", path)
        self.assertEqual(status, code, body)
        route = "/v1/models/{model}" if path.startswith("/v1/models/") else path
        response = self.spec["paths"][route]["get"]["responses"][str(code)]
        schema = response["content"]["application/json"]["schema"]
        Draft202012Validator(
            {**schema, "components": self.spec["components"]}
        ).validate(body)
        return body

    def test_discovery_before_and_after_the_checks(self):
        self.assertEqual(
            self.response("/v1/models")["data"][0]["status"]["value"], "starting"
        )
        tok = ByteTokenizer()
        engine = GatedEngine(tok)
        svc = Service(engine, tok, ChatTemplate.from_file(TEMPLATE), model_name="Alpha")
        self.router.add_service(svc, 0)
        self.registry.failed(1, "bad pack")
        self.registry.finish()
        self.assertEqual(
            self.response("/v1/models/Beta")["status"],
            {"value": "failed", "error": "bad pack"},
        )
        self.assertEqual(
            self.response("/v1/models/Alpha")["status"]["value"], "unloaded"
        )
        svc.loading = True
        self.assertEqual(
            self.response("/v1/models/Alpha")["status"]["value"], "loading"
        )
        svc.loading, engine.up = False, True
        row = self.response("/v1/models")["models"][0]
        self.assertEqual(row["status"]["value"], "loaded")
        self.assertEqual(row["architecture"]["input_modalities"], ["text"])

        model = Draft202012Validator(self.spec["components"]["schemas"]["Model"])
        for bad in (
            {"status": {"value": "unknown"}},
            {"status": {"value": "failed", "error": 42}},
            {"meta": {"n_ctx": "unknown"}},
            {"architecture": {**row["architecture"], "input_modalities": "text"}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                model.validate({**row, **bad})

    def test_multi_model_rows_for_clients_that_reject_unknown_fields(self):
        self.router.max_loaded = 2
        self.register(0, "Alpha")
        self.router.front.card = {"gpus": 2, "gpu_ids": [0, 1], "slots": 4, "kv": "int8", "video": True}
        listing = self.response("/v1/models")
        model = self.spec["components"]["schemas"]["Model"]
        strict = Draft202012Validator({**model, "additionalProperties": False})
        for row in listing["data"]:
            strict.validate(row)
        with self.assertRaises(ValidationError):
            Draft202012Validator(self.spec["components"]["schemas"]["ModelList"]).validate({})

    def test_the_unknown_id_error_matches_the_documented_404(self):
        error = self.response("/v1/models/missing", 404)["error"]
        self.assertEqual(error["code"], "model_not_found")
        self.assertIsNone(error["param"])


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

    def test_responses_tool_declarations_and_replay_match_the_served_schema(self):
        spec = json.loads(self.get("/openapi.json")[1])
        path = "/v1/responses"
        schema = spec["paths"][path]["post"]["requestBody"]["content"]["application/json"]["schema"]
        check = Draft202012Validator({**schema, "components": spec["components"]})
        user = {"role": "user", "content": "Read the file."}
        namespace = {"type": "namespace", "name": "files", "tools": [{"name": "read"}]}
        search = {"type": "tool_search", "execution": "client"}
        call = {"type": "tool_search_call", "call_id": "s", "execution": "client", "arguments": {"query": "read"}}
        found = {"type": "tool_search_output", "call_id": "s", "execution": "client", "tools": [namespace]}
        read = {"type": "function_call", "namespace": "files", "name": "read", "call_id": "r", "arguments": {}}
        result = {"type": "function_call_output", "call_id": "r", "output": "done"}
        for request in (
                {"tools": [namespace], "input": [user, read, result]},
                {"tools": [{"type": "custom", "name": "read_label"}], "input": [user]},
                {"tools": [search], "input": [user, call, found]},
                {"input": [{"type": "additional_tools", "tools": [namespace]}, user]}):
            with self.subTest(request=request):
                body = {"model": "mock", **request}
                check.validate(body)
                self.assertEqual(self.post(path, body)[0], 200)

        def reject_name(body, param):
            with self.assertRaises(urllib.error.HTTPError) as caught:
                self.post(path, body)
            with caught.exception as error:
                self.assertEqual(error.code, 400)
                self.assertEqual(json.load(error)["error"]["param"], param)
            self.assertFalse(check.is_valid(body))

        empty = {"model": "mock", "input": "hi", "tools": [{**namespace, "tools": [{"name": ""}]}]}
        reject_name(empty, "tools[0].tools[0].name")
        for kind, args in (("function_call", {"arguments": "{}"}), ("custom_tool_call", {"input": "x"})):
            output = {"type": kind + "_output", "call_id": "c", "output": "done"}
            for fields in ({"name": "read"}, {"name": ""}, {}):
                with self.subTest(kind=kind, fields=fields):
                    item = {"type": kind, "call_id": "c", **args, **fields}
                    body = {"model": "mock", "input": [user, item, output]}
                    if fields.get("name"):
                        check.validate(body)
                        self.assertEqual(self.post(path, body)[0], 200)
                    else:
                        reject_name(body, "input[1].name")
        for tool in ({"type": "function"}, {"type": "custom"}, {**namespace, "tools": [search]},
                     {**search, "name": "other"}):
            with self.subTest(tool=tool):
                self.assertFalse(check.is_valid({"input": "hi", "tools": [tool]}))

    def test_incomplete_response_matches_the_served_schema(self):
        spec = json.loads(self.get("/openapi.json")[1])
        path = "/v1/responses"
        schema = spec["paths"][path]["post"]["responses"]["200"]["content"]["application/json"]["schema"]
        status, reply = self.post(path, {"model": "mock", "input": "Hi", "max_output_tokens": 1})
        self.assertEqual((status, reply["status"]), (200, "incomplete"))
        Draft202012Validator({**schema, "components": spec["components"]}).validate(reply)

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
