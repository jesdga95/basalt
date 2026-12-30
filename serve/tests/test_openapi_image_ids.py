"""The served client contract represents UUID image uploads and follow-up references."""
import copy
import json
from pathlib import Path
import unittest
import urllib.request

from jsonschema import Draft202012Validator, ValidationError

from serve.api import openapi
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_image_ids import Vision
from serve.util.text import ByteTokenizer


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
UPLOAD = {"type": "image_url", "uuid": "frame-1", "image_url": {"url": "data:image/png;base64," + PNG}}
REFERENCE = {"type": "image_url", "uuid": "frame-1", "image_url": None}
HEADER = "X-Basalt-Image-Session"
ROUTES = {"/v1/chat/completions": "ChatRequest", "/v1/messages": "MessagesRequest"}


def validator(spec, name):
    schema = {"$ref": f"#/components/schemas/{name}", "components": spec["components"]}
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def request(part, stream=False):
    return {"model": "mock", "max_tokens": 8, "stream": stream,
            "messages": [{"role": "user", "content": [part]}]}


def reachable(spec, root):
    """Schema names reached by the request, including recursive content schemas."""
    seen, pending = set(), [{"$ref": f"#/components/schemas/{root}"}]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if ref and ref.startswith("#/components/schemas/"):
                name = ref.rsplit("/", 1)[1]
                if name not in seen:
                    seen.add(name)
                    pending.append(spec["components"]["schemas"][name])
            pending.extend(value for key, value in node.items() if key != "$ref")
        elif isinstance(node, list):
            pending.extend(node)
    return seen


class ImageContract(unittest.TestCase):
    def setUp(self):
        self.spec = openapi.spec()

    def test_explicit_upload_and_reference_schemas(self):
        validator(self.spec, "ImageUploadPart").validate(UPLOAD)
        validator(self.spec, "ImageReferencePart").validate(REFERENCE)
        for invalid in (
                {"type": "image_url", "image_url": None},
                {**REFERENCE, "uuid": ""},
                {**REFERENCE, "uuid": 4},
                {**REFERENCE, "uuid": None},
                {**REFERENCE, "uuid": "x" * 1025}):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValidationError):
                    validator(self.spec, "ImageReferencePart").validate(invalid)
                for content in ("ChatContentPart", "MessagesInputBlock"):
                    with self.assertRaises(ValidationError):
                        validator(self.spec, content).validate(invalid)
                for name in ROUTES.values():
                    with self.assertRaises(ValidationError):
                        validator(self.spec, name).validate(request(invalid))
        invalid_upload = {**UPLOAD, "image_url": {"url": None}}
        with self.assertRaises(ValidationError):
            validator(self.spec, "ImageUploadPart").validate(invalid_upload)
        for content in ("ChatContentPart", "MessagesInputBlock"):
            with self.assertRaises(ValidationError):
                validator(self.spec, content).validate(invalid_upload)

    def test_messages_source_upload_and_reference(self):
        upload = {"type": "image", "uuid": "frame-1", "source": {
            "type": "base64", "media_type": "image/png", "data": PNG}}
        reference = {"type": "image", "uuid": "frame-1"}
        validator(self.spec, "MessagesImageUploadPart").validate(upload)
        validator(self.spec, "MessagesImageReferencePart").validate(reference)
        for name in ROUTES.values():
            validator(self.spec, name).validate(request(upload))
            validator(self.spec, name).validate(request(reference))
        nested = request({"type": "tool_result", "tool_use_id": "call-1", "content": [reference]})
        validator(self.spec, "MessagesRequest").validate(nested)

    def test_existing_non_uuid_shapes_keep_their_contract(self):
        for part in (
                {"type": "input_image", "url": "https://example.com/image.png"},
                {"type": "image", "source": {"path": "image.png"}},
                {"type": "image", "source": {"url": "https://example.com/image.png"}},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}):
            with self.subTest(part=part):
                validator(self.spec, "ContentPart").validate(part)
                validator(self.spec, "ChatContentPart").validate(part)
        for content in ("tool output", [{"type": "text", "text": "tool output"}], {"text": "tool output"}):
            part = {"type": "tool_result", "tool_use_id": "call-1", "content": content}
            with self.subTest(content=content):
                validator(self.spec, "MessagesBlock").validate(part)
                validator(self.spec, "MessagesInputBlock").validate(part)
                validator(self.spec, "MessagesRequest").validate(request(part))

    def test_session_headers_cover_json_and_streaming_success(self):
        for path in ROUTES:
            operation = self.spec["paths"][path]["post"]
            parameter = next(p for p in operation["parameters"] if p["name"].lower() == HEADER.lower())
            self.assertEqual(parameter["in"], "header")
            self.assertIs(parameter["required"], False)
            self.assertEqual(parameter["schema"]["pattern"], "^[0-9a-f]{64}$")
            success = operation["responses"]["200"]
            self.assertEqual(set(success["content"]), {"application/json", "text/event-stream"})
            header = success["headers"][HEADER]
            self.assertIs(header["required"], False)
            self.assertEqual(header["schema"], parameter["schema"])

    def test_responses_and_token_counts_share_the_image_contract(self):
        for path, root in (("/v1/responses", "ResponsesRequest"),
                           ("/v1/messages/count_tokens", "CountTokensRequest")):
            self.assertTrue({"ImageUploadPart", "ImageReferencePart"} <= reachable(self.spec, root))
            operation = self.spec["paths"][path]["post"]
            self.assertIn(HEADER, operation["responses"]["200"]["headers"])
            self.assertIn(HEADER, [p["name"] for p in operation["parameters"]])
            for part in (UPLOAD, REFERENCE, {**REFERENCE, "uuid": ""}):
                body = {"model": "mock", "messages": [{"role": "user", "content": [part]}]}
                if root == "ResponsesRequest":
                    body["input"] = [{"type": "message", **body.pop("messages")[0]}]
                self.assertEqual(validator(self.spec, root).is_valid(body), bool(part["uuid"]))
        for item in ({"role": "user", "content": [REFERENCE]},
                     {"type": "function_call_output", "call_id": "a", "output": ["read", REFERENCE]},
                     {"type": "custom_tool_call_output", "call_id": "b", "output": REFERENCE}):
            validator(self.spec, "ResponsesRequest").validate({"model": "mock", "input": [item]})
        self.assertNotIn("uuid", self.spec["components"]["schemas"]["ImagePart"]["properties"])


class ImageContractOverHttp(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.service = Service(MockEngine(tok, "OK", max_context=4096), tok,
                               ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.service.vision = Vision()
        self.seen = []

        def prepare(messages, tools, kwargs, max_new, **options):
            self.seen.append(messages)
            return [12, 13], False, max_new

        self.service.prepare = prepare
        self.server = serve(self.service, port=0)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_served_spec_and_actual_upload_then_null_reference(self):
        with urllib.request.urlopen(self.base + "/openapi.json", timeout=10) as response:
            spec = json.load(response)
        for path, name in ROUTES.items():
            for part, stream in ((UPLOAD, False), (REFERENCE, False), (REFERENCE, True)):
                with self.subTest(path=path, stream=stream, part=part):
                    payload = request(copy.deepcopy(part), stream)
                    validator(spec, name).validate(payload)
                    validator(spec, "ImageReferencePart" if part is REFERENCE else "ImageUploadPart").validate(part)
                    headers = {"Content-Type": "application/json"}
                    if part is REFERENCE:
                        headers[HEADER] = session
                    call = urllib.request.Request(self.base + path, json.dumps(payload).encode(), headers)
                    with urllib.request.urlopen(call, timeout=10) as response:
                        self.assertEqual(response.status, 200)
                        session = response.headers[HEADER]
                        Draft202012Validator(spec["paths"][path]["post"]["responses"]["200"]["headers"][
                            HEADER]["schema"]).validate(session)
                        result = response.read()
                        if stream:
                            self.assertIn(b"data:", result)
                            self.assertNotIn(b'"error"', result)
                        else:
                            self.assertIsInstance(json.loads(result), dict)
                    if part is REFERENCE:
                        self.assertEqual(self.seen[-1], initial)
                    else:
                        initial = self.seen[-1]

    def _post(self, path, body, session=None):
        headers = {"Content-Type": "application/json"}
        if session:
            headers[HEADER] = session
        call = urllib.request.Request(self.base + path, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(call, timeout=10) as response:
            return response.headers.get(HEADER), response.read()

    def test_responses_replay_tool_screenshots_and_count_in_the_same_session(self):
        part = {**UPLOAD, "type": "input_image"}
        body = {"model": "mock", "input": [{"role": "user", "content": [part]}], "max_output_tokens": 16}
        session, _ = self._post("/v1/responses", body)
        self.assertTrue(session)
        first = self.seen[-1][-1]["content"]
        ref = {**REFERENCE, "type": "input_image"}
        body["input"][0]["content"] = [ref]
        with self.assertRaises(urllib.error.HTTPError) as error:
            self._post("/v1/responses", body)
        self.assertEqual(error.exception.code, 400)
        self.assertIn(b"Cache miss", error.exception.read())
        body["stream"] = True
        echoed, data = self._post("/v1/responses", body, session)
        self.assertEqual(echoed, session)
        self.assertIn(b"response.completed", data)
        self.assertEqual(self.seen[-1][-1]["content"], first)
        with urllib.request.urlopen(self.base + "/openapi.json", timeout=10) as response:
            check = validator(json.load(response), "ResponsesRequest")
        for kind, args in (("function_call", {"arguments": "{}"}), ("custom_tool_call", {"input": "read"})):
            for output in (ref, [ref]):
                body["input"] = [{"role": "user", "content": "read"},
                                 {"type": kind, "name": "screen", "call_id": "c", **args},
                                 {"type": kind + "_output", "call_id": "c", "output": output}]
                check.validate(body)
                self._post("/v1/responses", body, session)
                self.assertEqual(self.seen[-1][-1]["content"], first)
        counted = []
        self.service.count_media_tokens = lambda *args: counted.append(args[0]) or 37
        echoed, data = self._post("/v1/messages/count_tokens", request(ref), session)
        self.assertEqual(echoed, session)
        self.assertEqual(json.loads(data), {"input_tokens": 37})
        self.assertEqual(counted[0][-1]["content"], first)
        self.assertEqual(len(self.service.vision.calls), 1)

    def test_responses_does_not_resolve_arbitrary_tool_json(self):
        body = {"model": "mock", "input": [
            {"role": "user", "content": "read"},
            {"type": "function_call", "name": "screen", "call_id": "c", "arguments": json.dumps(UPLOAD)},
            {"type": "function_call_output", "call_id": "c", "output": {"nested": UPLOAD}}],
            "messages": request(UPLOAD)["messages"], "max_output_tokens": 16}
        session, _ = self._post("/v1/responses", body)
        self.assertIsNone(session)
        self.assertEqual(self.service.vision.calls, [])

    def test_minimum_area_is_request_local_and_validated_before_prepare(self):
        levels = []
        prepare = self.service.prepare

        def observe(*args, **kwargs):
            levels.append(self.service.request_ctx.min_image_area)
            return prepare(*args, **kwargs)

        self.service.prepare = observe
        for path in ROUTES:
            for options in ({"min_image_area_percent": 80}, {}):
                payload = dict(request(copy.deepcopy(UPLOAD)), **options)
                call = urllib.request.Request(self.base + path, json.dumps(payload).encode(),
                                              {"Content-Type": "application/json"})
                with urllib.request.urlopen(call, timeout=10) as response:
                    self.assertEqual(response.status, 200)
        for path in (*ROUTES, "/v1/messages/count_tokens", "/v1/responses"):
            for value in (0, 101, -1, "40", True, None, 50.1):
                payload = dict(request(copy.deepcopy(UPLOAD)), min_image_area_percent=value)
                call = urllib.request.Request(self.base + path, json.dumps(payload).encode(),
                                              {"Content-Type": "application/json"})
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(call, timeout=10)
                with ctx.exception as error:
                    self.assertEqual(error.code, 400)
                    self.assertIn(b"min_image_area_percent", error.read())
        self.assertEqual(levels, [80, 0, 80, 0])

    def test_budget_only_when_reported_by_an_active_encoder(self):
        engine = self.service.engine
        engine.info = {}
        self.assertNotIn("image_budget", self.service.v1_status()["vision"])
        budget = dict(max_tokens=1390, token_stride=32, room_mib=1127, full_mib=3616, device=1)
        engine.info = {"image_" + k: v for k, v in budget.items()}
        self.assertEqual(self.service.v1_status()["vision"]["image_budget"], budget)
        engine.alive = lambda: False
        self.assertNotIn("image_budget", self.service.v1_status()["vision"])
        engine.alive = lambda: True
        self.service.vision = None
        self.assertNotIn("image_budget", self.service.v1_status()["vision"])
