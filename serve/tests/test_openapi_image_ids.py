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

    def test_responses_and_token_counts_do_not_advertise_uuid_references(self):
        added = {"ChatContentPart", "ImageUploadPart", "ImageReferencePart", "MessagesInputBlock",
                 "MessagesImageUploadPart", "MessagesImageReferencePart"}
        for root in ("ResponsesRequest", "CountTokensRequest"):
            self.assertFalse(reachable(self.spec, root) & added)
        self.assertNotIn("uuid", self.spec["components"]["schemas"]["ImagePart"]["properties"])
        for path in ("/v1/responses", "/v1/messages/count_tokens"):
            operation = self.spec["paths"][path]["post"]
            self.assertFalse(any(p["name"].lower() == HEADER.lower() for p in operation.get("parameters", [])))
            for response in operation["responses"].values():
                self.assertNotIn(HEADER, response.get("headers", {}))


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
