"""Stored Responses work from browsers while the existing access checks still apply."""
import http.client
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from serve.api.response_store import ResponseStore
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer


ORIGIN = "https://chat.example.com"
FOREIGN = "https://foreign.example.com"
TEMPLATE = Path(__file__).resolve().parents[2] / "serve/chat_template.jinja"


@contextmanager
def server(api_key="", store_bytes=1 << 20, max_context=4096):
    tokenizer = ByteTokenizer()
    service = Service(MockEngine(tokenizer, "Hello.", max_context=max_context), tokenizer,
                      ChatTemplate.from_file(TEMPLATE))
    service.response_store = ResponseStore(store_bytes)
    service.cors_origins = [ORIGIN]
    service.api_key = api_key
    httpd = serve(service, port=0)

    def request(method, path, body=None, headers=None):
        client = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        try:
            client.request(method, path, body=body, headers=headers or {})
            response = client.getresponse()
            raw = response.read()
            return response.status, dict(response.getheaders()), json.loads(raw) if raw else None
        finally:
            client.close()

    try:
        yield request
    finally:
        httpd.shutdown()
        httpd.server_close()


def create(request, headers=None):
    status, _, response = request("POST", "/v1/responses",
                                  json.dumps({"model": "basalt", "input": "hello", "max_output_tokens": 32}),
                                  {"Origin": ORIGIN, "Content-Type": "application/json", **(headers or {})})
    assert status == 200
    return "/v1/responses/" + response["id"]


def test_allowed_origin_reads_and_deletes_without_body_or_content_type():
    with server() as request:
        path = create(request)
        status, headers, response = request("GET", path, headers={"Origin": ORIGIN})
        assert status == 200
        assert headers["Access-Control-Allow-Origin"] == ORIGIN
        assert response["id"] == path.rsplit("/", 1)[1]
        status, headers, response = request("DELETE", path, headers={"Origin": ORIGIN})
        assert status == 200 and response["deleted"]
        assert headers["Access-Control-Allow-Origin"] == ORIGIN
        assert request("GET", path, headers={"Origin": ORIGIN})[0] == 404


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_foreign_origin_and_host_still_refused(method):
    with server() as request:
        path = create(request)
        assert request(method, path, headers={"Origin": FOREIGN})[0] == 403
        assert request(method, path, headers={"Origin": ORIGIN, "Host": "evil.example.com"})[0] == 403
        assert request("GET", path, headers={"Origin": ORIGIN})[0] == 200


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_stored_responses_require_the_api_key(method):
    with server(api_key="test-key") as request:
        authorized = {"Origin": ORIGIN, "Authorization": "Bearer test-key"}
        path = create(request, authorized)
        for auth in (None, "Bearer incorrect"):
            headers = {"Origin": ORIGIN}
            if auth:
                headers["Authorization"] = auth
            assert request(method, path, headers=headers)[0] == 401
        assert request(method, path, headers=authorized)[0] == 200


def test_browser_post_still_requires_json():
    with server() as request:
        for path in ("/v1/responses", "/v1/conversations"):
            assert request("POST", path, "{}", {"Origin": ORIGIN, "Content-Type": "text/plain"})[0] == 415
            assert request("POST", path, "{}", {"Origin": ORIGIN})[0] == 415
        assert create(request)


@pytest.mark.parametrize("api_key", ["", "test-key"])
def test_delete_preflight_needs_no_credentials_and_only_allows_listed_origin(api_key):
    with server(api_key=api_key) as request:
        headers = {"Origin": ORIGIN, "Access-Control-Request-Method": "DELETE",
                   "Access-Control-Request-Headers": "Authorization"}
        status, allowed, body = request("OPTIONS", "/v1/responses/resp_a", headers=headers)
        assert status == 204 and body is None
        assert allowed["Access-Control-Allow-Origin"] == ORIGIN
        assert "DELETE" in allowed["Access-Control-Allow-Methods"].split(", ")
        assert allowed["Access-Control-Allow-Headers"] == "Authorization"
        status, refused, _ = request("OPTIONS", "/v1/responses/resp_a", headers={**headers, "Origin": FOREIGN})
        assert status == 204
        assert "Access-Control-Allow-Origin" not in refused


@pytest.mark.parametrize("saved_turns", [0, 3])
def test_oversized_conversation_turn_invalidates_history(saved_turns):
    with server(store_bytes=8192, max_context=32768) as request:
        headers = {"Origin": ORIGIN, "Content-Type": "application/json"}

        def post(path, body):
            status, _, response = request("POST", path, json.dumps(body), headers)
            assert status == 200
            return response

        cid = post("/v1/conversations", {})["id"]
        sibling = post("/v1/conversations", {})["id"]
        kept = post("/v1/responses", {"conversation": sibling, "input": "keep this turn"})
        saved = []
        for turn in range(saved_turns):
            saved.append(post("/v1/responses", {"conversation": cid, "input": f"turn {turn}"})["id"])
        oversized = post("/v1/responses", {"conversation": cid, "input": "x" * 10000})
        for rid in [*saved, oversized["id"]]:
            assert request("GET", "/v1/responses/" + rid, headers=headers)[0] == 404
        for conversation in (cid, {"id": cid}):
            status, _, error = request("POST", "/v1/responses",
                                       json.dumps({"conversation": conversation, "input": "continue"}), headers)
            assert status == 404
            assert error["error"]["param"] == "conversation"
        assert request("GET", "/v1/responses/" + kept["id"], headers=headers)[0] == 200
        assert post("/v1/responses", {"conversation": sibling, "input": "continue"})["status"] == "completed"
