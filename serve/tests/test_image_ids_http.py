"""Image references use the real HTTP authentication and Origin boundary with a CPU mock engine."""
import json
from pathlib import Path
import urllib.error
import urllib.request

from serve.service import Service
from serve.handler import serve
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.util.text import ByteTokenizer
from serve.tests.test_image_ids import Vision, request


def test_http_references_keep_owner_and_access_checks():
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "OK", max_context=4096), tok,
                  ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
    svc.vision = Vision()
    seen = []

    def prepare(messages, tools, kw, max_new, **kwargs):
        seen.append(messages)
        return [12, 13], False, max_new

    svc.prepare = prepare
    server = serve(svc, port=0)
    base = "http://127.0.0.1:" + str(server.server_address[1])

    def post(body, headers=None):
        call = urllib.request.Request(
            base + "/v1/chat/completions",
            json.dumps({"model": "basalt", "max_tokens": 8, **body}).encode(),
            {"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(call, timeout=10) as response:
                return response.status, dict(response.headers), json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), json.loads(error.read())

    try:
        code, headers, body = post({"messages": [{"role": "user", "content": "hello"}]})
        assert code == 200 and "X-Basalt-Image-Session" not in headers, (code, body)
        code, headers, body = post(request("frame", "https://allowed.test/pic"))
        assert code == 200, (code, body)
        token = headers["X-Basalt-Image-Session"]
        session = {"X-Basalt-Image-Session": token}
        code, headers, body = post(request("frame"), session)
        assert code == 200, (code, body)
        assert seen[-1] == seen[-2]
        original = seen[-1]
        code, headers, body = post(request("frame", "https://other.test/new"), session)
        assert code == 200 and seen[-1] == original, (code, body)
        code, headers, body = post(request("frame"), {**session, "Origin": "http://evil.example"})
        assert code == 403, (code, body)
        svc.cors_origins = ["http://allowed.example"]
        code, headers, body = post(request("frame"), {**session, "Origin": "http://allowed.example"})
        assert code == 200, (code, body)
        assert "X-Basalt-Image-Session" in headers.get("Access-Control-Expose-Headers", "")
        preflight = urllib.request.Request(
            base + "/v1/chat/completions", method="OPTIONS", headers={
                "Origin": "http://allowed.example", "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type, X-Basalt-Image-Session"})
        with urllib.request.urlopen(preflight, timeout=10) as response:
            assert response.status == 204
            assert "X-Basalt-Image-Session" in response.headers["Access-Control-Allow-Headers"]
        code, headers, body = post(request("frame"))
        assert code == 400 and "Cache miss" in body["error"]["message"], (code, body)
        code, headers, body = post(request("missing"), session)
        assert code == 400 and "Cache miss" in body["error"]["message"], (code, body)
        code, headers, body = post(request("secret", "/etc/private"), session)
        assert code == 400 and "local file refused" in body["error"]["message"], (code, body)
        code, headers, body = post(request("secret"), session)
        assert code == 400 and "Cache miss" in body["error"]["message"], (code, body)
        svc.api_key = "server-secret"
        code, headers, body = post(request("frame"), session)
        assert code == 401, (code, body)
        authorization = {"Authorization": "Bearer server-secret"}
        code, headers, body = post(request("key-frame", "https://allowed.test/key"), authorization)
        assert code == 200, (code, body)
        code, headers, body = post(request("key-frame"), authorization)
        assert code == 200, (code, body)
    finally:
        server.shutdown()
        server.server_close()
