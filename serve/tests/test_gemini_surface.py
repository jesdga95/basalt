"""The Gemini API's shapes: generateContent and its stream, countTokens, computeTokens, the models, the Files API,
cachedContent, and the refusals in Google's error form."""
from __future__ import annotations

import base64
import http.client
import io
import json
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.api.gemini import finish_reason, function_calling, gemini_collect, logprobs_result  # noqa: E402
from serve.api.gemini_schema import json_schema  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate, gemini_to_messages, gemini_tools  # noqa: E402
from serve.handler import gemini_action, gemini_rest  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
MODEL = "basalt"
CONTENTS = [{"role": "user", "parts": [{"text": "hi"}]}]
CALL = "<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
WEATHER = {"name": "weather", "description": "The weather of a city",
           "parameters": {"type": "OBJECT", "properties": {"city": {"type": "STRING"}}, "required": ["city"]}}


def request(path, body=None, method="POST", headers=None, port=0):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        data = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else None
        c.request(method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()
    finally:
        c.close()


class Unit(unittest.TestCase):
    def test_the_paths_under_the_two_versions(self):
        self.assertEqual(gemini_rest("/v1beta/models/basalt:generateContent?alt=sse"), "models/basalt:generateContent")
        self.assertEqual(gemini_rest("/v1/models/basalt:generateContent"), "models/basalt:generateContent")
        self.assertEqual(gemini_rest("/v1beta/cachedContents"), "cachedContents")
        self.assertIsNone(gemini_rest("/v1/models"))                    # OpenAI's list unless a Gemini key is sent
        self.assertIsNone(gemini_rest("/v1/chat/completions"))
        self.assertEqual(gemini_action("models/basalt:streamGenerateContent"), ("basalt", "streamGenerateContent"))
        self.assertEqual(gemini_action("models/gemini%2Dx:countTokens"), ("gemini-x", "countTokens"))
        self.assertEqual(gemini_action("models/basalt"), (None, None))

    def test_the_engines_reasons_become_gemini_ones(self):
        self.assertEqual([finish_reason(x) for x in ("stop", "length", "cancel", "error", "disconnect")],
                         ["STOP", "MAX_TOKENS", "STOP", "STOP", "STOP"])

    def test_a_gemini_schema_becomes_json_schema(self):
        out = json_schema({"type": "OBJECT", "properties": {"b": {"type": "STRING", "nullable": True},
                                                            "a": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
                           "required": ["a", "b"], "propertyOrdering": ["b", "a"]}, "s")
        self.assertEqual(out["type"], "object")
        self.assertEqual(list(out["properties"]), ["b", "a"])          # propertyOrdering decides the order
        self.assertEqual(out["properties"]["b"]["type"], ["string", "null"])
        self.assertEqual(out["properties"]["a"]["items"], {"type": "integer"})

    def test_logprobs_take_gemini_s_shape(self):
        entry = {"token": "a", "logprob": -0.5, "bytes": [97], "top_logprobs": [{"token": "a", "logprob": -0.5, "bytes": [97]}]}
        result = logprobs_result([entry], True)
        self.assertEqual(result["chosenCandidates"][0], {"token": "a", "logProbability": -0.5, "tokenBytes": "YQ=="})
        self.assertEqual(result["topCandidates"][0]["logProbabilitySum"], -0.5)
        self.assertNotIn("topCandidates", logprobs_result([entry], False))

    def test_chunks_fold_into_one_response(self):
        out = gemini_collect([{"candidates": [{"content": {"role": "model", "parts": [{"text": "an"}]}, "index": 0}],
                              "modelVersion": "m", "responseId": "g", "usageMetadata": {"promptTokenCount": 3}},
                             {"candidates": [{"content": {"role": "model", "parts": [{"text": "swer"}]}, "index": 0,
                                             "finishReason": "STOP"}], "modelVersion": "m", "responseId": "g",
                              "usageMetadata": {"totalTokenCount": 5}}])
        self.assertEqual(out["candidates"][0]["content"]["parts"], [{"text": "an"}, {"text": "swer"}])
        self.assertEqual(out["candidates"][0]["finishReason"], "STOP")
        self.assertEqual(out["usageMetadata"]["totalTokenCount"], 5)
        self.assertEqual(out["responseId"], "g")

    def test_tool_config_names_the_engine_s_choice(self):
        tools = [{"name": "a", "parameters": {}}, {"name": "b", "parameters": {}}]
        self.assertEqual(function_calling({}, tools), (tools, None))
        self.assertEqual(function_calling({"toolConfig": {"functionCallingConfig": {"mode": "NONE"}}}, tools), (None, None))
        offered, choice = function_calling({"toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["b"]}}},
                                           tools)
        self.assertEqual([t["name"] for t in offered], ["b"])
        self.assertEqual(choice, {"type": "function", "function": {"name": "b"}})
        with self.assertRaises(ValueError):
            function_calling({"toolConfig": {"functionCallingConfig": {"mode": "SOMETIMES"}}}, tools)


class Conversion(unittest.TestCase):
    """The Gemini part shapes that become the engine's items."""

    def test_an_inline_video_is_a_video_item_with_its_fps(self):
        messages, _, _ = gemini_to_messages({"contents": [{"role": "user", "parts": [
            {"text": "describe"}, {"inlineData": {"mime_type": "video/mp4", "data": "QUJD"},
                                   "videoMetadata": {"fps": 2, "startOffset": "0s"}}]}]})
        videos = [p for p in messages[-1]["content"] if p.get("type") == "video"]
        self.assertEqual(len(videos), 1)
        self.assertTrue(videos[0]["source"].startswith("data:video/mp4;base64,"))
        self.assertEqual(videos[0]["fps"], 2)

    def test_an_inline_image_stays_an_image_item(self):
        messages, _, _ = gemini_to_messages({"contents": [{"role": "user", "parts": [
            {"inlineData": {"mimeType": "image/png", "data": "QUJD"}}]}]})
        self.assertEqual([p.get("type") for p in messages[-1]["content"]], ["image"])

    def test_a_video_fps_is_limited_to_24(self):
        with self.assertRaises(ValueError):
            gemini_to_messages({"contents": [{"role": "user", "parts": [
                {"inlineData": {"mime_type": "video/mp4", "data": "QUJD"}, "videoMetadata": {"fps": 25}}]}]})
        messages, _, _ = gemini_to_messages({"contents": [{"role": "user", "parts": [
            {"inlineData": {"mime_type": "video/mp4", "data": "QUJD"}, "videoMetadata": {"fps": 24}}]}]})
        self.assertEqual([p for p in messages[-1]["content"] if p.get("type") == "video"][0]["fps"], 24)

    def test_an_inline_document_is_a_document_part(self):
        messages, _, _ = gemini_to_messages({"contents": [{"role": "user", "parts": [
            {"inlineData": {"mimeType": "text/plain", "data": base64.b64encode(b"notes").decode()}}]}]})
        content = messages[-1]["content"]                      # the document's text, as the engine reads it
        self.assertIsInstance(content, str)
        self.assertIn("notes", content)

    def test_a_function_call_and_its_response_pair_by_id(self):
        messages, _, _ = gemini_to_messages({"contents": [
            {"role": "model", "parts": [{"functionCall": {"id": "c1", "name": "weather", "args": {"city": "Paris"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"id": "c1", "name": "weather", "response": {"t": 12}}},
                                       {"text": "and tomorrow?"}]}]})
        self.assertEqual([m["role"] for m in messages], ["assistant", "user", "tool"])
        self.assertEqual(messages[2]["content"], '{"t": 12}')

    def test_a_model_turn_s_thought_text_is_not_resent(self):
        messages, _, _ = gemini_to_messages({"contents": [
            {"role": "model", "parts": [{"thought": True, "text": "thinking"}, {"text": "answer"}]}]})
        self.assertEqual(messages[-1]["content"], "answer")

    def test_gemini_parameters_become_json_schema_and_hosted_tools_are_left_out(self):
        tools = gemini_tools([{"googleSearch": {}}, {"functionDeclarations": [WEATHER]}])
        self.assertEqual([t["name"] for t in tools], ["weather"])
        self.assertEqual(tools[0]["parameters"]["type"], "object")
        with self.assertRaises(ValueError):
            gemini_tools([{"timeTravel": {}}])

    def test_thinking_config(self):
        _, _, kw = gemini_to_messages({"contents": CONTENTS, "generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}})
        self.assertEqual(kw, {"enable_thinking": False})
        req = {"contents": CONTENTS, "generationConfig": {"thinkingConfig": {"thinking_level": "HIGH"}}}
        self.assertEqual(gemini_to_messages(req)[2], {"reasoning_effort": "high"})
        req = {"contents": CONTENTS, "generationConfig": {"thinkingConfig": {"thinkingBudget": 4096}}}
        gemini_to_messages(req)
        self.assertEqual(req["reasoning_budget_tokens"], 4096)
        for level, effort in (("MINIMAL", "minimal"), ("LOW", "low"), ("XHIGH", "max"), ("minimal", "minimal")):
            req = {"contents": CONTENTS, "generationConfig": {"thinkingConfig": {"thinkingLevel": level}}}
            self.assertEqual(gemini_to_messages(req)[2], {"reasoning_effort": effort}, level)
        with self.assertRaises(ValueError):
            gemini_to_messages({"contents": CONTENTS, "generationConfig": {"thinkingConfig": {"thinkingLevel": "MAX"}}})

    def test_an_unknown_role_is_refused(self):
        with self.assertRaises(ValueError):
            gemini_to_messages({"contents": [{"role": "robot", "parts": [{"text": "hi"}]}]})


class Surface(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "Thinking.</think>answer of basalt", max_context=4096)
        self.service = Service(self.engine, tok, TEMPLATE)
        self.httpd = serve(self.service, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def call(self, path, body=None, method="POST", headers=None):
        status, head, raw = request(path, body, method, headers, self.port)
        return status, head, json.loads(raw) if raw[:1] in (b"{", b"[") else raw

    def gen(self, action="generateContent", query="", version="v1beta", model=MODEL):
        return f"/{version}/models/{model}:{action}{query}"

    def chunks_of(self, raw):
        return [json.loads(line[len("data: "):]) for line in raw.split(b"\n") if line.startswith(b"data: {")]

    def answer(self, parts):
        return "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))

    # --- generateContent
    def test_generate_content_returns_one_response(self):
        status, _, resp = self.call(self.gen(), {"contents": CONTENTS})
        self.assertEqual(status, 200, resp)
        cand = resp["candidates"][0]
        self.assertEqual(cand["finishReason"], "STOP")
        self.assertEqual(cand["content"]["role"], "model")
        self.assertEqual(self.answer(cand["content"]["parts"]), "answer of basalt")
        usage = resp["usageMetadata"]
        self.assertEqual(usage["totalTokenCount"], usage["promptTokenCount"] + usage["candidatesTokenCount"])
        self.assertEqual(usage["promptTokensDetails"][0]["modality"], "TEXT")
        self.assertTrue(resp["responseId"].startswith("gen-"))
        self.assertEqual(resp["modelVersion"], MODEL)

    def test_reasoning_is_hidden_unless_asked_for(self):
        _, _, resp = self.call(self.gen(), {"contents": CONTENTS})
        self.assertEqual([p for p in resp["candidates"][0]["content"]["parts"] if p.get("thought")], [])
        _, _, resp = self.call(self.gen(), {"contents": CONTENTS, "generationConfig": {
            "thinkingConfig": {"includeThoughts": True}}})
        parts = resp["candidates"][0]["content"]["parts"]
        self.assertEqual("".join(p["text"] for p in parts if p.get("thought")), "Thinking.")
        self.assertEqual(self.answer(parts), "answer of basalt")

    def test_generation_config_is_read_under_its_gemini_names(self):
        status, _, resp = self.call(self.gen(), {"contents": CONTENTS, "generationConfig": {
            "temperature": 0.5, "topP": 0.9, "topK": 40, "stopSequences": [" of basalt"], "seed": 7,
            "presencePenalty": 0.1, "frequencyPenalty": 0.2, "maxOutputTokens": 200}})
        self.assertEqual(status, 200, resp)
        sampling = self.engine.requests[-1][1]
        self.assertEqual((sampling["temperature"], sampling["top_p"], sampling["top_k"], sampling["seed"]), (0.5, 0.9, 40, 7))
        self.assertEqual(sampling["stop"], [" of basalt"])
        self.assertIn(resp["candidates"][0]["finishReason"], ("STOP", "MAX_TOKENS"))

    def test_thinking_levels_minimal_and_xhigh_are_accepted(self):
        for level in ("MINIMAL", "XHIGH"):
            status, _, resp = self.call(self.gen(), {"contents": CONTENTS, "generationConfig": {
                "thinkingConfig": {"thinkingLevel": level}}})
            self.assertEqual(status, 200, resp)
            self.assertIn("candidates", resp)

    def test_cors_covers_v1beta_and_the_goog_key_header(self):
        self.service.cors_origins = ["https://chat.example.com"]
        try:
            status, head, _ = request(self.gen(), method="OPTIONS",
                                      headers={"Origin": "https://chat.example.com",
                                               "Access-Control-Request-Method": "POST",
                                               "Access-Control-Request-Headers": "content-type, x-goog-api-key"},
                                      port=self.port)
            self.assertEqual(status, 204)
            self.assertEqual(head.get("Access-Control-Allow-Origin"), "https://chat.example.com")
            self.assertIn("x-goog-api-key", head.get("Access-Control-Allow-Headers", "").lower())
            self.assertIn("DELETE", head.get("Access-Control-Allow-Methods", ""))
        finally:
            self.service.cors_origins = []

    def test_a_small_max_output_tokens_caps_the_answer(self):
        status, _, resp = self.call(self.gen(), {"contents": CONTENTS, "generationConfig": {"maxOutputTokens": 4}})
        self.assertEqual(status, 200)
        self.assertEqual(resp["candidates"][0]["finishReason"], "MAX_TOKENS")

    def test_a_response_schema_constrains_the_answer(self):
        schema = {"type": "OBJECT", "properties": {"name": {"type": "STRING"}}, "required": ["name"]}
        status, _, resp = self.call(self.gen(), {"contents": CONTENTS, "generationConfig": {
            "responseMimeType": "application/json", "responseSchema": schema}})
        self.assertEqual(status, 200, resp)
        grammar = self.engine.requests[-1][1]["_grammar"]
        self.assertEqual(grammar["kind"], "json_schema")
        self.assertEqual(grammar["schema"]["properties"]["name"], {"type": "string"})

    def test_tool_calls_and_tool_config(self):
        self.engine.script = self.engine.tok.encode(CALL) + self.engine.scripts[0][-1:]
        status, _, resp = self.call(self.gen(), {"contents": CONTENTS, "tools": [{"functionDeclarations": [WEATHER]}],
                                               "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}})
        self.assertEqual(status, 200, resp)
        call = resp["candidates"][0]["content"]["parts"][0]["functionCall"]
        self.assertEqual((call["name"], call["args"]), ("weather", {"city": "Paris"}))
        self.engine.script = self.engine.scripts[0]
        status, _, resp = self.call(self.gen(), {"contents": CONTENTS, "tools": [{"functionDeclarations": [WEATHER]}],
                                               "toolConfig": {"functionCallingConfig": {"mode": "NONE"}}})
        self.assertEqual(status, 200, resp)
        self.assertNotIn("functionCall", json.dumps(resp))
        self.assertIsNone(self.engine.requests[-1][1].get("_grammar"))

    def test_google_s_hosted_tools_are_left_out_with_a_warning(self):
        out = io.StringIO()
        with redirect_stdout(out):
            status, _, resp = self.call(self.gen(), {"contents": CONTENTS,
                                                     "tools": [{"googleSearch": {}}, {"codeExecution": {}}]})
        self.assertEqual(status, 200, resp)
        self.assertEqual(self.answer(resp["candidates"][0]["content"]["parts"]), "answer of basalt")
        self.assertIn("hosted tools googleSearch, codeExecution", out.getvalue())

    # --- refusals, in Google's error shape
    def assert_refused(self, status, resp, word, *words):
        self.assertEqual(resp["error"]["code"], status)
        self.assertEqual(resp["error"]["status"], word)
        for w in words:
            self.assertIn(w, resp["error"]["message"])

    def test_refusals_name_the_gemini_field(self):
        _, _, resp = self.call(self.gen(), {"contents": CONTENTS, "generationConfig": {"candidateCount": 2}})
        self.assert_refused(400, resp, "INVALID_ARGUMENT", "candidateCount")
        _, _, resp = self.call(self.gen(), {"contents": CONTENTS, "generationConfig": {"topK": -3}})
        self.assert_refused(400, resp, "INVALID_ARGUMENT", "generationConfig.topK")
        _, _, resp = self.call(self.gen(), {"contents": CONTENTS, "generationConfig": {"top_p": 0.9}})
        self.assertNotIn("error", resp)                         # not a Gemini field: left alone, the default is used
        _, _, resp = self.call(self.gen(), {"contents": CONTENTS, "generationConfig": {"responseModalities": ["IMAGE"]}})
        self.assert_refused(400, resp, "INVALID_ARGUMENT", "responseModalities")
        _, _, resp = self.call(self.gen(), {"contents": []})
        self.assert_refused(400, resp, "INVALID_ARGUMENT", "contents")
        _, _, resp = self.call(self.gen(), {"contents": [{"role": "robot", "parts": []}]})
        self.assert_refused(400, resp, "INVALID_ARGUMENT", "role")
        status, _, raw = request(self.gen(), body=b"{not json", port=self.port)
        self.assert_refused(400, json.loads(raw), "INVALID_ARGUMENT")

    def test_embeddings_live_and_unknown_actions(self):
        _, _, resp = self.call(self.gen("embedContent"), {"content": {"parts": [{"text": "hi"}]}})
        self.assert_refused(400, resp, "INVALID_ARGUMENT", "embedContent")
        _, _, resp = self.call(self.gen("connect"), {})
        self.assert_refused(400, resp, "INVALID_ARGUMENT", "Live")
        _, _, resp = self.call(self.gen("timeTravel"), {"contents": CONTENTS})
        self.assert_refused(404, resp, "NOT_FOUND")
        _, _, resp = self.call("/v1beta/models/tunedModels/basalt:generateContent".replace("models/", ""), {"contents": CONTENTS})
        self.assert_refused(404, resp, "NOT_FOUND", "tuned")
        _, _, resp = self.call("/v1beta/nothing/here", {"a": 1})
        self.assert_refused(404, resp, "NOT_FOUND", "Unknown request url")

    # --- streamGenerateContent
    def test_stream_generate_content_chunks(self):
        status, head, raw = request(self.gen("streamGenerateContent", "?alt=sse"), {"contents": CONTENTS}, port=self.port)
        self.assertEqual(status, 200)
        self.assertEqual(head["Content-Type"], "text/event-stream")
        chunks = self.chunks_of(raw)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(chunks[0]["usageMetadata"]["promptTokenCount"], chunks[-1]["usageMetadata"]["promptTokenCount"])
        self.assertNotIn("finishReason", chunks[0]["candidates"][0])
        self.assertEqual(chunks[-1]["candidates"][0]["finishReason"], "STOP")
        self.assertEqual(self.answer([p for c in chunks for p in c["candidates"][0]["content"]["parts"]]), "answer of basalt")
        self.assertNotIn(b"data: [DONE]", raw)

    def test_a_waiting_stream_sends_chunks_not_sse_comments(self):
        # Google's SDK parses every `data:` line: a keep-alive may not be an SSE comment
        from serve import service_turn
        beat = service_turn.QUEUE_BEAT_S
        service_turn.QUEUE_BEAT_S = 0.05
        self.service.fifo.acquire()
        held, result = True, {}
        try:
            def stream():
                result["r"] = request(self.gen("streamGenerateContent", "?alt=sse"), {"contents": CONTENTS}, port=self.port)
            thread = threading.Thread(target=stream)
            thread.start()
            time.sleep(0.7)
            held = False
            self.service.fifo.release()
            thread.join(timeout=60)
        finally:
            if held:
                self.service.fifo.release()
            service_turn.QUEUE_BEAT_S = beat
        status, _, raw = result["r"]
        self.assertEqual(status, 200)
        lines = [line for line in raw.split(b"\n") if line and not line.startswith(b"data: ")]
        self.assertEqual(lines, [], raw[:400])
        chunks = self.chunks_of(raw)
        self.assertTrue(any(not c["candidates"] for c in chunks))      # a heartbeat chunk while queued
        self.assertEqual(chunks[-1]["candidates"][0]["finishReason"], "STOP")

    def test_alt_sse_on_generate_content_streams_too(self):
        status, _, raw = request(self.gen("generateContent", "?alt=sse"), {"contents": CONTENTS}, port=self.port)
        self.assertEqual(status, 200)
        self.assertEqual(self.chunks_of(raw)[-1]["candidates"][0]["finishReason"], "STOP")

    def test_a_stream_without_alt_sse_is_a_json_array(self):
        status, head, raw = request("/v1/models/basalt:streamGenerateContent", {"contents": CONTENTS}, port=self.port)
        self.assertEqual(status, 200)
        self.assertEqual(head["Content-Type"], "application/json")
        chunks = json.loads(raw)
        self.assertGreater(len(chunks), 2)
        self.assertNotIn("finishReason", chunks[0]["candidates"][0])
        self.assertEqual(chunks[-1]["candidates"][0]["finishReason"], "STOP")
        self.assertEqual(self.answer([p for c in chunks for p in c["candidates"][0]["content"]["parts"]]), "answer of basalt")

    # --- tokens
    def test_count_and_compute_tokens(self):
        _, _, counted = self.call(self.gen("countTokens"), {"contents": CONTENTS})
        self.assertGreater(counted["totalTokens"], 0)
        THREE = CONTENTS + [{"role": "model", "parts": [{"text": "hello"}]}, {"role": "user", "parts": [{"text": "again"}]}]
        _, _, computed = self.call(self.gen("computeTokens"), {"contents": THREE})
        infos = computed["tokensInfo"]
        self.assertEqual([i["role"] for i in infos], ["user", "model", "user"])
        self.assertEqual(sum(len(i["tokenIds"]) for i in infos), self.call(self.gen("countTokens"), {"contents": THREE})[2]["totalTokens"])
        self.assertIn("hi", b"".join(base64.b64decode(t) for t in infos[0]["tokens"]).decode("utf-8", "replace"))

    # --- models
    def test_models_list_pages_and_one_model(self):
        _, _, body = self.call("/v1beta/models", method="GET")
        self.assertEqual(body["models"][0]["name"].startswith("models/"), True)
        self.assertNotIn("embedContent", body["models"][0]["supportedGenerationMethods"])
        self.assertIn("createCachedContent", body["models"][0]["supportedGenerationMethods"])
        self.assertEqual(body["models"][0]["inputTokenLimit"], 4096)
        _, _, body = self.call("/v1beta/models?pageSize=1", method="GET")
        self.assertNotIn("nextPageToken", body)                       # every row fits one page
        _, _, body = self.call("/v1beta/models?pageToken=5", method="GET")
        self.assert_refused(400, body, "INVALID_ARGUMENT", "pageToken")
        _, _, body = self.call("/v1beta/models/basalt", method="GET")
        self.assertEqual(body["name"], "models/basalt")
        _, _, body = self.call("/v1beta/models/basalt", method="GET", headers={"x-goog-api-key": "any"})
        self.assertEqual(body["displayName"], MODEL)
        status, head, _ = request(self.gen(), method="GET", port=self.port)
        self.assertEqual(status, 405)
        self.assertEqual(head["Allow"], "POST")
        _, _, body = self.call("/v1/models", method="GET")
        self.assertIn("data", body)                                   # OpenAI's list without a Gemini credential
        _, _, body = self.call("/v1/models", method="GET", headers={"x-goog-api-key": "any"})
        self.assertEqual(body["models"][0]["name"], "models/" + MODEL)
        _, _, body = self.call("/v1/models/basalt", method="GET", headers={"x-goog-api-key": "any"})
        self.assertEqual(body["name"], "models/" + MODEL)

    # --- the Files API
    def upload(self, data=b"meeting notes", mime="text/plain", name="notes.txt"):
        status, head, _ = request("/upload/v1beta/files", {"file": {"display_name": name, "mime_type": mime}},
                                  headers={"X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                                           "X-Goog-Upload-Header-Content-Type": mime}, port=self.port)
        self.assertEqual(status, 200)
        self.assertEqual(head["X-Goog-Upload-Status"], "active")
        url = "/" + head["X-Goog-Upload-URL"].split("/", 3)[-1]
        status, head, raw = request(url, data, "POST", headers={
            "X-Goog-Upload-Command": "upload, finalize", "X-Goog-Upload-Offset": "0",
            "Content-Type": "application/octet-stream"}, port=self.port)
        self.assertEqual(status, 200)
        self.assertEqual(head["X-Goog-Upload-Status"], "final")
        return json.loads(raw)["file"]

    def test_a_resumable_upload_feeds_a_file_data_part(self):
        file = self.upload()
        self.assertEqual((file["sizeBytes"], file["state"], file["mimeType"]), (str(len(b"meeting notes")), "ACTIVE", "text/plain"))
        self.assertTrue(file["name"].startswith("files/"))
        status, _, body = self.call("/v1beta/files", method="GET")
        self.assertEqual(body["files"][0]["name"], file["name"])
        status, _, body = self.call("/v1beta/" + file["name"], method="GET")
        self.assertEqual(body["displayName"], "notes.txt")
        status, _, raw = request("/v1beta/" + file["name"] + "?alt=media", method="GET", port=self.port)
        self.assertEqual(raw, b"meeting notes")
        plain = self.call(self.gen(), {"contents": [{"role": "user", "parts": [{"text": "read it"}]}]})[2]
        status, _, resp = self.call(self.gen(), {"contents": [{"role": "user", "parts": [
            {"fileData": {"fileUri": file["uri"]}}, {"text": "read it"}]}]})
        self.assertEqual(status, 200, resp)
        self.assertGreater(resp["usageMetadata"]["promptTokenCount"], plain["usageMetadata"]["promptTokenCount"] + 2)
        status, _, raw = request("/v1beta/" + file["name"], method="DELETE", port=self.port)
        self.assertEqual(status, 200)
        status, _, body = self.call("/v1beta/" + file["name"], method="GET")
        self.assert_refused(404, body, "NOT_FOUND")
        _, _, body = self.call(self.gen(), {"contents": [{"role": "user", "parts": [{"fileData": {"fileUri": file["uri"]}}]}]})
        self.assert_refused(400, body, "INVALID_ARGUMENT", "fileData")

    def test_a_multipart_upload(self):
        boundary = "basaltboundary"
        body = (f"--{boundary}\r\nContent-Type: application/json\r\n\r\n"
                + json.dumps({"file": {"mime_type": "text/plain", "display_name": "a.txt"}})
                + f"\r\n--{boundary}\r\nContent-Type: text/plain\r\n\r\nhello\r\n--{boundary}--\r\n").encode()
        status, _, raw = request("/upload/v1beta/files?uploadType=multipart", body, headers={
            "Content-Type": f"multipart/related; boundary={boundary}"}, port=self.port)
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)["file"]["sizeBytes"], "5")

    # --- cachedContents
    def test_a_cached_content_goes_before_the_request(self):
        status, _, cache = self.call("/v1beta/cachedContents", {
            "model": "models/basalt", "systemInstruction": {"parts": [{"text": "You are terse."}]},
            "contents": [{"role": "user", "parts": [{"text": "Remember the codeword lantern."}]},
                         {"role": "model", "parts": [{"text": "Understood."}]}], "ttl": "600s"})
        self.assertEqual(status, 200, cache)
        self.assertTrue(cache["name"].startswith("cachedContents/"))
        self.assertEqual(cache["ttl"], "600s")
        self.assertEqual(cache["usageMetadata"]["totalTokenCount"], self.call(
            self.gen("countTokens"), {"contents": [{"role": "user", "parts": [{"text": "Remember the codeword lantern."}]},
                                                   {"role": "model", "parts": [{"text": "Understood."}]}],
            "systemInstruction": {"parts": [{"text": "You are terse."}]}})[2]["totalTokens"])
        _, _, listed = self.call("/v1beta/cachedContents", method="GET")
        self.assertEqual([c["name"] for c in listed["cachedContents"]], [cache["name"]])
        plain = self.call(self.gen(), {"contents": CONTENTS})[2]["usageMetadata"]["promptTokenCount"]
        status, _, resp = self.call(self.gen(), {"contents": CONTENTS, "cachedContent": cache["name"]})
        self.assertEqual(status, 200, resp)
        self.assertGreater(resp["usageMetadata"]["promptTokenCount"], plain + 5)
        _, _, patched = self.call("/v1beta/" + cache["name"], {"ttl": "120s"}, method="PATCH")
        self.assertEqual(patched["ttl"], "120s")
        _, _, body = self.call("/v1beta/" + cache["name"], method="GET")
        self.assertEqual(body["name"], cache["name"])
        self.assertEqual(request("/v1beta/" + cache["name"], method="DELETE", port=self.port)[0], 200)
        _, _, body = self.call("/v1beta/" + cache["name"], method="GET")
        self.assert_refused(404, body, "NOT_FOUND")
        _, _, body = self.call(self.gen(), {"contents": CONTENTS, "cachedContent": cache["name"]})
        self.assert_refused(404, body, "NOT_FOUND", "Cached content")
        _, _, body = self.call("/v1beta/cachedContents", {"contents": CONTENTS})
        self.assert_refused(400, body, "INVALID_ARGUMENT", "model")


class MultiModel(unittest.TestCase):
    """Gemini shapes on a server with more than one model: an unknown model is a Gemini 404 and the path's model wins
    over the body's."""

    def setUp(self):
        tok = ByteTokenizer()
        self.qwen = Service(MockEngine(tok, "Thinking.</think>ok", max_context=4096), tok, TEMPLATE, model_name="qwen")
        self.ds = Service(MockEngine(tok, "Thinking.</think>ok", max_context=4096), tok, TEMPLATE, model_name="ds")
        self.router = Router([self.qwen, self.ds])
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        status, _, raw = request(path, body, port=self.port)
        return status, json.loads(raw)

    def test_an_unknown_model_is_a_gemini_404(self):
        status, resp = self.post("/v1beta/models/nope:generateContent", {"contents": CONTENTS})
        self.assertEqual(status, 404)
        self.assertEqual(resp["error"]["code"], 404)
        self.assertEqual(resp["error"]["status"], "NOT_FOUND")
        self.assertIn("nope", resp["error"]["message"])
        self.assertNotIn("type", resp["error"])       # not OpenAI's shape

    def test_the_path_model_wins_over_the_body_model(self):
        status, resp = self.post("/v1beta/models/qwen:generateContent", {"model": "ds", "contents": CONTENTS})
        self.assertEqual(status, 200)
        self.assertEqual(resp["modelVersion"], "qwen")


if __name__ == "__main__":
    unittest.main()
