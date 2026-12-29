"""The request monitor: capture of prompts, answers and CoT for /api-monitor."""
import json
import unittest
import urllib.error
import urllib.request

from serve.monitor import CHARS, Monitor, _dump_bounded, _truncate, clear, gather


class _Svc:
    """The minimum the monitor touches: a lock, a name, a loaded flag, live requests."""

    def __init__(self):
        import threading
        self.status_lock = threading.Lock()
        self.model = "test-model"
        self.live_reqs = {}

    def loaded(self):
        return True


def _monitor():
    return Monitor(_Svc())


class MonitorTest(unittest.TestCase):
    def test_without_a_request_it_is_transparent(self):
        mon = _monitor()                                # no begin() on this thread: nothing to record into
        self.assertEqual(list(mon.capture(iter([{"choices": [{"delta": {"content": "hi"}}]}]), "openai")),
                         [{"choices": [{"delta": {"content": "hi"}}]}])
        mon.json(200, {"ok": True})
        mon.finish()
        self.assertEqual(mon.snapshot()["requests"], [])

    def test_openai_stream_records_reasoning_and_answer(self):
        mon = _monitor()
        rec = mon.begin("/v1/chat/completions", {"model": "test-model", "stream": True, "messages": []})
        self.assertIsNotNone(rec)
        self.assertEqual(rec["state"], "queued")
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "think"}}]},
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {"usage": {"completion_tokens": 2}, "timings": {"generated": 2, "decode_ms": 40.0}},
        ]
        self.assertEqual(list(mon.capture(iter(chunks), "openai")), chunks)
        self.assertEqual(rec["reasoning"], "think")
        self.assertEqual(rec["output"], "Hello")
        self.assertEqual(rec["usage"], {"completion_tokens": 2})
        self.assertEqual(rec["timings"]["predicted_per_second"] if "predicted_per_second" in rec["timings"] else None,
                         None)  # raw timings as the engine sent them; the read side adds the rate
        self.assertEqual(rec["state"], "generating")
        self.assertIsNotNone(rec["first_token_s"])
        mon.finish()
        self.assertEqual(rec["state"], "completed")
        self.assertEqual(rec["http_status"], 200)  # SSE never goes through _json

    def test_responses_and_anthropic_shapes(self):
        mon = _monitor()
        rec = mon.begin("/v1/responses", {"model": "test-model", "input": "hi"})
        events = [
            {"type": "response.reasoning_text.delta", "delta": "r1"},
            {"type": "response.output_text.delta", "delta": "a1"},
            {"type": "response.completed", "response": {"usage": {"output_tokens": 1}}},
        ]
        list(mon.capture(iter(events), "responses"))
        self.assertEqual((rec["reasoning"], rec["output"]), ("r1", "a1"))
        self.assertEqual(rec["usage"], {"output_tokens": 1})
        mon.finish()

        mon = _monitor()
        rec = mon.begin("/v1/messages", {"model": "test-model", "messages": []})
        events = [
            ("content_block_delta", {"delta": {"type": "thinking_delta", "thinking": "tt"}}),
            ("content_block_delta", {"delta": {"type": "text_delta", "text": "tx"}}),
            ("message_delta", {"usage": {"output_tokens": 3}}),
        ]
        list(mon.capture(iter(events), "anthropic"))
        self.assertEqual((rec["reasoning"], rec["output"]), ("tt", "tx"))
        self.assertEqual(rec["usage"], {"output_tokens": 3})
        mon.finish()

    def test_timings_for_a_reply_without_a_timings_field_belong_to_this_request(self):
        mon = _monitor()
        rec = mon.begin("/v1/messages", {})
        mon.note_timings({"predicted_per_second": 25})
        mon.svc.last_timings = {"predicted_per_second": 50}
        mon.finish()
        self.assertEqual(mon.detail(rec)["timings"], {"predicted_per_second": 25})

    def test_error_without_generation_does_not_inherit_the_previous_rate(self):
        mon = _monitor()
        mon.svc.last_timings = {"predicted_per_second": 50}
        rec = mon.begin("/v1/chat/completions", {"messages": []})
        mon.json(400, {"error": {"message": "No messages provided."}})
        mon.finish()
        self.assertEqual(mon.detail(rec)["timings"], {})

    def test_json_reply_captures_body_usage_and_errors(self):
        mon = _monitor()
        rec = mon.begin("/v1/chat/completions", {"model": "test-model", "messages": []})
        list(mon.capture(iter([{"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                                "usage": {"completion_tokens": 1}}]), "openai"))
        mon.json(200, {"choices": [], "usage": {"completion_tokens": 1}})
        self.assertEqual(rec["http_status"], 200)
        self.assertEqual(rec["usage"], {"completion_tokens": 1})
        mon.finish()

        mon = _monitor()
        rec = mon.begin("/v1/chat/completions", {"model": "test-model"})
        mon.json(400, {"error": {"message": "bad request"}})
        mon.finish()
        self.assertEqual(rec["state"], "error")
        self.assertEqual(rec["error"], {"message": "bad request"})

    def test_snapshot_order_detail_and_truncation(self):
        mon = _monitor()
        first = mon.begin("/v1/chat/completions", {"model": "test-model", "messages": []})
        mon.finish()
        second = mon.begin("/v1/chat/completions", {"model": "test-model", "messages": [{"role": "user", "content": "x" * (CHARS + 10)}]})
        mon.finish()
        snap = mon.snapshot()
        self.assertEqual([r["id"] for r in snap["requests"]], [second["id"], first["id"]])
        self.assertNotIn("input", snap["requests"][0])  # the list is summaries only
        detail = mon.snapshot(second["id"])
        self.assertTrue(detail["input_truncated"])
        self.assertEqual(len(detail["input"]), CHARS)
        self.assertIsNone(mon.snapshot("deadbeef0000"))

    def test_openai_stream_assembles_tool_calls_by_index(self):
        mon = _monitor()
        rec = mon.begin("/v1/chat/completions", {"model": "test-model", "stream": True, "messages": []})
        part = lambda **kw: {"choices": [{"delta": {"tool_calls": [kw]}}]}
        list(mon.capture(iter([
            part(index=0, id="call_a", type="function", function={"name": "get_weather", "arguments": ""}),
            part(index=1, id="call_b", type="function", function={"name": "search", "arguments": '{"q":'}),
            part(index=0, function={"arguments": '{"city":'}),
            part(index=0, function={"arguments": ' "Oslo"}'}),
            part(index=1, function={"arguments": ' "x"}'}),
        ]), "openai"))
        self.assertEqual(rec["tool_calls"], [{"id": "call_a", "name": "get_weather", "arguments": '{"city": "Oslo"}'},
                                             {"id": "call_b", "name": "search", "arguments": '{"q": "x"}'}])
        mon.finish()

    def test_anthropic_stream_records_tool_use(self):
        mon = _monitor()
        rec = mon.begin("/v1/messages", {"model": "test-model", "stream": True, "messages": []})
        list(mon.capture(iter([
            ("content_block_start", {"index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {}}}),
            ("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"q": "a'}}),
            ("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": 'b"}'}}),
            ("content_block_stop", {"index": 1}),
        ]), "anthropic"))
        self.assertEqual(rec["tool_calls"], [{"id": "toolu_1", "name": "search", "arguments": '{"q": "ab"}'}])
        mon.finish()

        mon = _monitor()
        rec = mon.begin("/v1/responses", {"model": "test-model", "stream": True, "input": "hi"})
        list(mon.capture(iter([
            {"type": "response.output_item.added", "output_index": 0, "item": {"type": "function_call", "call_id": "c1", "name": "f"}},
            {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '{"a":1}'},
        ]), "responses"))
        self.assertEqual(rec["tool_calls"], [{"id": "c1", "name": "f", "arguments": '{"a":1}'}])
        mon.finish()

    def test_non_streamed_tool_call_is_read_from_the_body(self):
        mon = _monitor()
        rec = mon.begin("/v1/chat/completions", {"model": "test-model", "messages": []})
        mon.json(200, {"choices": [{"message": {"tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Oslo"}'}}]}}]})
        mon.finish()
        self.assertEqual(rec["tool_calls"], [{"id": "call_1", "name": "get_weather", "arguments": '{"city":"Oslo"}'}])

        mon = _monitor()
        rec = mon.begin("/v1/messages", {"model": "test-model", "messages": []})
        mon.json(200, {"content": [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}]})
        mon.finish()
        self.assertEqual((rec["tool_calls"][0]["id"], rec["tool_calls"][0]["name"]), ("t1", "f"))
        self.assertEqual(json.loads(rec["tool_calls"][0]["arguments"]), {"a": 1})

    def test_offered_tools_are_recorded_with_their_parameters(self):
        mon = _monitor()
        schema = {"type": "object", "required": ["city"], "properties": {
            "city": {"type": "string", "description": "Where\nto look"}, "days": {"type": "integer"}}}
        rec = mon.begin("/v1/chat/completions", {"model": "test-model", "messages": [], "tools": [
            {"type": "function", "function": {"name": "get_weather", "description": "Weather.\nSecond line.", "parameters": schema}},
            {"name": "search", "description": "x" * 1000, "input_schema": {"type": "object", "properties": {}}}]})
        mon.finish()
        weather, search = rec["tools"]
        self.assertEqual(weather["name"], "get_weather")
        self.assertEqual(weather["description"], "Weather. Second line.")
        self.assertEqual(weather["params"], [
            {"name": "city", "type": "string", "required": True, "description": "Where to look"},
            {"name": "days", "type": "integer", "required": False, "description": ""}])
        self.assertLess(len(search["description"]), 300)
        self.assertNotIn("tools", mon.snapshot()["requests"][0])
        self.assertEqual(len(mon.snapshot(rec["id"])["tools"]), 2)

    def test_gather_merges_every_model_newest_first(self):
        a, b = _monitor(), _monitor()
        a.svc.model, b.svc.model = "alpha", "beta"
        one = a.begin("/v1/chat/completions", {"messages": []})
        a.finish()
        two = b.begin("/v1/messages", {"messages": []})
        b.finish()
        one["started_at"], two["started_at"] = 1.0, 2.0
        a.svc.monitor, b.svc.monitor = a, b
        got = gather([a.svc, b.svc])
        self.assertNotIn("enabled", got)
        self.assertEqual([(r["model"], r["id"]) for r in got["requests"]], [("beta", two["id"]), ("alpha", one["id"])])
        self.assertEqual(gather([a.svc, b.svc], two["id"])["id"], two["id"])
        self.assertIsNone(gather([a.svc, b.svc], "deadbeef0000"))

    def test_clear_drops_finished_keeps_running_until_they_finish(self):
        a, b = _monitor(), _monitor()
        a.svc.monitor, b.svc.monitor = a, b
        done = a.begin("/v1/chat/completions", {"messages": []})
        a.finish()
        running = b.begin("/v1/chat/completions", {"stream": True, "messages": []})
        self.assertEqual(clear([a.svc, b.svc]), {"remaining": 1})
        self.assertEqual(a.snapshot()["requests"], [])
        self.assertEqual([r["id"] for r in b.snapshot()["requests"]], [running["id"]])
        list(b.capture(iter([{"choices": [{"delta": {"content": "still recorded"}}]}]), "openai"))
        self.assertEqual(running["output"], "still recorded")
        b.finish()
        self.assertEqual(b.snapshot()["requests"], [])
        self.assertNotIn(done["id"], [r["id"] for r in a.snapshot()["requests"]])

    def test_an_unauthenticated_get_is_answered_once(self):
        """One HTTP/1.0 request gets one reply; a second 401 on the same connection confuses clients."""
        import socket
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tok = ByteTokenizer()
        root = Path(__file__).resolve().parents[2]
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        svc.api_key = "k3y"
        svc.monitor.begin("/v1/chat/completions", {"messages": []})
        svc.monitor.finish()
        httpd = serve(svc, port=0)
        try:
            sock = socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=10)
            try:
                sock.sendall(b"GET /api/monitor HTTP/1.0\r\n\r\n")
                resp = b""
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    resp += chunk
            finally:
                sock.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertEqual(resp.count(b"HTTP/1."), 1, resp)   # the bug sent a second 401 after the first
        self.assertIn(b"401", resp)

    def test_http_detail_escapes_lone_surrogates_and_keeps_the_record(self):
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        tok = ByteTokenizer()
        root = Path(__file__).resolve().parents[2]
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        request = {"model": "basalt", "messages": [
            {"role": "user", "content": "high \ud83d, low \udfff, intact café 🚀, literal \\ud83d"}
        ]}
        record = svc.monitor.begin("/v1/chat/completions", request)
        svc.monitor.finish()
        httpd = serve(svc, port=0)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/api/monitor?id={record['id']}"
        try:
            with urllib.request.urlopen(url, timeout=10) as response:
                body = response.read()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers.get_content_type(), "application/json")
                self.assertEqual(int(response.headers["Content-Length"]), len(body))
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertIn(b"high \\ud83d,", body)
        self.assertIn(b"low \\udfff,", body)
        self.assertIn("café 🚀".encode("utf-8"), body)
        detail = json.loads(body.decode("utf-8"))
        self.assertEqual(detail["input"], record["input"])
        self.assertEqual(json.loads(detail["input"]), request)

    def test_clear_endpoint_needs_the_key(self):
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tok = ByteTokenizer()
        root = Path(__file__).resolve().parents[2]
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        svc.api_key = "k3y"
        svc.monitor.begin("/v1/chat/completions", {"messages": []})
        svc.monitor.finish()
        httpd = serve(svc, port=0)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/api/monitor/clear"
        try:
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(urllib.request.Request(url, data=b"{}", method="POST"), timeout=10)
            self.assertEqual(e.exception.code, 401)
            e.exception.close()
            self.assertEqual(len(svc.monitor.snapshot()["requests"]), 1)
            req = urllib.request.Request(url, data=b"{}", method="POST",
                                         headers={"Authorization": "Bearer k3y", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(json.loads(r.read()), {"remaining": 0})
            self.assertEqual(svc.monitor.snapshot()["requests"], [])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_a_refusal_with_a_body_keeps_its_answer(self):
        # A refusal answered without reading the request's body leaves unread bytes in the receive buffer;
        # a connection closed that way is reset on Windows and the client can lose the answer (the flake
        # behind the tests above). Every refusal must arrive.
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tok = ByteTokenizer()
        root = Path(__file__).resolve().parents[2]
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        svc.api_key = "k3y"
        httpd = serve(svc, port=0)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/api/monitor/clear"
        try:
            for headers, want in (({"Content-Type": "application/json"}, 401),
                                  ({"Content-Type": "text/plain"}, 401),
                                  ({"Content-Type": "text/plain", "Authorization": "Bearer k3y"}, 415),
                                  ({"Content-Type": "application/json", "Authorization": "Bearer k3y",
                                    "Origin": "http://evil.example.com"}, 403)):
                for _ in range(25):
                    req = urllib.request.Request(url, data=b"{}", method="POST", headers=headers)
                    with self.assertRaises(urllib.error.HTTPError) as e:
                        urllib.request.urlopen(req, timeout=10)
                    self.assertEqual(e.exception.code, want, headers)
                    e.exception.read()
                    e.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_stream_truncation_boundaries_output_and_reasoning(self):
        from unittest.mock import patch

        # Exhaustive boundary checks (CHARS - 1, CHARS, CHARS + 1) across ASCII, CJK, and emoji
        for limit in (32, CHARS):
            with patch("serve.monitor.CHARS", limit):
                for unit in ("a", "汉", "😀"):
                    for field, key in (("output", "content"), ("reasoning", "reasoning_content")):
                        # Build chunks that land on limit - 1, then +1 to limit, then empty, then +1 over limit
                        mon = _monitor()
                        rec = mon.begin("/v1/chat/completions", {"model": "test-model", "stream": True, "messages": []})
                        step = 7 if limit == 32 else 4093
                        base_len = limit - 1
                        chunks = [unit * step] * (base_len // step)
                        if base_len % step:
                            chunks.append(unit * (base_len % step))
                        for chunk in chunks:
                            mon._eat(rec, "openai", {"choices": [{"delta": {key: chunk}}]})

                        d_under = mon.snapshot(rec["id"])
                        self.assertEqual(d_under[field], unit * (limit - 1))
                        self.assertFalse(d_under[field + "_truncated"])

                        mon._eat(rec, "openai", {"choices": [{"delta": {key: unit}}]})
                        d_exact = mon.snapshot(rec["id"])
                        self.assertEqual(d_exact[field], unit * limit)
                        self.assertFalse(d_exact[field + "_truncated"])

                        # Empty delta at exact limit must not mark truncated
                        mon._eat(rec, "openai", {"choices": [{"delta": {key: ""}}]})
                        self.assertFalse(mon.snapshot(rec["id"])[field + "_truncated"])

                        # One more character tips over the limit and stops appending
                        mon._eat(rec, "openai", {"choices": [{"delta": {key: unit}}]})
                        mon._eat(rec, "openai", {"choices": [{"delta": {key: unit * 5}}]})
                        d_over = mon.snapshot(rec["id"])
                        self.assertEqual(d_over[field], unit * limit)
                        self.assertTrue(d_over[field + "_truncated"])

                        mon.finish()
                        self.assertIsNone(rec["_bufs"])
                        self.assertEqual(rec[field], unit * limit)
                        self.assertTrue(rec[field + "_truncated"])
                        d_final = mon.snapshot(rec["id"])
                        s_final = mon.snapshot()["requests"][0]
                        self.assertFalse(any(k.startswith("_") for k in d_final))
                        self.assertFalse(any(k.startswith("_") for k in s_final))
                        self.assertEqual(d_final[field], unit * limit)
                        self.assertTrue(d_final[field + "_truncated"])

        # Multi-character chunk straddling the exact boundary
        with patch("serve.monitor.CHARS", 10):
            mon = _monitor()
            rec = mon.begin("/v1/chat/completions", {"model": "test-model", "stream": True, "messages": []})
            list(mon.capture(iter([
                {"choices": [{"delta": {"content": "你好世界你好世界", "reasoning_content": "😀🚀🔥✨😀🚀🔥✨"}}]},
                {"choices": [{"delta": {"content": "甲乙丙丁", "reasoning_content": "🎉🎊🎈🎁"}}]},
                {"choices": [{"delta": {"content": "戊己", "reasoning_content": "🌟"}}]},
            ]), "openai"))
            self.assertEqual(rec["output"], "你好世界你好世界甲乙")
            self.assertTrue(rec["output_truncated"])
            self.assertEqual(rec["reasoning"], "😀🚀🔥✨😀🚀🔥✨🎉🎊")
            self.assertTrue(rec["reasoning_truncated"])
            mon.finish()

    def test_tool_call_arguments_truncation_incremental_and_whole(self):
        from unittest.mock import patch

        with patch("serve.monitor.CHARS", 16):
            for unit in ("x", "中", "🚀"):
                # Incremental streaming across CHARS - 1, CHARS, CHARS + 1
                mon = _monitor()
                rec = mon.begin("/v1/chat/completions", {"model": "test-model", "stream": True, "messages": []})
                part = lambda args, **kw: {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, **kw, "function": {"arguments": args, **({"name": "fn"} if "id" in kw else {})}}
                ]}}]}
                mon._eat(rec, "openai", part(unit * 10, id="c0"))
                mon._eat(rec, "openai", part(unit * 5))
                d1 = mon.snapshot(rec["id"])
                self.assertEqual(d1["tool_calls"], [{"id": "c0", "name": "fn", "arguments": unit * 15}])
                self.assertFalse(d1["tool_calls_truncated"])

                mon._eat(rec, "openai", part(unit))
                d2 = mon.snapshot(rec["id"])
                self.assertEqual(d2["tool_calls"], [{"id": "c0", "name": "fn", "arguments": unit * 16}])
                self.assertFalse(d2["tool_calls_truncated"])

                # Empty fragment at exact CHARS must not set truncated
                mon._eat(rec, "openai", part(""))
                self.assertFalse(mon.snapshot(rec["id"])["tool_calls_truncated"])

                # Exceeding CHARS caps arguments and sets truncated
                mon._eat(rec, "openai", part(unit * 3))
                d3 = mon.snapshot(rec["id"])
                self.assertEqual(d3["tool_calls"], [{"id": "c0", "name": "fn", "arguments": unit * 16}])
                self.assertTrue(d3["tool_calls_truncated"])
                mon.finish()
                self.assertEqual(rec["tool_calls"], [{"id": "c0", "name": "fn", "arguments": unit * 16}])

            # whole=True via Responses output_item.done at CHARS - 1, CHARS, CHARS + 1
            for count, expected_cut in ((15, False), (16, False), (17, True)):
                mon = _monitor()
                rec = mon.begin("/v1/responses", {"model": "test-model", "stream": True, "input": "hi"})
                payload = "你" * count
                list(mon.capture(iter([
                    {"type": "response.output_item.added", "output_index": 0,
                     "item": {"type": "function_call", "call_id": "fc1", "name": "run"}},
                    {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": "ab"},
                    {"type": "response.output_item.done", "output_index": 0,
                     "item": {"type": "function_call", "call_id": "fc1", "name": "run", "arguments": payload}},
                ]), "responses"))
                self.assertEqual(rec["tool_calls"], [{"id": "fc1", "name": "run", "arguments": payload[:16]}])
                self.assertEqual(rec["tool_calls_truncated"], expected_cut)
                mon.finish()

            # whole=True shorter replacement preserves earlier truncation flag and resets buffer length
            mon = _monitor()
            rec = mon.begin("/v1/responses", {"model": "test-model", "stream": True, "input": "hi"})
            mon._eat(rec, "responses", {"type": "response.output_item.added", "output_index": 0,
                                        "item": {"type": "function_call", "call_id": "fc2", "name": "run"}})
            mon._eat(rec, "responses", {"type": "response.function_call_arguments.delta", "output_index": 0,
                                        "delta": "😀" * 20})
            self.assertTrue(mon.snapshot(rec["id"])["tool_calls_truncated"])
            mon._eat(rec, "responses", {"type": "response.output_item.done", "output_index": 0,
                                        "item": {"type": "function_call", "call_id": "fc2", "name": "run",
                                                 "arguments": "ok"}})
            d_done = mon.snapshot(rec["id"])
            self.assertEqual(d_done["tool_calls"], [{"id": "fc2", "name": "run", "arguments": "ok"}])
            self.assertTrue(d_done["tool_calls_truncated"])
            mon._eat(rec, "responses", {"type": "response.function_call_arguments.delta", "output_index": 0,
                                        "delta": "!"})
            self.assertEqual(mon.snapshot(rec["id"])["tool_calls"][0]["arguments"], "ok!")
            mon.finish()

    def test_detail_and_summary_return_detached_copies(self):
        mon = _monitor()
        rec = mon.begin("/v1/chat/completions", {"model": "test-model", "stream": True, "messages": []})
        mon._eat(rec, "openai", {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "search", "arguments": '{"q": "a'}}
        ]}}], "usage": {"completion_tokens": 1}, "timings": {"generated": 1, "decode_ms": 50.0}})

        before_detail = mon.snapshot(rec["id"])
        before_summary = mon.snapshot()["requests"][0]
        self.assertEqual(before_detail["tool_calls"], [{"id": "call_1", "name": "search", "arguments": '{"q": "a'}])

        # Subsequent _call() updates slot 0 and adds slot 1
        mon._eat(rec, "openai", {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": 'b"}'}},
            {"index": 1, "id": "call_2", "type": "function", "function": {"name": "fetch", "arguments": "{}"}},
        ]}}]})

        # Previously returned detail must be completely unchanged
        self.assertEqual(before_detail["tool_calls"], [{"id": "call_1", "name": "search", "arguments": '{"q": "a'}])

        # Mutating returned snapshots must not leak back into the monitor's stored record
        before_detail["tool_calls"][0]["arguments"] = "mutated"
        before_detail["tool_calls"].append({"id": "fake", "name": "fake", "arguments": ""})
        before_detail["usage"]["completion_tokens"] = 999
        before_detail["timings"]["generated"] = 999
        before_summary["usage"]["completion_tokens"] = 888
        before_summary["timings"]["generated"] = 888

        after_detail = mon.snapshot(rec["id"])
        self.assertEqual(after_detail["tool_calls"], [
            {"id": "call_1", "name": "search", "arguments": '{"q": "ab"}'},
            {"id": "call_2", "name": "fetch", "arguments": "{}"},
        ])
        self.assertEqual(after_detail["usage"], {"completion_tokens": 1})
        self.assertEqual(after_detail["timings"]["generated"], 1)
        mon.finish()

    def test_concurrent_snapshot_clear_eat_and_call_are_thread_safe(self):
        import sys
        import threading

        mon = _monitor()
        stop = threading.Event()
        errors: list[BaseException] = []
        active_ids: list[str] = []
        ids_lock = threading.Lock()
        prev_interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-5)
        try:
            def producer(worker_idx: int) -> None:
                try:
                    for i in range(40):
                        rec = mon.begin("/v1/chat/completions",
                                        {"model": "test-model", "stream": True,
                                         "messages": [{"role": "user", "content": f"w{worker_idx}-{i}"}]})
                        with ids_lock:
                            active_ids.append(rec["id"])
                            if len(active_ids) > 16:
                                del active_ids[:-16]
                        for step in range(25):
                            mon._eat(rec, "openai", {"choices": [{"delta": {
                                "reasoning_content": "思",
                                "content": f"t{step} ",
                                "tool_calls": [
                                    {"index": 0, "id": f"c_{worker_idx}_{i}", "type": "function",
                                     "function": {"name": "calc", "arguments": f"{step},"}},
                                ],
                            }}]})
                        with mon.lock:
                            mon._call(rec, 1, f"w_{worker_idx}_{i}", "done", '{"ok":true}', whole=True)
                        mon.finish()
                except BaseException as exc:
                    errors.append(exc)

            def reader() -> None:
                try:
                    while not stop.is_set():
                        snap = mon.snapshot()
                        encoded = json.dumps(snap, ensure_ascii=False)
                        self.assertIn("requests", encoded)
                        for item in snap["requests"]:
                            self.assertFalse(any(k.startswith("_") for k in item))
                        with ids_lock:
                            ids = list(active_ids)
                        for rid in ids[-4:]:
                            det = mon.snapshot(rid)
                            if det is not None:
                                json.dumps(det, ensure_ascii=False)
                                self.assertFalse(any(k.startswith("_") for k in det))
                                for call in det["tool_calls"]:
                                    self.assertEqual(set(call.keys()), {"id", "name", "arguments"})
                except BaseException as exc:
                    errors.append(exc)

            def clearer() -> None:
                try:
                    while not stop.is_set():
                        mon.clear()
                except BaseException as exc:
                    errors.append(exc)

            producers = [threading.Thread(target=producer, args=(i,)) for i in range(3)]
            readers = [threading.Thread(target=reader) for _ in range(2)]
            cleaner = threading.Thread(target=clearer)
            for t in (*readers, cleaner, *producers):
                t.start()
            for t in producers:
                t.join(timeout=30)
            stop.set()
            for t in (*readers, cleaner):
                t.join(timeout=10)
        finally:
            sys.setswitchinterval(prev_interval)
        self.assertEqual(errors, [])

    def test_dump_bounded_matches_full_json_dumps_and_truncate(self):
        from unittest.mock import patch

        def full(obj, indent=2):
            return _truncate(json.dumps(obj, ensure_ascii=False, indent=indent))

        # Under cap, exact cap, and over cap (for bare JSON strings, quotes add 2 chars).
        cases = [
            {},
            [],
            "",
            {"k": "a" * (CHARS - 16)},
            "a" * (CHARS - 3),
            "a" * (CHARS - 2),
            "a" * (CHARS - 1),
            "a" * CHARS,
            "a" * (CHARS + 1),
            # Unicode / non-ASCII / control chars / escapes / lone surrogates.
            {"msg": "café 🚀 汉 \ud83d \udfff \\ \" \n \x00 \x1f" * 5000},
            {"msg": "汉" * (CHARS // 2)},
            # Multi-MiB single base64-like string and chunked list payload.
            {"model": "m", "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "QUJD" * (768 * 1024)}}
            ]}]},
            {"chunks": ["QUJD" * 4096 for _ in range(256)]},
            # Oversized keys (including prefix colliding with an earlier key), empty containers, tuples, non-str keys.
            {"abc": 1, "abc" + "x" * (CHARS + 10): "val"},
            {"empty_lists": [[] for _ in range(CHARS + 50)]},
            {"empty_dicts": [{} for _ in range(CHARS + 50)]},
            {"t": (1, 2, "x" * (CHARS + 10), 3)},
            {1: "int", True: "bool", None: "none", "nan": float("nan"), "inf": float("inf")},
        ]
        for idx, obj in enumerate(cases):
            for indent in (2, None):
                with self.subTest(case=idx, indent=indent):
                    self.assertEqual(_dump_bounded(obj, indent=indent), full(obj, indent=indent))

        # Small-limit boundary sweep across nested structures, including [[1], [2]].
        tiny_cases = ({"a": "bc", "d": "ef"}, [[1], [2]], [[], [1]], {"abc": 1, "abcdef": 2}, {"": "x"}, [{"a": "b"}])
        for limit in range(7):
            with patch("serve.monitor.CHARS", limit):
                for obj in tiny_cases:
                    for indent in (2, None):
                        with self.subTest(limit=limit, obj=obj, indent=indent):
                            want = json.dumps(obj, ensure_ascii=False, indent=indent)
                            self.assertEqual(_dump_bounded(obj, indent=indent), (want[:limit], len(want) > limit))

        # Does not mutate caller payload, and preserves circular-reference fallback in begin().
        req = {"model": "test-model", "messages": [{"role": "user", "content": "x" * (CHARS + 50)}]}
        original_len = len(req["messages"][0]["content"])
        mon = _monitor()
        rec = mon.begin("/v1/chat/completions", req)
        self.assertEqual(len(req["messages"][0]["content"]), original_len)
        self.assertEqual((rec["input"], rec["input_truncated"]), full(req, indent=2))
        mon.finish()

        cyc = {"model": "test-model"}
        cyc["self"] = cyc
        with self.assertRaises(ValueError):
            _dump_bounded(cyc)
        rec_cyc = mon.begin("/v1/chat/completions", cyc)
        self.assertEqual((rec_cyc["input"], rec_cyc["input_truncated"]), _truncate(repr(cyc)))
        mon.finish()

        # Monitor.json() uses compact bounded dump by default and skips dumping when `encoded` is supplied.
        reply = {"id": "r1", "content": "y" * (CHARS + 50), "usage": {"completion_tokens": 3}}
        rec2 = mon.begin("/v1/chat/completions", {"model": "test-model"})
        mon.json(200, reply)
        self.assertEqual((rec2["response"], rec2["response_truncated"]), full(reply, indent=None))
        self.assertEqual(rec2["usage"], {"completion_tokens": 3})
        mon.finish()

        rec3 = mon.begin("/v1/chat/completions", {"model": "test-model"})
        pre = json.dumps(reply, ensure_ascii=False)
        with patch("serve.monitor._dump_bounded", side_effect=AssertionError("should not re-serialize")):
            mon.json(200, reply, encoded=pre)
        self.assertEqual((rec3["response"], rec3["response_truncated"]), _truncate(pre))
        mon.finish()

    def test_handler_json_serializes_once_and_preserves_lone_surrogates(self):
        import io
        from pathlib import Path
        from unittest.mock import patch

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import make_handler
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        tok = ByteTokenizer()
        root = Path(__file__).resolve().parents[2]
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        cls = make_handler(svc)

        class FakeHandler:
            sse_open = False

            def __init__(self):
                self.svc = svc
                self.status = None
                self.headers = {}
                self.wfile = io.BytesIO()

            def send_response(self, code):
                self.status = code

            def send_header(self, k, v):
                self.headers[k] = v

            def _cors(self):
                pass

            def end_headers(self):
                pass

        rec = svc.monitor.begin("/v1/chat/completions", {"model": "basalt"})
        try:
            payload = {"id": "x", "text": "high \ud83d, café 🚀"}
            raw_expected = json.dumps(payload, ensure_ascii=False, allow_nan=False)
            h = FakeHandler()
            with patch("serve.handler.json.dumps", wraps=json.dumps) as spy_dumps, \
                 patch("serve.monitor._dump_bounded", side_effect=AssertionError("should not re-serialize")):
                cls._json(h, 200, payload)
            self.assertEqual(spy_dumps.call_count, 1)
            self.assertEqual(h.status, 200)
            self.assertEqual(h.wfile.getvalue(), raw_expected.encode("utf-8", errors="backslashreplace"))
            self.assertEqual(rec["response"], raw_expected)
            self.assertFalse(rec["response_truncated"])
        finally:
            svc.monitor.finish()

        # allow_nan=False failure still records the reply via monitor.json before re-raising.
        rec_nan = svc.monitor.begin("/v1/chat/completions", {"model": "basalt"})
        try:
            with self.assertRaises(ValueError):
                cls._json(FakeHandler(), 200, {"bad": float("nan")})
            self.assertEqual(rec_nan["response"], '{"bad": NaN}')
        finally:
            svc.monitor.finish()


class StreamedOutcome(unittest.TestCase):
    """How the request list shows a streamed request that failed, finished or lost its client, on each API."""
    BODIES = {"/v1/chat/completions": {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"},
              "/v1/messages": {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
              "/v1/responses": {"input": "hi"}}

    @classmethod
    def setUpClass(cls):
        import threading
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        class Engine(MockEngine):
            error = None                                # raised after the first tokens
            hold = False                                # wait for the client to leave after them
            sent = threading.Event()                    # they are on their way to the client

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                yield from self.tok.encode("</think>\n\npartial")
                self.sent.set()
                if self.hold:
                    self.left = cancel.wait(20)
                if self.error is not None:
                    raise self.error

        tok = ByteTokenizer()
        cls.engine = Engine(tok, "", max_context=4096)
        root = Path(__file__).resolve().parents[2]
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def ask(self, path, error=None, hold=False):
        """(the stream's text, the finished record); with `hold` the client leaves in the middle."""
        import time
        self.engine.sent.clear()
        self.engine.error, self.engine.hold, self.engine.left = error, hold, False
        self.svc.monitor.clear()
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                     json.dumps({"model": "basalt", "stream": True, **self.BODIES[path]}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.assertEqual(r.status, 200)
            text = "" if hold else r.read().decode()
            self.assertTrue(self.engine.sent.wait(20))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:              # the record closes just after the reply's last byte
            rows = self.svc.monitor.snapshot()["requests"]
            if rows and rows[0]["finished_at"] is not None:
                return text, self.svc.monitor.snapshot(rows[0]["id"])
            time.sleep(0.01)
        self.fail("the request did not finish")

    def test_a_stream_that_fails_is_an_error(self):
        from serve.engine.errors import EngineDied, EngineError
        endings = {
            "/v1/chat/completions": 'data: {"error": {"type": "server_error", "message": "%s"}}\n\ndata: [DONE]\n\n',
            "/v1/messages": 'event: error\ndata: {"type": "error", "error": {"type": "api_error", "message": "%s"}}\n\n'}
        for error, status, message in (
                (EngineDied("the engine ended"), 503, "the engine ended; the next request restarts it"),
                (EngineError("a device wait timed out"), 500, "a device wait timed out")):
            for path in self.BODIES:
                with self.subTest(path=path, status=status):
                    text, rec = self.ask(path, error)
                    if path in endings:
                        self.assertTrue(text.endswith("\n\n" + endings[path] % message), text[-400:])
                    else:
                        name, _, data = text.rstrip("\n").rpartition("\n\n")[2].partition("\ndata: ")
                        self.assertEqual(name, "event: response.failed")
                        self.assertNotIn("event: error", text)
                        self.assertEqual(json.loads(data)["response"]["error"], {"code": "server_error", "message": message})
                    self.assertEqual((rec["state"], rec["http_status"], rec["error"]), ("error", status, {"message": message}))
                    self.assertIn("partial", rec["output"])      # the text sent before the failure stays
                    self.assertIn(message, rec["response"])

    def test_a_stream_that_finishes_is_completed(self):
        for path in self.BODIES:
            with self.subTest(path=path):
                _, rec = self.ask(path)
                self.assertIn("partial", rec["output"])
                self.assertEqual((rec["state"], rec["http_status"], rec["error"]), ("completed", 200, None))

    def test_a_client_that_leaves_is_no_error(self):
        for path in self.BODIES:
            with self.subTest(path=path):
                _, rec = self.ask(path, hold=True)
                self.assertTrue(self.engine.left)
                self.assertEqual((rec["state"], rec["http_status"], rec["error"]), ("completed", 200, None))


class StreamedOutcome(unittest.TestCase):
    """How the request list shows a streamed request that failed, finished or lost its client, on each API."""
    BODIES = {"/v1/chat/completions": {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"},
              "/v1/messages": {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
              "/v1/responses": {"input": "hi"}}

    @classmethod
    def setUpClass(cls):
        import threading
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        class Engine(MockEngine):
            error = None                                # raised after the first tokens
            hold = False                                # wait for the client to leave after them
            sent = threading.Event()                    # they are on their way to the client

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                yield from self.tok.encode("</think>\n\npartial")
                self.sent.set()
                if self.hold:
                    self.left = cancel.wait(20)
                if self.error is not None:
                    raise self.error

        tok = ByteTokenizer()
        cls.engine = Engine(tok, "", max_context=4096)
        root = Path(__file__).resolve().parents[2]
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def ask(self, path, error=None, hold=False):
        """(the stream's text, the finished record); with `hold` the client leaves in the middle."""
        import time
        self.engine.sent.clear()
        self.engine.error, self.engine.hold, self.engine.left = error, hold, False
        self.svc.monitor.clear()
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                     json.dumps({"model": "basalt", "stream": True, **self.BODIES[path]}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.assertEqual(r.status, 200)
            text = "" if hold else r.read().decode()
            self.assertTrue(self.engine.sent.wait(20))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:              # the record closes just after the reply's last byte
            rows = self.svc.monitor.snapshot()["requests"]
            if rows and rows[0]["finished_at"] is not None:
                return text, self.svc.monitor.snapshot(rows[0]["id"])
            time.sleep(0.01)
        self.fail("the request did not finish")

    def test_a_stream_that_fails_is_an_error(self):
        from serve.engine.errors import EngineDied, EngineError
        endings = {
            "/v1/chat/completions": 'data: {"error": {"type": "server_error", "message": "%s"}}\n\ndata: [DONE]\n\n',
            "/v1/messages": 'event: error\ndata: {"type": "error", "error": {"type": "api_error", "message": "%s"}}\n\n'}
        for error, status, message in (
                (EngineDied("the engine ended"), 503, "the engine ended; the next request restarts it"),
                (EngineError("a device wait timed out"), 500, "a device wait timed out")):
            for path in self.BODIES:
                with self.subTest(path=path, status=status):
                    text, rec = self.ask(path, error)
                    if path in endings:
                        self.assertTrue(text.endswith("\n\n" + endings[path] % message), text[-400:])
                    else:
                        name, _, data = text.rstrip("\n").rpartition("\n\n")[2].partition("\ndata: ")
                        self.assertEqual(name, "event: response.failed")
                        self.assertNotIn("event: error", text)
                        self.assertEqual(json.loads(data)["response"]["error"], {"code": "server_error", "message": message})
                    self.assertEqual((rec["state"], rec["http_status"], rec["error"]), ("error", status, {"message": message}))
                    self.assertIn("partial", rec["output"])      # the text sent before the failure stays
                    self.assertIn(message, rec["response"])

    def test_a_stream_that_finishes_is_completed(self):
        for path in self.BODIES:
            with self.subTest(path=path):
                _, rec = self.ask(path)
                self.assertIn("partial", rec["output"])
                self.assertEqual((rec["state"], rec["http_status"], rec["error"]), ("completed", 200, None))

    def test_a_client_that_leaves_is_no_error(self):
        for path in self.BODIES:
            with self.subTest(path=path):
                _, rec = self.ask(path, hold=True)
                self.assertTrue(self.engine.left)
                self.assertEqual((rec["state"], rec["http_status"], rec["error"]), ("completed", 200, None))


if __name__ == "__main__":
    unittest.main()
