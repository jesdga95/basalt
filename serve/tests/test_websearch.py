"""The web_search server tool on /v1/messages: the DeepSeek Search API runs between the model's passes, and the
turn answers with Anthropic's server_tool_use and web_search_tool_result blocks. The scripted engine calls the
search tool; a local HTTP server stands in for api.deepseek.com."""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api import websearch                                    # noqa: E402
from serve.engine.mock import MockEngine                           # noqa: E402
from serve.frontend import ChatTemplate, anthropic_to_messages     # noqa: E402
from serve.handler import serve                                    # noqa: E402
from serve.service import Service                                  # noqa: E402
from serve.util.text import IM_END, ByteTokenizer                  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")


def tag(name: str) -> str:
    """A closing markup tag, built so the strings below stay readable."""
    return "</" + name + ">"


FORCED = "<tool_call>\n<function=web_search>\n"
PARAMS = "<parameter=query>\nbasalt release\n" + tag("parameter") + "\n" + tag("function") + "\n" + tag("tool_call")
CALL = FORCED + PARAMS
ANSWER = "Basalt 0.7.2 ships in 2026."

RESULTS = [{"rerank_score": 2.4, "title": "Basalt 0.7.2 released", "url": "https://example.com/basalt-072",
            "snippet": "Basalt 0.7.2 is out.", "summary": "Basalt 0.7.2 ships in 2026 with NVFP4 support.",
            "content": "", "site_name": "Example News", "site_icon": None,
            "date": "2026-06-01T00:00:00+00:00", "authority": 3}]


class SearchEngine(MockEngine):
    """Calls the search tool `calls` times (completing a forced opening when the prompt ends with one), then
    answers from the tool responses it has."""

    def __init__(self, tok, calls=1, params=None):
        super().__init__(tok, "x", max_context=32768)
        self.prompts = []
        self.calls = calls
        self.params = PARAMS if params is None else params

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.prompts.append(list(ids))
        prompt = self.tok.decode(ids)
        if prompt.endswith(FORCED):
            text = self.params
        elif prompt.count("<tool_response>") < self.calls:
            text = FORCED + self.params
        else:
            text = ANSWER
        for t in (self.tok.encode(text) + self.tok.encode(IM_END, parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class ClientToolEngine(SearchEngine):
    """The client's own tool, called as any tool: its call stays a tool_use block."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.prompts.append(list(ids))
        text = "<tool_call>\n<function=WebSearch>\n<parameter=query>\nbasalt release\n" \
            + tag("parameter") + "\n" + tag("function") + "\n" + tag("tool_call")
        for t in (self.tok.encode(text) + self.tok.encode(IM_END, parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class SearchHandler(BaseHTTPRequestHandler):
    status = 200
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        type(self).seen.append((self.headers.get("Authorization"), body))
        if type(self).status != 200:
            self.send_response(type(self).status)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")
            return
        payload = json.dumps({"results": RESULTS}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class Parsing(unittest.TestCase):
    def test_search_tool_of(self):
        self.assertIsNone(websearch.search_tool_of({"tools": []}))
        self.assertIsNone(websearch.search_tool_of({}))
        self.assertIsNone(websearch.search_tool_of({"tools": "no"}))
        self.assertIsNone(websearch.search_tool_of({"tools": [{"type": "custom_1", "name": "x"}]}))
        got = websearch.search_tool_of({"tools": [
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 8,
             "allowed_domains": ["example.com"], "mode": "extended", "search_profile": {}}]})
        self.assertEqual(got, {"name": "web_search", "max_uses": 8, "allowed": ["example.com"], "blocked": []})
        self.assertEqual(websearch.search_tool_of({"tools": [{"type": "web_search_20260318"}]}),
                         {"name": "web_search", "max_uses": None, "allowed": [], "blocked": []})

    def test_search_tool_of_refusals(self):
        both = {"tools": [{"type": "web_search_20250305", "allowed_domains": ["a.com"], "blocked_domains": ["b.com"]}]}
        with self.assertRaisesRegex(ValueError, "allowed_domains and blocked_domains"):
            websearch.search_tool_of(both)
        for tool in ({"type": "web_search_20250305", "max_uses": 0},
                     {"type": "web_search_20250305", "max_uses": "8"},
                     {"type": "web_search_20250305", "max_uses": True},
                     {"type": "web_search_20250305", "allowed_domains": "a.com"},
                     {"type": "web_search_20250305", "blocked_domains": [3]}):
            with self.subTest(tool=tool), self.assertRaises(ValueError):
                websearch.search_tool_of({"tools": [tool]})

    def test_query_operators(self):
        search = {"allowed": ["a.com", "b.com"], "blocked": ["c.com"]}
        self.assertEqual(websearch.search_query("  fresh news  ", search),
                         "fresh news site:a.com OR site:b.com -site:c.com")
        self.assertEqual(websearch.search_query("q", {"allowed": [], "blocked": []}), "q")

    def test_blocks_and_text(self):
        block = websearch.result_block("srvtoolu_x", RESULTS)
        self.assertEqual(block["type"], "web_search_tool_result")
        self.assertEqual(block["tool_use_id"], "srvtoolu_x")
        item = block["content"][0]
        self.assertEqual((item["type"], item["url"], item["title"]),
                         ("web_search_result", "https://example.com/basalt-072", "Basalt 0.7.2 released"))
        self.assertIn("NVFP4", item["encrypted_content"])
        err = websearch.error_block("srvtoolu_x", "unavailable")
        self.assertEqual(err["content"], {"type": "web_search_tool_result_error", "error_code": "unavailable"})
        text = websearch.results_text(RESULTS)
        self.assertIn("[1] Basalt 0.7.2 released", text)
        self.assertIn("https://example.com/basalt-072", text)
        self.assertEqual(websearch.results_text([]), "No results.")
        self.assertEqual(websearch.replay_text(err["content"]), "Web search failed: unavailable.")

    def test_replay_of_sent_back_blocks(self):
        block = websearch.result_block("srvtoolu_x", RESULTS)
        text = websearch.replay_text(block["content"])
        self.assertIn("[1] Basalt 0.7.2 released", text)
        self.assertIn("https://example.com/basalt-072", text)
        self.assertIn("NVFP4", text)          # the readable text rides back in encrypted_content

    def test_server_tool_is_not_a_model_tool(self):
        req = {"messages": [{"role": "user", "content": "hi"}],
               "tools": [{"type": "web_search_20250305", "name": "web_search"},
                         {"name": "Bash", "input_schema": {"type": "object"}}]}
        _messages, tools, _kw = anthropic_to_messages(req)
        self.assertEqual([t["name"] for t in tools or []], ["Bash"])

    def test_history_replay(self):
        srv = websearch.result_block("srvtoolu_x", RESULTS)
        req = {"messages": [
            {"role": "user", "content": "when does basalt 0.7.2 ship?"},
            {"role": "assistant", "content": [
                {"type": "server_tool_use", "id": "srvtoolu_x", "name": "web_search",
                 "input": {"query": "basalt release"}}, srv,
                {"type": "text", "text": "In 2026."}]},
            {"role": "user", "content": "thanks"}]}
        messages, _tools, _kw = anthropic_to_messages(req)
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["name"], "web_search")
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["arguments"], {"query": "basalt release"})
        self.assertEqual(messages[2]["role"], "tool")
        self.assertIn("Basalt 0.7.2 released", messages[2]["content"])
        self.assertEqual(messages[3], {"role": "user", "content": "thanks"})


class SearchApi(unittest.TestCase):
    def setUp(self):
        SearchHandler.status, SearchHandler.seen = 200, []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), SearchHandler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/tools/search"
        self._real_url = websearch.SEARCH_URL
        websearch.SEARCH_URL = self.url

    def tearDown(self):
        websearch.SEARCH_URL = self._real_url
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_call(self):
        results, code = websearch.deepseek_search("k", "basalt release")
        self.assertIsNone(code)
        self.assertEqual(results, RESULTS)
        auth, body = SearchHandler.seen[0]
        self.assertEqual(auth, "Bearer k")
        self.assertEqual(body, {"query": "basalt release", "count": websearch.RESULT_COUNT})

    def test_error_statuses(self):
        for status, code in ((429, "too_many_requests"), (400, "invalid_tool_input"), (500, "unavailable")):
            with self.subTest(status=status):
                SearchHandler.status, SearchHandler.seen = status, []
                self.assertEqual(websearch.deepseek_search("k", "q"), ([], code))

    def test_unreachable(self):
        websearch.SEARCH_URL = "http://127.0.0.1:1/v1/tools/search"
        self.assertEqual(websearch.deepseek_search("k", "q"), ([], "unavailable"))


class Base(unittest.TestCase):
    engine_of = SearchEngine

    @classmethod
    def setUpClass(cls):
        cls._search = ThreadingHTTPServer(("127.0.0.1", 0), SearchHandler)
        cls._search.daemon_threads = True
        threading.Thread(target=cls._search.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls._search.shutdown()
        cls._search.server_close()

    def setUp(self):
        SearchHandler.status, SearchHandler.seen = 200, []
        self.tok = ByteTokenizer()
        self.engine = self.engine_of(self.tok)
        self.svc = Service(self.engine, self.tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.httpd.router.shared.web_search_key = "test-key"
        self._real_url = websearch.SEARCH_URL
        websearch.SEARCH_URL = f"http://127.0.0.1:{self._search.server_address[1]}/v1/tools/search"

    def tearDown(self):
        websearch.SEARCH_URL = self._real_url
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode()
                return r.status, (raw if body.get("stream") else json.loads(raw))
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def request(self, **extra):
        return {"model": "basalt", "max_tokens": 1024, "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "when does basalt 0.7.2 ship?"}],
                "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 8}], **extra}

    def blocks_of(self, message):
        return [(b["type"], b) for b in message["content"]]

    def second_prompt(self):
        return self.tok.decode(self.engine.prompts[1])


class Messages(Base):
    def test_search_turn(self):
        code, msg = self.post("/v1/messages", self.request())
        self.assertEqual(code, 200, msg)
        self.assertEqual([k for k, _ in self.blocks_of(msg)],
                         ["server_tool_use", "web_search_tool_result", "text"])
        use, result, text = (b for _, b in self.blocks_of(msg))
        self.assertTrue(use["id"].startswith("srvtoolu_"))
        self.assertEqual((use["name"], use["input"]), ("web_search", {"query": "basalt release"}))
        self.assertEqual(result["tool_use_id"], use["id"])
        item = result["content"][0]
        self.assertEqual((item["type"], item["url"], item["title"]),
                         ("web_search_result", "https://example.com/basalt-072", "Basalt 0.7.2 released"))
        self.assertIn("NVFP4", item["encrypted_content"])
        self.assertIn(ANSWER, text["text"])
        self.assertEqual(msg["stop_reason"], "end_turn")
        self.assertEqual(msg["usage"]["server_tool_use"], {"web_search_requests": 1})
        # both passes' tokens: the call's, the answer's, and each pass's end token
        end = len(self.tok.encode(IM_END, parse_special=True))
        self.assertEqual(msg["usage"]["output_tokens"],
                         len(self.tok.encode(CALL)) + end + len(self.tok.encode(ANSWER)) + end)
        # the search ran with the key, and the second pass read the results
        auth, body = SearchHandler.seen[0]
        self.assertEqual((auth, body["query"]), ("Bearer test-key", "basalt release"))
        second = self.second_prompt()
        self.assertIn("Basalt 0.7.2 released", second)
        self.assertIn("NVFP4", second)
        self.assertIn("<tool_response>", second)
        # the model was offered the search as a tool of its own, not the server tool
        self.assertIn("web_search", self.tok.decode(self.engine.prompts[0]))

    def test_domain_filters_reach_the_query(self):
        code, _ = self.post("/v1/messages", self.request(tools=[
            {"type": "web_search_20250305", "name": "web_search", "allowed_domains": ["example.com"]}]))
        self.assertEqual(code, 200)
        self.assertEqual(SearchHandler.seen[0][1]["query"], "basalt release site:example.com")

    def test_side_request_shape(self):
        """Claude Code's nested search request: a forced web_search tool, its system prompt and the query line."""
        code, msg = self.post("/v1/messages?beta=true", self.request(
            system="You run a web search for another Claude model, which is waiting on the result and can search "
                   "again. Search once, then reply with a brief summary of the results.",
            messages=[{"role": "user", "content": "Perform a web search for the query: basalt release"}],
            tool_choice={"type": "tool", "name": "web_search"}))
        self.assertEqual(code, 200, msg)
        self.assertEqual([k for k, _ in self.blocks_of(msg)],
                         ["server_tool_use", "web_search_tool_result", "text"])
        # the answering pass writes only its answer: the first pass's forced opening does not come back
        self.assertEqual(msg["content"][-1]["text"], ANSWER)
        # the forced opening is written where the call begins, and the model completes it
        self.assertTrue(self.tok.decode(self.engine.prompts[0]).endswith(FORCED))

    def test_streaming(self):
        code, raw = self.post("/v1/messages", self.request(stream=True))
        self.assertEqual(code, 200)
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        names = [e["type"] for e in events]
        self.assertEqual(names.count("message_start"), 1)
        self.assertEqual(names.count("message_stop"), 1)
        starts = [e["content_block"] for e in events if e["type"] == "content_block_start"]
        self.assertEqual([b["type"] for b in starts], ["server_tool_use", "web_search_tool_result", "text"])
        self.assertEqual(starts[0]["id"], starts[1]["tool_use_id"])
        query = "".join(e["delta"]["partial_json"] for e in events
                        if e["type"] == "content_block_delta" and e["index"] == 0)
        self.assertEqual(json.loads(query), {"query": "basalt release"})
        delta = events[names.index("message_delta")]
        self.assertEqual(delta["usage"]["server_tool_use"], {"web_search_requests": 1})
        self.assertEqual(delta["delta"]["stop_reason"], "end_turn")

    def test_no_key_is_a_400(self):
        self.httpd.router.shared.web_search_key = ""
        code, body = self.post("/v1/messages", self.request())
        self.assertEqual(code, 400)
        self.assertIn("--web-search-key", body["error"]["message"])

    def test_count_tokens_matches_the_request(self):
        with_tool = self.post("/v1/messages/count_tokens", self.request())
        without = self.post("/v1/messages/count_tokens",
                            self.request(tools=[{"name": "Bash", "input_schema": {"type": "object"}}]))
        self.assertEqual(with_tool[0], 200, with_tool)
        self.assertGreater(with_tool[1]["input_tokens"], without[1]["input_tokens"])


class MaxUses(Base):
    @classmethod
    def engine_of(cls, tok):
        return SearchEngine(tok, calls=2)

    def test_max_uses(self):
        code, msg = self.post("/v1/messages", self.request(
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 1}]))
        self.assertEqual(code, 200, msg)
        self.assertEqual([b["type"] for b in msg["content"]],
                         ["server_tool_use", "web_search_tool_result", "server_tool_use",
                          "web_search_tool_result", "text"])
        self.assertEqual(msg["content"][3]["content"],
                         {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"})
        self.assertEqual(len(SearchHandler.seen), 1)          # the second call did not search
        self.assertEqual(msg["usage"]["server_tool_use"], {"web_search_requests": 2})


class FailedSearch(Base):
    def test_failed_search_still_answers(self):
        SearchHandler.status = 500
        try:
            code, msg = self.post("/v1/messages", self.request())
        finally:
            SearchHandler.status = 200
        self.assertEqual(code, 200, msg)
        self.assertEqual(msg["content"][1]["content"],
                         {"type": "web_search_tool_result_error", "error_code": "unavailable"})
        self.assertIn(ANSWER, msg["content"][-1]["text"])
        self.assertIn("Web search failed: unavailable.", self.second_prompt())


class Guidance(Base):
    """A model that keeps calling after failures: the failures tell it to answer, and the third one ends the
    turn instead of another pass."""

    @classmethod
    def engine_of(cls, tok):
        return SearchEngine(tok, calls=2)

    def test_failures_tell_the_model_to_answer(self):
        SearchHandler.status = 500
        try:
            code, msg = self.post("/v1/messages", self.request())
        finally:
            SearchHandler.status = 200
        self.assertEqual(code, 200, msg)
        self.assertEqual([b["type"] for b in msg["content"]],
                         ["server_tool_use", "web_search_tool_result", "server_tool_use",
                          "web_search_tool_result", "text"])
        self.assertIn(ANSWER, msg["content"][-1]["text"])
        # the second failure's tool response carries the guidance the model reads on its next pass
        self.assertIn("Do not search again", self.tok.decode(self.engine.prompts[2]))


class ErrorLoop(Base):
    @classmethod
    def engine_of(cls, tok):
        return SearchEngine(tok, calls=3)

    def test_repeated_failures_end_the_turn(self):
        SearchHandler.status = 500
        try:
            code, msg = self.post("/v1/messages", self.request())
        finally:
            SearchHandler.status = 200
        self.assertEqual(code, 200, msg)
        # the third call is refused, the turn gets one instruction to answer, and the model answers it
        self.assertEqual([b["type"] for b in msg["content"]],
                         ["server_tool_use", "web_search_tool_result"] * 3 + ["text"])
        self.assertEqual(msg["content"][-2]["content"],
                         {"type": "web_search_tool_result_error", "error_code": "unavailable"})
        self.assertEqual(msg["content"][-1]["text"], ANSWER)
        self.assertIn("Do not search again", self.tok.decode(self.engine.prompts[3]))
        self.assertEqual(len(SearchHandler.seen), 2)          # the third call was refused without a search
        self.assertEqual(msg["stop_reason"], "end_turn")
        self.assertEqual(msg["usage"]["server_tool_use"], {"web_search_requests": 3})


class OverLimitLoop(Base):
    """The live loop: searches run out (max_uses) and the model keeps calling anyway. The call after two
    over-limit failures is refused, the instruction pass answers, and the turn ends."""

    @classmethod
    def engine_of(cls, tok):
        return SearchEngine(tok, calls=4)

    def test_over_limit_calls_end_the_turn(self):
        code, msg = self.post("/v1/messages", self.request(
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 1}]))
        self.assertEqual(code, 200, msg)
        blocks = msg["content"]
        self.assertEqual([b["type"] for b in blocks],
                         ["server_tool_use", "web_search_tool_result"] * 4 + ["text"])
        # the first result is the search itself; every later one is the over-limit error
        self.assertEqual([isinstance(b["content"], list) for b in blocks[1::2]], [True, False, False, False])
        self.assertEqual(blocks[-2]["content"],
                         {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"})
        self.assertEqual(blocks[-1]["text"], ANSWER)
        self.assertEqual(len(SearchHandler.seen), 1)
        self.assertEqual(msg["stop_reason"], "end_turn")
        self.assertEqual(msg["usage"]["server_tool_use"], {"web_search_requests": 4})


class LongQuery(Base):
    @classmethod
    def engine_of(cls, tok):
        params = "<parameter=query>\n" + "q" * 130 + "\n" + tag("parameter") + "\n" + tag("function") \
            + "\n" + tag("tool_call")
        return SearchEngine(tok, params=params)

    def test_long_query(self):
        code, msg = self.post("/v1/messages", self.request())
        self.assertEqual(code, 200, msg)
        self.assertEqual(msg["content"][1]["content"],
                         {"type": "web_search_tool_result_error", "error_code": "query_too_long"})
        self.assertEqual(SearchHandler.seen, [])


class ClientTool(Base):
    engine_of = ClientToolEngine

    def test_client_tool_is_left_alone(self):
        """Claude Code's main conversation carries WebSearch as a client tool: its call stays a tool_use."""
        code, msg = self.post("/v1/messages", self.request(tools=[
            {"name": "WebSearch", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                                                   "required": ["query"]}}]))
        self.assertEqual(code, 200, msg)
        self.assertEqual([b["type"] for b in msg["content"]], ["tool_use"])
        self.assertEqual((msg["content"][0]["name"], msg["content"][0]["input"]),
                         ("WebSearch", {"query": "basalt release"}))
        self.assertEqual(msg["stop_reason"], "tool_use")
        self.assertEqual(SearchHandler.seen, [])


if __name__ == "__main__":
    unittest.main()