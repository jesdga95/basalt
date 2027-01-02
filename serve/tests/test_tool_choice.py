"""tool_choice on Chat Completions, Messages and Responses against a scripted engine (no GPU, no pack): the server
writes the opening of the call, after the thinking or at the end of the prompt, so the model can only go on with one."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api import logprobs  # noqa: E402
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate, forced_call, tool_choice_of  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.prompt import CTX_SLACK  # noqa: E402
from serve.service_core import REASONING_WRAP_UP  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
ARGS = "<parameter=q>\n2+2\n</parameter>\n</function>\n</tool_call>"


class CallingEngine(MockEngine):
    """Thinks, then answers in text, unless its prompt already opens a call: then it finishes that call."""
    THOUGHT = "I could look this up. " * 8
    ANSWER = "The answer is 4."

    def __init__(self, tok):
        super().__init__(tok, "x", max_context=32768)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.prompts.append(list(ids))
        prompt = self.tok.decode(ids)
        if prompt.endswith("<tool_call>\n"):
            text = "<function=search>\n" + ARGS
        elif prompt.endswith("<function=search>\n"):
            text = ARGS
        elif prompt.endswith("</think>\n\n"):
            text = self.ANSWER
        else:   # a pass that continues an earlier one (a thinking budget stops the first) picks up where it ends
            full = self.THOUGHT + "</think>\n\n" + self.ANSWER
            said = prompt.split("<think>\n")[-1] if "<think>\n" in prompt else ""
            text = full[len(said):] if said and full.startswith(said) else full
        for t in (self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield logprobs.token(t, (t, -0.5, [])) if sampling.get(logprobs.REQUEST_KEY) is not None else t


FN = [{"type": "function", "function": {"name": "search", "description": "search the web",
                                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}},
      {"type": "function", "function": {"name": "done", "parameters": {"type": "object", "properties": {}}}}]
AN = [{"name": "search", "description": "search the web",
       "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}},
      {"name": "done", "input_schema": {"type": "object", "properties": {}}}]
RS = [{"type": "function", "name": "search", "description": "search the web",
       "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}},
      {"type": "function", "name": "done", "parameters": {"type": "object", "properties": {}}}]


class Parsing(unittest.TestCase):
    def test_shapes_of_every_api(self):
        cases = [(None, ("auto", None)), ("auto", ("auto", None)), ("none", ("none", None)),
                 ("required", ("required", None)), ({"type": "any"}, ("required", None)),
                 ({"type": "auto"}, ("auto", None)), ({"type": "none"}, ("none", None)),
                 ({"type": "function", "function": {"name": "a"}}, ("named", "a")),
                 ({"type": "function", "name": "a"}, ("named", "a")),
                 ({"type": "function", "namespace": "ns", "name": "a"}, ("named", "ns.a")),
                 ({"type": "tool", "name": "a"}, ("named", "a"))]
        for value, want in cases:
            with self.subTest(value=value):
                self.assertEqual(tool_choice_of(value), want)

    def test_bad_shapes_are_errors(self):
        for value in ("sometimes", 3, [], {"type": "banana"}, {"type": "function"}, {"type": "tool", "name": ""}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "tool_choice"):
                tool_choice_of(value)

    def test_forcing(self):
        tools = [{"name": "a"}, {"name": "b"}]
        self.assertEqual(forced_call("auto", tools), (tools, None))
        self.assertEqual(forced_call("none", tools), (None, None))
        self.assertEqual(forced_call("required", tools), (tools, "<tool_call>\n"))
        self.assertEqual(forced_call("required", tools[:1]), (tools[:1], "<tool_call>\n<function=a>\n"))
        self.assertEqual(forced_call({"type": "tool", "name": "b"}, tools), (tools, "<tool_call>\n<function=b>\n"))
        for value, given in (("required", None), ({"type": "tool", "name": "c"}, tools)):
            with self.assertRaises(ValueError):
                forced_call(value, given)
        self.assertEqual(forced_call("none", None), (None, None))


class Base(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = CallingEngine(self.tok)
        self.svc = Service(self.engine, self.tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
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

    def check_tools(self, disabled):
        prompt = self.tok.decode(self.engine.prompts[0])
        self.assertIn("search the web", prompt)
        self.assertEqual("Do not call tools" in prompt, disabled)

    def opening(self, name):
        return "<tool_call>\n" + (f"<function={name}>\n" if name else "")


class OpenAI(Base):
    NAMED = {"type": "function", "function": {"name": "search"}}
    NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}

    def chat(self, **extra):
        return self.post("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "2+2?"}],
                                                  "max_tokens": 600, "tools": FN, **extra})

    def call_of(self, code, b, stream):
        """-> (finish_reason, [(name, arguments)], reasoning)"""
        self.assertEqual(code, 200, b)
        if not stream:
            choice = b["choices"][0]
            calls = [(c["function"]["name"], json.loads(c["function"]["arguments"]))
                     for c in choice["message"].get("tool_calls") or []]
            return choice["finish_reason"], calls, choice["message"].get("reasoning_content") or ""
        names, args, reasoning, finish = {}, {}, "", None
        for line in b.splitlines():
            if not line.startswith("data: {"):
                continue
            c = json.loads(line[6:])
            d = c["choices"][0]["delta"]
            reasoning += d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                names.setdefault(tc["index"], tc["function"].get("name"))
                args[tc["index"]] = args.get(tc["index"], "") + tc["function"].get("arguments", "")
            finish = c["choices"][0]["finish_reason"] or finish
        return finish, [(names[i], json.loads(args[i])) for i in sorted(names)], reasoning

    def test_forced_after_the_thinking(self):
        for choice, name in (("required", None), (self.NAMED, "search")):
            for stream in (False, True):
                with self.subTest(choice=choice, stream=stream):
                    self.engine.prompts = []
                    finish, calls, reasoning = self.call_of(*self.chat(tool_choice=choice, stream=stream), stream)
                    self.assertEqual((finish, calls), ("tool_calls", [("search", {"q": "2+2"})]))
                    self.assertEqual(reasoning, CallingEngine.THOUGHT)
                    first, second = self.engine.prompts
                    # written where the thinking ended, after the blank line the template puts before a call
                    self.assertEqual(second, first + self.tok.encode(CallingEngine.THOUGHT + "</think>\n\n"
                                                                     + self.opening(name)))

    def test_forced_without_thinking_ends_the_prompt(self):
        for choice, name in (("required", None), (self.NAMED, "search")):
            for stream in (False, True):
                with self.subTest(choice=choice, stream=stream):
                    self.engine.prompts = []
                    out = self.chat(tool_choice=choice, stream=stream, **self.NO_THINKING)
                    finish, calls, reasoning = self.call_of(*out, stream)
                    self.assertEqual((finish, calls, reasoning), ("tool_calls", [("search", {"q": "2+2"})], ""))
                    self.assertEqual(len(self.engine.prompts), 1)
                    self.assertTrue(self.tok.decode(self.engine.prompts[0]).endswith("</think>\n\n"
                                                                                     + self.opening(name)))

    def test_budget_wrap_up_opens_the_call(self):
        finish, calls, reasoning = self.call_of(*self.chat(tool_choice="required", reasoning_budget_tokens=20), False)
        self.assertEqual((finish, calls), ("tool_calls", [("search", {"q": "2+2"})]))
        first, second = self.engine.prompts
        extra = self.tok.encode(REASONING_WRAP_UP + "<tool_call>\n", parse_special=True)
        self.assertEqual(second, first + self.tok.encode(CallingEngine.THOUGHT[:20]) + extra)

    def test_auto_absent_and_none_leave_it_to_the_model(self):
        for extra in ({}, {"tool_choice": "auto"}, {"tool_choice": "none"}):
            with self.subTest(extra=extra):
                self.engine.prompts = []
                code, b = self.chat(**extra)
                self.assertEqual(code, 200, b)
                self.assertEqual(b["choices"][0]["message"]["content"], CallingEngine.ANSWER)
                # one reply: a later pass (the thinking budget stops the first) only extends what the model wrote
                first = self.engine.prompts[0]
                for later in self.engine.prompts[1:]:
                    self.assertEqual(later[:len(first)], first)
                    self.assertNotIn("<tool_call>", self.tok.decode(later[len(first):]))
                self.check_tools(extra.get("tool_choice") == "none")

    def test_a_call_written_under_none_is_the_answers_text(self):
        self.engine.ANSWER = call = self.opening("search") + ARGS
        for extra in ({}, self.NO_THINKING):
            for choice, finish, content in (("none", "stop", call), ("auto", "tool_calls", None)):
                with self.subTest(extra=extra, choice=choice):
                    code, b = self.chat(tool_choice=choice, **extra)
                    self.assertEqual(code, 200, b)
                    reply = b["choices"][0]
                    self.assertEqual((reply["finish_reason"], reply["message"]["content"]), (finish, content))
                    streamed = self.call_of(*self.chat(tool_choice=choice, stream=True, **extra), True)
                    self.assertEqual(streamed[:2], (finish, [("search", {"q": "2+2"})] if choice == "auto" else []))

    def test_flat_shape_names_a_function(self):
        finish, calls, _ = self.call_of(*self.chat(tool_choice={"type": "function", "name": "search"}), False)
        self.assertEqual((finish, calls), ("tool_calls", [("search", {"q": "2+2"})]))

    def test_allowed_tools_stream_renumbers_calls_and_logprobs(self):
        from serve.tests.test_logprobs import lp

        hidden = self.opening("done") + "</function>\n</tool_call>"
        first = self.opening("search") + ARGS
        second = first.replace("2+2", "3+3")
        self.engine.ANSWER = hidden + first + hidden + second + hidden
        choice = {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "search"}]}
        code, body = self.chat(tool_choice=choice, stream=True, logprobs=True, **self.NO_THINKING)
        self.assertEqual(code, 200, body)
        prompt = self.tok.decode(self.engine.prompts[0])
        self.assertIn("search the web", prompt)
        self.assertNotIn('"done"', prompt)

        chunks = [json.loads(line[6:])["choices"][0] for line in body.splitlines() if line.startswith("data: {")]
        self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
        names, args, entries = [], {}, {}
        for chunk in chunks:
            delta, probs = chunk["delta"], chunk.get("logprobs") or {}
            for part in (delta, probs):
                self.assertFalse(part.get("content") or part.get("reasoning_content"))
            if not delta and not chunk["finish_reason"]:
                self.assertNotIn("logprobs", chunk)
            for call in delta.get("tool_calls") or []:
                i, fn = call["index"], call["function"]
                if "name" in fn:
                    names.append((i, fn["name"]))
                args[i] = args.get(i, "") + fn.get("arguments", "")
            for group in probs.get("tool_calls") or []:
                entries.setdefault(group["index"], []).extend(group["content"])
        self.assertEqual(names, [(0, "search"), (1, "search")])
        self.assertEqual({i: json.loads(s) for i, s in args.items()}, {0: {"q": "2+2"}, 1: {"q": "3+3"}})
        self.assertEqual(entries, {0: [lp(c) for c in first], 1: [lp(c) for c in second]})

    def test_allowed_tools_rejects_undeclared_name_before_streaming(self):
        choice = {"type": "allowed_tools", "mode": "auto",
                  "tools": [{"type": "function", "name": "search"}, {"type": "function", "name": "missing"}]}
        code, body = self.chat(tool_choice=choice, stream=True)
        self.assertEqual(code, 400, body)
        self.assertIn("tool_choice.tools[1]", body["error"]["message"])
        self.assertEqual(self.engine.prompts, [])

    def test_cut_by_max_tokens_is_not_a_tool_call(self):
        finish, calls, _ = self.call_of(*self.chat(tool_choice="required", max_tokens=5, **self.NO_THINKING), False)
        self.assertEqual((finish, calls), ("length", []))

    def test_length_before_an_auto_call_leaves_only_the_text(self):
        lead = "I'll look it up."
        self.engine.ANSWER = lead + self.opening("search") + ARGS
        cap = len(self.tok.encode(lead))
        for stream in (False, True):
            self.engine.max_context = 32768
            self.svc.fit_max_tokens = False
            finish, calls, _ = self.call_of(*self.chat(stream=stream, **self.NO_THINKING), stream)
            self.assertEqual((finish, calls), ("tool_calls", [("search", {"q": "2+2"})]))
            prompt = len(self.engine.prompts[-1])
            for fit in (False, True):
                with self.subTest(stream=stream, fit=fit):
                    self.svc.fit_max_tokens = fit
                    if fit:
                        self.engine.max_context = prompt + CTX_SLACK + cap
                    code, body = self.chat(stream=stream, max_tokens=600 if fit else cap, **self.NO_THINKING)
                    self.assertEqual(self.call_of(code, body, stream)[:2], ("length", []))
                    if stream:
                        text = "".join(json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
                                       for line in body.splitlines() if line.startswith("data: {"))
                    else:
                        text = body["choices"][0]["message"]["content"]
                    self.assertEqual(text, lead)

    def test_invalid_choices_are_400s_naming_tool_choice(self):
        missing = {"type": "function", "function": {"name": "nope"}}
        for extra in ({"tool_choice": missing}, {"tool_choice": "required", "tools": None},
                      {"tool_choice": "sometimes"}, {"tool_choice": {"type": "banana"}}, {"tool_choice": 7}):
            for stream in (False, True):
                with self.subTest(extra=extra, stream=stream):
                    code, b = self.chat(stream=stream, **extra)
                    self.assertEqual(code, 400, b)
                    self.assertIn("tool_choice", b["error"]["message"])
        self.assertEqual(self.engine.prompts, [])


class Anthropic(Base):
    NO_THINKING = {"thinking": {"type": "disabled"}}
    THINKING = {"thinking": {"type": "enabled", "budget_tokens": 1024}}

    def msg(self, **extra):
        return self.post("/v1/messages", {"model": "basalt", "max_tokens": 600, "tools": AN,
                                          "messages": [{"role": "user", "content": "2+2?"}], **extra})

    def blocks(self, code, b, stream):
        self.assertEqual(code, 200, b)
        if not stream:
            return b["stop_reason"], b["content"]
        stop, out = None, {}
        for line in b.splitlines():
            if not line.startswith("data: {"):
                continue
            e = json.loads(line[6:])
            if e["type"] == "content_block_start":
                out[e["index"]] = dict(e["content_block"], _json="")
            elif e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
                out[e["index"]]["_json"] += e["delta"]["partial_json"]
            elif e["type"] == "message_delta":
                stop = e["delta"]["stop_reason"]
        return stop, [dict(v, input=json.loads(v["_json"])) if v["type"] == "tool_use" else v
                      for _, v in sorted(out.items())]

    def test_any_and_tool_with_and_without_thinking(self):
        for choice, name in (({"type": "any"}, None), ({"type": "tool", "name": "search"}, "search")):
            for mode in (self.THINKING, self.NO_THINKING):
                for stream in (False, True):
                    with self.subTest(choice=choice, thinking=bool(mode["thinking"]["type"] == "enabled"),
                                      stream=stream):
                        self.engine.prompts = []
                        stop, content = self.blocks(*self.msg(tool_choice=choice, stream=stream, **mode), stream)
                        calls = [c for c in content if c["type"] == "tool_use"]
                        self.assertEqual(stop, "tool_use")
                        self.assertEqual([(c["name"], c["input"]) for c in calls], [("search", {"q": "2+2"})])
                        if mode is self.THINKING:
                            first, second = self.engine.prompts
                            self.assertEqual(second, first + self.tok.encode(
                                CallingEngine.THOUGHT + "</think>\n\n" + self.opening(name)))
                        else:
                            self.assertTrue(self.tok.decode(self.engine.prompts[0]).endswith(self.opening(name)))

    def test_deferred_tool_can_be_called_after_a_search(self):
        tools = [{"name": "ToolSearch"}, dict(AN[0], defer_loading=True)]
        messages = [{"role": "user", "content": "2+2?"},
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "s", "name": "ToolSearch",
                                                        "input": {"query": "web"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "s", "content": [
                        {"type": "tool_reference", "tool_name": "search"}]}]}]
        body = dict(tools=tools, messages=messages, tool_choice={"type": "tool", "name": "search"}, **self.NO_THINKING)
        code, count = self.post("/v1/messages/count_tokens", {"model": "basalt", **body})
        self.assertEqual(code, 200, count)
        for stream in (False, True):
            stop, content = self.blocks(*self.msg(stream=stream, **body), stream)
            self.assertEqual(stop, "tool_use")
            self.assertEqual([(c["name"], c["input"]) for c in content if c["type"] == "tool_use"],
                             [("search", {"q": "2+2"})])
            prompt = self.tok.decode(self.engine.prompts[-1])
            self.assertEqual(count["input_tokens"], len(self.engine.prompts[-1]))
            self.assertEqual(prompt.count("search the web"), 1)
            self.assertLess(prompt.index("2+2?"), prompt.index("search the web"))

    def test_auto_and_none(self):
        for choice in (None, {"type": "auto"}, {"type": "none"}):
            with self.subTest(choice=choice):
                self.engine.prompts = []
                extra = {} if choice is None else {"tool_choice": choice}
                code, b = self.msg(**extra)
                self.assertEqual(code, 200, b)
                self.assertEqual(b["stop_reason"], "end_turn")
                self.check_tools((choice or {}).get("type") == "none")

    def test_disable_parallel_tool_use_reaches_the_engine_grammar(self):
        self.svc.grammar = True
        grammars, generate = [], self.engine.generate

        def recorded(ids, max_new, sampling, cancel, **kw):
            grammars.append(sampling[GRAMMAR_KEY])
            return generate(ids, max_new, sampling, cancel, **kw)

        self.engine.generate = recorded
        cases = [({}, None), *(({"tool_choice": choice}, None) for choice in (None, "auto", "required"))]
        for choice in ({"type": "auto"}, {"type": "any"}, {"type": "tool", "name": "search"}):
            cases.append(({"tool_choice": choice}, None))
            for value, want in ((True, False), (False, None), (None, None), ("true", None), (1, None)):
                cases.append(({"tool_choice": dict(choice, disable_parallel_tool_use=value)}, want))
        for extra, want in cases:
            for stream in (False, True):
                with self.subTest(extra=extra, stream=stream):
                    grammars.clear()
                    self.blocks(*self.msg(stream=stream, **extra), stream)
                    self.assertEqual({g.get("parallel") for g in grammars}, {want})

    def test_invalid_choices_are_400s(self):
        for extra in ({"tool_choice": {"type": "tool", "name": "nope"}}, {"tool_choice": {"type": "any"}, "tools": []},
                      {"tool_choice": {"type": "banana"}}, {"tool_choice": "any"}):
            with self.subTest(extra=extra):
                code, b = self.msg(**extra)
                self.assertEqual(code, 400, b)
                self.assertIn("tool_choice", json.dumps(b))
        self.assertEqual(self.engine.prompts, [])


class Responses(Base):
    def resp(self, **extra):
        return self.post("/v1/responses", {"model": "basalt", "input": "2+2?", "max_output_tokens": 600, "tools": RS,
                                           **extra})

    def calls(self, code, b):
        self.assertEqual(code, 200, b)
        return [(i["name"], json.loads(i["arguments"])) for i in b["output"] if i["type"] == "function_call"]

    def test_required_and_named(self):
        for choice, name in (("required", None), ({"type": "function", "name": "search"}, "search")):
            with self.subTest(choice=choice):
                self.engine.prompts = []
                self.assertEqual(self.calls(*self.resp(tool_choice=choice)), [("search", {"q": "2+2"})])
                first, second = self.engine.prompts
                self.assertEqual(second, first + self.tok.encode(CallingEngine.THOUGHT + "</think>\n\n"
                                                                 + self.opening(name)))

    def test_without_thinking_and_streamed(self):
        code, b = self.resp(tool_choice="required", reasoning={"effort": "none"}, stream=True)
        self.assertEqual(code, 200)
        self.assertIn('"type":"function_call"', b.replace(" ", ""))
        self.assertTrue(self.tok.decode(self.engine.prompts[0]).endswith(self.opening(None)))

    def test_auto_and_none(self):
        for choice in ("auto", "none"):
            with self.subTest(choice=choice):
                self.engine.prompts = []
                code, b = self.resp(tool_choice=choice)
                self.assertEqual(self.calls(code, b), [])
                self.check_tools(choice == "none")

    def test_invalid_choices_are_400s(self):
        for choice in ({"type": "function", "name": "nope"}, "sometimes", {"type": "web_search"}):
            with self.subTest(choice=choice):
                code, b = self.resp(tool_choice=choice)
                self.assertEqual(code, 400, b)
                self.assertEqual(b["error"]["param"], "tool_choice")
        code, b = self.resp(tool_choice="required", tools=[])
        self.assertEqual((code, b["error"]["param"]), (400, "tool_choice"))
        self.assertEqual(self.engine.prompts, [])


class Inkling2Forcing(unittest.TestCase):
    """tool_choice forcing with thinking=True on Inkling 2 (thinks_in_blocks): <|content_model_end_sampling|> after
    <|end_message|> or skipping thinking must not bypass forcing, and a plain <|content_text|> block must be closed
    with <|end_message|> before opening the forced call."""

    def setUp(self):
        from serve.models.inkling2 import END, END_TURN, HEADER, OWN_TOKENS, TEXT, THINK, TOOL_JSON, Inkling2

        self.END, self.END_TURN, self.HEADER = END, END_TURN, HEADER
        self.TEXT, self.THINK, self.TOOL_JSON = TEXT, THINK, TOOL_JSON
        tpl_src = (Path(__file__).resolve().parent / "fixtures/inkling2_chat_template.jinja").read_text(encoding="utf-8")

        class InkTok(ByteTokenizer):
            SPECIALS = list(OWN_TOKENS)

        self.tok = InkTok()
        self.dialect = Inkling2()
        self.template = self.dialect.template(tpl_src)

    def ask(self, pass1_text, tool_choice, grammar=False, effort=None, extra=None):
        tok, dialect = self.tok, self.dialect
        H, TJ, E, ET = self.HEADER, self.TOOL_JSON, self.END, self.END_TURN
        prompts, samplings = [], []

        class InkForceEngine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                prompts.append(list(ids))
                samplings.append(dict(sampling))
                prompt = tok.decode(ids)
                if prompt.endswith('{"name":"search","args":'):
                    out = '{"q":"2+2"}}' + E + ET
                elif prompt.endswith(H):
                    out = 'search' + TJ + '{"name":"search","args":{"q":"2+2"}}' + E + ET
                else:
                    out = pass1_text
                for t in tok.encode(out, parse_special=True)[:max_new]:
                    if cancel.is_set():
                        return
                    yield t

        svc = Service(InkForceEngine(tok, "x", max_context=32768), tok, self.template, dialect=dialect, grammar=grammar)
        httpd = serve(svc, port=0)
        try:
            body = {"model": "basalt", "messages": [{"role": "user", "content": "2+2?"}],
                    "max_tokens": 600, "tools": FN, "tool_choice": tool_choice}
            if effort is not None:
                body["reasoning_effort"] = effort
            body.update(extra or {})
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read()), prompts, samplings
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_reasoning_effort_none_keeps_the_thinking_block(self):
        """#980: on a template whose effort map has none (0.0), thinking off is that level, and the model still opens a
        short thinking block: the engine's grammar must not ban the block too (banned, the model opens the reply as
        text and the turn ends there, no call)."""
        H, TX, E, ET = self.HEADER, self.TEXT, self.END, self.END_TURN
        res, prompts, samplings = self.ask(H + TX + "4" + E + ET, "auto", grammar=True, effort="none")
        self.assertIn("choices", res, res)
        spec = samplings[0].get(GRAMMAR_KEY) or {}
        self.assertIsNot(spec.get("think"), False, spec)

    def test_forced_tool_choice_with_effort_none_uses_one_pass_and_no_leaked_content(self):
        named = {"type": "function", "function": {"name": "search"}}
        for grammar in (False, True):
            with self.subTest(grammar=grammar):
                res, prompts, samplings = self.ask("", named, grammar=grammar, effort="none")
                ch = res["choices"][0]
                self.assertEqual(len(prompts), 1)
                self.assertEqual(ch["finish_reason"], "tool_calls")
                self.assertFalse(ch["message"].get("content"))
                self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"]))
                                  for c in ch["message"]["tool_calls"]], [("search", {"q": "2+2"})])
                if grammar:
                    gp = samplings[0].get("_gprompt")
                    self.assertIsNotNone(gp)
                    self.assertEqual(self.tok.decode(prompts[0][gp:]), self.dialect.forced_opening("search"))

    def test_parallel_tool_calls_false_reaches_the_engine_grammar(self):
        H, TX, E, ET = self.HEADER, self.TEXT, self.END, self.END_TURN
        for extra, want in (({}, None), ({"parallel_tool_calls": True}, None), ({"parallel_tool_calls": False}, False)):
            with self.subTest(extra=extra):
                res, prompts, samplings = self.ask(H + TX + "4" + E + ET, "auto", grammar=True, extra=extra)
                self.assertIn("choices", res, res)
                self.assertIs((samplings[0].get(GRAMMAR_KEY) or {}).get("parallel"), want)

    def test_end_turn_after_thinking_does_not_bypass_forcing(self):
        H, TH, E, ET = self.HEADER, self.THINK, self.END, self.END_TURN
        named = {"type": "function", "function": {"name": "search"}}
        for choice, name in (("required", None), (named, "search")):
            with self.subTest(choice=choice):
                res, prompts, samplings = self.ask(H + TH + "Thinking." + E + ET, choice, grammar=True)
                ch = res["choices"][0]
                self.assertEqual(ch["finish_reason"], "tool_calls")
                self.assertEqual(ch["message"].get("reasoning_content"), "Thinking.")
                self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"]))
                                  for c in ch["message"]["tool_calls"]], [("search", {"q": "2+2"})])
                p2 = self.tok.decode(prompts[1])
                self.assertNotIn(self.TEXT, p2[len(self.tok.decode(prompts[0])):])
                self.assertTrue(p2.endswith(E + self.dialect.forced_opening(name)))
                gp = samplings[1].get("_gprompt")
                self.assertEqual(self.tok.decode(prompts[1][gp:]), self.dialect.forced_opening(name))

    def test_plain_content_block_is_closed_before_forced_call(self):
        H, TX, E, ET = self.HEADER, self.TEXT, self.END, self.END_TURN
        named = {"type": "function", "function": {"name": "search"}}
        res, prompts, samplings = self.ask(H + TX + "I will not call." + E + ET, named, grammar=True)
        ch = res["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"]))
                          for c in ch["message"]["tool_calls"]], [("search", {"q": "2+2"})])
        tail = self.tok.decode(prompts[1])[len(self.tok.decode(prompts[0])):]
        self.assertEqual(tail, H + TX + E + self.dialect.forced_opening("search"))
        gp = samplings[1].get("_gprompt")
        self.assertEqual(self.tok.decode(prompts[1][gp:]), self.dialect.forced_opening("search"))

    def test_immediate_end_turn_without_thinking_still_forces_call(self):
        named = {"type": "function", "function": {"name": "search"}}
        res, prompts, _ = self.ask(self.END_TURN, named, grammar=False)
        ch = res["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"]))
                          for c in ch["message"]["tool_calls"]], [("search", {"q": "2+2"})])
        self.assertTrue(self.tok.decode(prompts[1]).endswith(self.dialect.forced_opening("search")))


if __name__ == "__main__":
    unittest.main()
