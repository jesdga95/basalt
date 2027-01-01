"""Request shapes: client message and sampling keys, their checks and the GPU choice."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))   # the real tokenizer
from serve.frontend import ChatTemplate  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from serve.tests.test_server import CTX, ROOT  # noqa: E402
from serve.tests.test_engine_events import RecordingPrompt  # noqa: E402


class ClientShapes(unittest.TestCase):
    """Client shapes: mid-conversation system messages, late developer messages and ?beta=true paths."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = RecordingPrompt(tok, "</think>\n\n2", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def prompt_text(self):
        return bytes(i for i in self.engine.last_ids if i < 256).decode("utf-8", "replace")

    def test_query_string(self):
        body = {"model": "basalt", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]}
        for path in ("/v1/messages?beta=true", "/v1/chat/completions?api-version=1", "/v1/messages/?beta=true"):
            status, b = self.post(path, body)
            self.assertEqual(status, 200, (path, b))
        status, _ = self.post("/v1/nothing?beta=true", body)
        self.assertEqual(status, 404)

    def test_a_base_url_that_ends_in_v1(self):
        # an Anthropic client adds /v1/messages to its base URL itself: given ".../v1" it posts /v1/v1/messages
        body = {"model": "basalt", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]}
        status, b = self.post("/v1/v1/messages?beta=true", body)
        self.assertEqual((status, b.get("type")), (200, "message"), b)
        status, b = self.post("/v1/v1/messages/count_tokens", body)
        self.assertEqual(status, 200, b)
        self.assertGreater(b["input_tokens"], 0)
        req = urllib.request.Request(self.base + "/v1/v1/messages", data=json.dumps({**body, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=30) as r:
            events = r.read().decode()
        self.assertIn("event: message_start", events)
        self.assertIn("event: message_stop", events)
        for path in ("/v1/v1/chat/completions", "/v1/v1/responses"):   # only the two Anthropic paths are aliased
            status, _ = self.post(path, body)
            self.assertEqual(status, 404, path)

    def test_anthropic_mid_conversation_system(self):
        status, b = self.post("/v1/messages?beta=true", {
            "model": "basalt", "max_tokens": 50,
            "system": [{"type": "text", "text": "You are terse."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "1+1? digits only"}]},
                {"role": "system", "content": [{"type": "text", "text": "<system-reminder>answer in digits</system-reminder>"}]}]})
        self.assertEqual(status, 200, b)
        text = self.prompt_text()
        self.assertIn("You are terse.", text)
        self.assertIn("<system-reminder>answer in digits</system-reminder>", text)
        self.assertLess(text.index("You are terse."), text.index("1+1?"))          # the first system stays first
        self.assertLess(text.index("1+1?"), text.index("answer in digits"))        # the late one stays in place

    def test_openai_late_developer_and_system(self):
        status, b = self.post("/v1/chat/completions", {
            "model": "basalt", "max_tokens": 50,
            "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello"},
                         {"role": "assistant", "content": "hi"}, {"role": "developer", "content": "Now use digits."},
                         {"role": "system", "content": "Also this."}, {"role": "user", "content": "1+1?"}]})
        self.assertEqual(status, 200, b)
        text = self.prompt_text()
        for part in ("Be brief.", "Now use digits.", "Also this.", "1+1?"):
            self.assertIn(part, text)

    def test_no_user_turn_is_a_400(self):
        # the template's own refusal (Qwen's "No user query found in messages." when no turn is a user's query)
        # answers 400, not a dropped connection
        with tempfile.TemporaryDirectory() as d:
            tpl = Path(d) / "chat_template.jinja"
            tpl.write_text("{% if messages[-1].role != 'user' %}{{ raise_exception('No user query found in messages.') }}"
                           "{% endif %}{{ messages[-1].content }}", encoding="utf-8")
            template, self.svc.template = self.svc.template, ChatTemplate.from_file(tpl)
            try:
                status, b = self.post("/v1/chat/completions", {
                    "model": "basalt", "max_tokens": 20, "messages": [{"role": "system", "content": "Only a system."}]})
                self.assertEqual(status, 400, b)
                self.assertIn("No user query found", b["error"]["message"])
            finally:
                self.svc.template = template
        status, b = self.post("/v1/chat/completions", {"model": "basalt", "max_tokens": 20,
                                                       "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, b)                            # the server goes on

    def test_messages_as_a_json_string_over_http(self):
        # a double-encoded "messages" is answered; one that is not a list of objects is a 400, not a 500
        encoded = json.dumps([{"role": "user", "content": "1+1?"}])
        for path in ("/v1/chat/completions", "/v1/messages"):
            with self.subTest(path=path):
                status, b = self.post(path, {"model": "basalt", "max_tokens": 20, "messages": encoded})
                self.assertEqual(status, 200, b)
                self.assertIn("1+1?", self.prompt_text())
                status, b = self.post(path, {"model": "basalt", "max_tokens": 20, "messages": ["hi"]})
                self.assertEqual(status, 400, b)
                self.assertIn("messages must be a list of objects", b["error"]["message"])

    def test_malformed_tools_are_a_400(self):
        # a "tools" value that is not a list of named tool objects is a 400 naming the field, on both APIs,
        # not a dropped connection (an AttributeError/TypeError in the request thread)
        msgs = [{"role": "user", "content": "hi"}]
        bad = ("auto", ["get_weather"], [{"description": "no name"}], {"name": "x"},
               [{"type": "function", "function": "get_weather"}], [{"type": "function", "function": {"name": ""}}])
        for path in ("/v1/chat/completions", "/v1/messages"):
            for tools in bad:
                with self.subTest(path=path, tools=tools):
                    status, b = self.post(path, {"model": "basalt", "max_tokens": 8, "messages": msgs, "tools": tools})
                    self.assertEqual(status, 400, b)
                    self.assertIn("tools", b["error"]["message"])
        status, b = self.post("/v1/chat/completions", {"model": "basalt", "max_tokens": 8, "messages": msgs})
        self.assertEqual(status, 200, b)                            # the server goes on

    def test_a_tool_schema_that_is_not_an_object_is_a_400(self):
        # a string, number or list as a tool's "parameters" / "input_schema" would raise on the model's first call of
        # that tool, after the 200 and part of the reply; it is a 400 naming the tool and the field instead
        msgs = [{"role": "user", "content": "hi"}]
        bad = {"/v1/chat/completions": ([{"type": "function", "function": {"name": "f", "parameters": "x"}}],
                                        [{"name": "f", "parameters": ["a"]}], [{"name": "f", "parameters": 5}]),
               "/v1/messages": ([{"name": "f", "input_schema": "x"}], [{"name": "f", "input_schema": [1]}],
                                [{"name": "f", "input_schema": True}])}
        for path, shapes in bad.items():
            for tools in shapes:
                with self.subTest(path=path, tools=tools):
                    status, b = self.post(path, {"model": "basalt", "max_tokens": 8, "messages": msgs, "tools": tools})
                    self.assertEqual(status, 400, b)
                    self.assertIn("tools[0] (f)", b["error"]["message"])
                    self.assertIn("must be an object", b["error"]["message"])
        for path, tools in (("/v1/chat/completions", [{"name": "f"}]),              # absent, null and {} go on
                            ("/v1/chat/completions", [{"name": "f", "parameters": None}]),
                            ("/v1/messages", [{"name": "f", "input_schema": {}}])):
            with self.subTest(path=path, tools=tools):
                status, b = self.post(path, {"model": "basalt", "max_tokens": 8, "messages": msgs, "tools": tools})
                self.assertEqual(status, 200, b)

    def test_well_formed_tools_still_work(self):
        msgs = [{"role": "user", "content": "hi"}]
        fn = {"name": "get_weather", "description": "the weather", "parameters": {"type": "object", "properties": {}}}
        for path, tools in (("/v1/chat/completions", [{"type": "function", "function": fn}]),
                            ("/v1/chat/completions", [fn]),                 # the bare shape some clients send
                            ("/v1/chat/completions", json.dumps([{"type": "function", "function": fn}])),
                            ("/v1/chat/completions", []), ("/v1/chat/completions", None),
                            ("/v1/messages", [{"name": "get_weather", "input_schema": {"type": "object"}}]),
                            ("/v1/messages", [])):
            with self.subTest(path=path, tools=tools):
                status, b = self.post(path, {"model": "basalt", "max_tokens": 8, "messages": msgs, "tools": tools})
                self.assertEqual(status, 200, b)
                if tools:
                    self.assertIn("get_weather", self.prompt_text())

    def test_vision_temp_image_removed_when_the_pipe_fails(self):
        # the temporary image goes even when the encoder's pipe raises
        from serve.engine.vision import Vision

        class Gone:
            def write(self, _):
                raise BrokenPipeError("the encoder is gone")

        v = Vision.__new__(Vision)
        v._init_workdir("basalt-vision")
        v.lock, v.cache, v.cache_bytes, v.pinned = threading.Lock(), {}, 0, {}
        v.proc = mock.Mock(stdin=Gone())
        with self.assertRaisesRegex(ValueError, "the vision encoder stopped"):
            v.encode([b"png"])
        self.assertTrue(v.stopped)
        self.assertEqual(list(v.dir.iterdir()), [])
        v.dir.rmdir()

    def test_leading_system_unchanged(self):
        from serve.frontend import anthropic_to_messages, openai_to_messages
        msgs, _, _ = openai_to_messages({"messages": [{"role": "developer", "content": "D"}, {"role": "user", "content": "u"}]})
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        msgs, _, _ = anthropic_to_messages({"system": "S", "messages": [{"role": "user", "content": "u"}]})
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])

    def test_messages_sent_as_a_json_string(self):
        # a client that double-encodes "messages" (and "tool_calls") as a JSON string gets them decoded; what is
        # still not a list of objects is a ValueError (the server's 400), not an AttributeError on m.get
        from serve.frontend import anthropic_to_messages, openai_to_messages
        call = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}}]
        listed = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "", "tool_calls": call}]
        encoded = [listed[0], dict(listed[1], tool_calls=json.dumps(call))]
        want = openai_to_messages({"messages": listed})[0]
        self.assertEqual(want[1]["tool_calls"], [{"function": {"name": "f", "arguments": {"x": 1}}}])
        self.assertEqual(openai_to_messages({"messages": json.dumps(listed)})[0], want)
        self.assertEqual(openai_to_messages({"messages": json.dumps(encoded)})[0], want)
        anth = [{"role": "user", "content": "u"}]
        self.assertEqual(anthropic_to_messages({"messages": json.dumps(anth)})[0],
                         anthropic_to_messages({"messages": anth})[0])
        self.assertEqual(openai_to_messages({})[0], [])                     # no field: nothing
        self.assertEqual(openai_to_messages({"messages": None})[0], [])
        for bad in ("not json", "\"a string\"", json.dumps({"role": "user"}), ["hi"], [{"role": "user"}, 3], 5,
                    {"role": "user", "content": "u"}):
            for fn in (openai_to_messages, anthropic_to_messages):
                with self.subTest(bad=bad, fn=fn.__name__):
                    with self.assertRaisesRegex(ValueError, "messages must be a list of objects"):
                        fn({"model": "basalt", "messages": bad})
        for calls in (["f"], "[1]", [{"function": "f"}], "{"):
            with self.subTest(calls=calls), self.assertRaisesRegex(ValueError, "tool_calls must be a list of objects"):
                openai_to_messages({"messages": [{"role": "assistant", "content": "", "tool_calls": calls}]})


class SamplingKeys(unittest.TestCase):
    """The GEN line's sampling keys carry each value as sent; a penalty without a window gets the default one."""

    def keys(self, **sampling):
        return ProcessEngine.sampling_keys(sampling).split()

    def test_values_as_sent(self):
        for top_k in (10, 64, 65, 100, 0, -1, 248320):
            self.assertIn(f"top_k={top_k}", self.keys(temperature=0.7, top_k=top_k))
        self.assertIn("top_k=20", self.keys(temperature=0.7, top_k=20.0))     # a whole JSON number
        self.assertIn("top_p=1.0", self.keys(temperature=0.7, top_p=1))
        self.assertIn("min_p=0.0", self.keys(temperature=0.7, min_p=0))
        for seed in (0, 1, -5, 2 ** 63):
            self.assertIn(f"seed={seed}", self.keys(temperature=0.7, seed=seed))
        self.assertFalse([k for k in self.keys(temperature=0) if k.startswith("temperature")])   # 0 is greedy
        self.assertEqual(self.keys(), [])

    def test_relaxed_drafting(self):
        self.assertIn("relax=0.3", self.keys(temperature=1.0, relaxed_drafting=0.3))
        self.assertIn("relax=0", self.keys(temperature=1.0, relaxed_drafting=False))
        self.assertIn("relax=0.0", self.keys(temperature=1.0, relaxed_drafting=0))

    def test_penalty_window(self):
        self.assertIn("penalty_last_n=64", self.keys(presence_penalty=1.5))
        self.assertIn("penalty_last_n=4096", self.keys(repetition_penalty=1.1, penalty_last_n=4096))
        self.assertIn("penalty_last_n=0", self.keys(repetition_penalty=1.1, penalty_last_n=0))
        self.assertFalse([k for k in self.keys(temperature=0.7) if k.startswith("penalty")])


class SamplingChecked(unittest.TestCase):
    """A request's sampling value out of range is a 400 naming the field; one in range is never changed."""

    def test_the_rules(self):
        from serve.config import checked_sampling
        good = {"temperature": 0, "top_p": 1, "top_k": 0, "min_p": 1, "presence_penalty": -1.5,
                "frequency_penalty": 2, "repetition_penalty": 1.1, "penalty_last_n": 4096, "seed": 0,
                "relaxed_drafting": False}
        checked_sampling(good)
        checked_sampling({"top_k": -1, "seed": -7, "top_k_unknown": "x", "temperature": None})
        bad = [("temperature", -0.1), ("temperature", float("nan")), ("temperature", "0.7"), ("top_p", 0),
               ("top_p", 1.5), ("top_k", -2), ("top_k", 2.5), ("top_k", True), ("min_p", 1.5),
               ("repetition_penalty", 0), ("presence_penalty", float("inf")), ("penalty_last_n", 4097),
               ("penalty_last_n", -1), ("seed", 1.5), ("seed", 2 ** 64), ("relaxed_drafting", 1.5),
               ("relaxed_drafting", True), ("script_filter", "bogus")]
        for key, value in bad:
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, f"^{key}: expected"):
                checked_sampling({key: value})

    def test_a_bad_value_is_a_400_before_the_stream(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=CTX)
        httpd = serve(Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")), port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            for path, body in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                               ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}]}),
                               ("/v1/responses", {"input": "hi"})):
                for stream in (False, True):
                    with self.subTest(path=path, stream=stream):
                        data = {"model": "basalt", "max_tokens": 4, "top_k": -3, "stream": stream, **body}
                        req = urllib.request.Request(base + path, headers={"Content-Type": "application/json"},
                                                     data=json.dumps(data).encode())
                        with self.assertRaises(urllib.error.HTTPError) as cm:
                            urllib.request.urlopen(req, timeout=30)
                        with cm.exception as e:
                            self.assertEqual(e.code, 400)
                            self.assertIn("top_k", e.read().decode())
            self.assertEqual(engine.requests, [])
            data = {"model": "basalt", "max_tokens": 4, "top_k": 1000, "seed": 0,
                    "messages": [{"role": "user", "content": "hi"}]}
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps(data).encode())
            with urllib.request.urlopen(req, timeout=30) as r:
                self.assertEqual(r.status, 200)
            self.assertIn(" top_k=1000", ProcessEngine.sampling_keys(engine.requests[0][1]))
            self.assertIn(" seed=0", ProcessEngine.sampling_keys(engine.requests[0][1]))
        finally:
            httpd.shutdown()
            httpd.server_close()


class GpuChoice(unittest.TestCase):
    """--gpu reaches the engine as CUDA_VISIBLE_DEVICES, numbered like nvidia-smi."""

    def test_env(self):
        from serve.engine.vision import child_env
        env = child_env({"gpu": 1})
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        plain = child_env({})                     # no choice: the environment unchanged
        self.assertEqual(plain.get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_VISIBLE_DEVICES"))
        self.assertEqual(plain.get("CUDA_DEVICE_ORDER"), os.environ.get("CUDA_DEVICE_ORDER"))

    def test_vision_sidecar_args(self):
        from serve.engine.vision import Vision
        for gpu, want in ((True, ["--gpu"]), (False, [])):
            with mock.patch.object(Vision, "_start"):
                v = Vision({"vision_bin": "x", "model": "t", "gpu": gpu})
            self.assertEqual(v.spawn[0], ["x", "--model", "t"] + want)
            shutil.rmtree(v.dir, ignore_errors=True)

    def test_engine_vision_sends_one_enc_for_the_uncached_images(self):
        from serve.engine.vision import EngineVision
        sent = []

        class Eng:
            def encode_images(self, jobs, **_):
                sent.append([(i.name, o.name) for i, o in jobs])
                for _, out in jobs:
                    out.write_bytes(b"sve")
                return [f"OK {10 + n} 2 2 5" for n, _ in enumerate(jobs)]

        v = EngineVision({})
        v.attach(Eng())
        try:
            _, first = v.encode([b"a", b"b", b"a"])
            self.assertEqual(len(sent), 1)
            self.assertEqual(len(sent[0]), 2)                       # the repeat is one image
            self.assertEqual(first, [10, 11, 10])
            v.encode([b"b", b"a"])                             # cached: the engine is not asked again
            self.assertEqual(len(sent), 1)
            self.assertEqual(v.encode([b"c"])[1], [10])
            self.assertEqual(len(sent), 2)
            self.assertEqual(list(v.dir.glob("*.img")), [])             # the temporary images are removed
            self.assertTrue(v.alive())
        finally:
            shutil.rmtree(v.dir, ignore_errors=True)

    def test_process_engine_enc_replies(self):
        import queue as q
        from serve.engine.process import ProcessEngine
        e = ProcessEngine.__new__(ProcessEngine)
        e.lines, e.batch, e.ended, e.unloaded = q.Queue(), 0, False, False
        e.proc = SimpleNamespace(poll=lambda: None)
        sent = []
        e._send = sent.append
        for line in ("ENC OK 64 8 8 12\n", "ENC OK 16 4 4 3\n"):
            e.lines.put(line)
        self.assertEqual(e.encode_images([("/a", "/a.sve"), ("/b", "/b.sve")]), ["OK 64 8 8 12", "OK 16 4 4 3"])
        self.assertEqual(sent, ["ENC /a /a.sve /b /b.sve"])
        e.lines.put("ENC OK 32 4 8 8\n")
        self.assertEqual(e.encode_images([(r"C:\Program Files\in.png", r"C:\Program Files\out.sve")], register=True), ["OK 32 4 8 8"])
        self.assertEqual(sent[-1], r'ENCM "C:\\Program Files\\in.png" "C:\\Program Files\\out.sve"')
        e.lines.put("ENC OK 2 4 8 8 0.5,1.5\n")
        self.assertEqual(e.encode_video(r"C:\Program Files\in.vid", r"C:\Program Files\out.part", "fps=4"), "OK 2 4 8 8 0.5,1.5")
        self.assertEqual(sent[-1], r'ENCV "C:\\Program Files\\in.vid" "C:\\Program Files\\out.part" fps=4')
        e.lines.put("ENC ERR cannot read the image /x\n")
        with self.assertRaisesRegex(ValueError, "cannot read the image /x"):
            e.encode_images([("/x", "/x.sve")])

    def test_vision_startup_item(self):
        from serve.engine.vision import vision_item
        self.assertIsNone(vision_item(None, {}))
        self.assertEqual(vision_item({"gpu": False, "mode": "cpu"}, {}), "vision=cpu")
        self.assertEqual(vision_item({"gpu": True, "mode": "1"}, {"gpu": "0,1"}), "vision=gpu1")
        self.assertEqual(vision_item({"gpu": True, "mode": "dynamic"}, {"gpu": "0,1"}), "vision=gpu0")

    def test_vision_device(self):
        from serve.engine.vision import child_env, vision_card, vision_env
        env = child_env({"gpu": "0,1"})
        pinned = vision_env(env, "2")                       # the sidecar's own card, in gpu's numbering
        self.assertEqual(pinned["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(pinned["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(vision_env(env, 2)["CUDA_VISIBLE_DEVICES"], "2")   # a number as well as a string
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")                # the engine's environment untouched
        self.assertIs(vision_env(env, "cpu"), env)                          # the other modes inherit it
        self.assertIs(vision_env(env, "dynamic"), env)
        self.assertIsNone(vision_card("off"))
        self.assertEqual(vision_card("3"), 3)

    def test_offload_gpu_cards_reach_the_engine_environment(self):
        from serve.engine.vision import child_env, offload_gpu_card
        base = {"gpu": "0", "args": ["--model", "m.basalt", "--vision", "--vision-gpu", "1"]}
        env = child_env(base)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(offload_gpu_card(base, "--vision-gpu"), 1)
        self.assertIsNone(offload_gpu_card(base, "--drafter-gpu"))
        # Both offload flags are gathered in order without repeating a card.
        both = {"gpu": "0", "args": ["--vision-gpu", "1", "--drafter-gpu", "3"]}
        self.assertEqual(child_env(both)["CUDA_VISIBLE_DEVICES"], "0,1,3")
        self.assertEqual(offload_gpu_card(both, "--drafter-gpu"), 3)
        same = {"gpu": "0", "args": ["--vision-gpu", "1", "--drafter-gpu", "1"]}
        self.assertEqual(child_env(same)["CUDA_VISIBLE_DEVICES"], "0,1")
        # A card already in gpu is not repeated; a different main card keeps its own position.
        listed = {"gpu": "2,1", "args": ["--drafter-gpu", "1"]}
        self.assertEqual(child_env(listed)["CUDA_VISIBLE_DEVICES"], "2,1")
        other = {"gpu": "2,1", "args": ["--vision-gpu", "3"]}
        self.assertEqual(child_env(other)["CUDA_VISIBLE_DEVICES"], "2,1,3")
        # Unset or negative flags leave the model's list alone.
        plain = {"gpu": "2", "args": ["--vision-gpu", "-1", "--drafter-gpu", "-1"]}
        self.assertEqual(child_env(plain)["CUDA_VISIBLE_DEVICES"], "2")
        self.assertIsNone(offload_gpu_card(plain, "--vision-gpu"))
        self.assertIsNone(offload_gpu_card({"gpu": "0", "args": []}, "--drafter-gpu"))
        # The last occurrence wins, as the engine parser decides.
        last = {"gpu": "0", "args": ["--vision-gpu", "1", "--vision-gpu", "2"]}
        self.assertEqual(child_env(last)["CUDA_VISIBLE_DEVICES"], "0,2")
        # /metrics watches the model's cards and the offload cards beside them, without repeating one.
        from serve.engine.vision import gpus_in_play
        self.assertEqual(gpus_in_play(both), [0, 1, 3])
        self.assertEqual(gpus_in_play(same), [0, 1])
        self.assertEqual(gpus_in_play({"gpu": "0", "gpu_smi": [0], "args": both["args"]}), [0, 1, 3])

    def test_inherited_flag_probe_stops_before_gpu_planning(self):
        from serve.engine.vision import flag_refused

        group = ["--kv-resident", "65536"]
        supported = mock.Mock(returncode=0, stderr="usage: basalt\n")
        refused = mock.Mock(returncode=2, stderr="basalt: error: unknown argument: --kv-resident\n")
        with mock.patch("subprocess.run", side_effect=[supported, refused]) as run:
            self.assertFalse(flag_refused("/x/basalt", "/qwen.basalt", group))
            self.assertTrue(flag_refused("/x/basalt", "/gemma.basalt", group))
        self.assertEqual([call.args[0] for call in run.call_args_list], [
            ["/x/basalt", "--model", "/qwen.basalt", "--gpu-plan", *group, "--help"],
            ["/x/basalt", "--model", "/gemma.basalt", "--gpu-plan", *group, "--help"],
        ])

    def test_model_plan(self):
        from serve.engine.vision import check_gpu, gpu_text, model_plan
        self.assertEqual(gpu_text([0, 1]), "0,1")
        self.assertEqual(gpu_text(1), "1")
        self.assertEqual(gpu_text(None), "")
        for good in ((None,), ("",), ("0",), ("1,0", "peer"), ([0, 1], "split"), ("all", "tensor"), ("all",), (0,), ("0,1", "peer", "3,1"),
                     ([0, 1], "split", [3, 1]), ("all", "peer", "1,1,1"), ("0,1", "pool"), ("all", "pool")):
            check_gpu(*good)
        texts = {("auto",): 'gpu "auto": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md',
                 ("a,b",): 'gpu "a,b": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md',
                 ("0,0",): 'gpu "0,0": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md',
                 ("-1",): 'gpu "-1": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md',
                 ("0,",): 'gpu "0,": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md',
                 ("0,1",): "gpu 0,1 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md",
                 ("0,1,2", None, "1,1,1"): "gpu 0,1,2 names 3 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md",
                 ("0,1", "auto"): 'gpu-mode "auto": expected peer, split, tensor or pool; see docs/configuration/gpus.md',
                 ("0", "pool"): 'gpu-mode pool: gpu names one card (gpu "0"); a mode needs two or more',
                 ("0,1", "pool", "1,1"): "gpu-share is unavailable with gpu-mode pool: each GPU runs a full replica",
                 ("0", "peer"): 'gpu-mode peer: gpu names one card (gpu "0"); a mode needs two or more',
                 (None, "split"): 'gpu-mode split: gpu names one card (gpu "0"); a mode needs two or more',
                 ("0", None, "1"): 'gpu-share: gpu names one card (gpu "0"); shares need two or more',
                 ("0,1", "peer", "3"): 'gpu-share "3": expected one positive number per card of gpu (2 cards), like 3,1',
                 ("0,1", "peer", "0,1"): 'gpu-share "0,1": expected one positive number per card of gpu (2 cards), like 3,1',
                 ("0,1", "peer", "a,b"): 'gpu-share "a,b": expected one positive number per card of gpu (2 cards), like 3,1',
                 ("all", "peer", "-1,1"): 'gpu-share "-1,1": expected one positive number per card of gpu, like 3,1'}
        for args, text in texts.items():
            with self.assertRaises(ValueError, msg=args) as e:
                check_gpu(*args)
            self.assertEqual(str(e.exception), text)
        ok = mock.Mock(returncode=0, stderr="",
                       stdout='{"devices":"1,0","cards":[{"smi":1},{"smi":0}],"notes":[],"warning":"","error":""}\n')
        with mock.patch("subprocess.run", return_value=ok) as run:
            self.assertEqual(model_plan("/x/basalt", "/m.basalt", "1,0", ["--kv", "int8"])["devices"], "1,0")
            self.assertEqual(run.call_args.args[0], ["/x/basalt", "--model", "/m.basalt", "--kv", "int8", "--gpu-plan", "--gpu", "1,0"])
            model_plan("/x/basalt", "/m.basalt", [1, 0], [], "peer", [3, 1])
            self.assertEqual(run.call_args.args[0], ["/x/basalt", "--model", "/m.basalt", "--gpu-plan", "--gpu", "1,0", "--gpu-mode", "peer",
                                                     "--gpu-share", "3,1"])
            model_plan("/x/basalt", "/m.basalt", None, [])
            self.assertEqual(run.call_args.args[0], ["/x/basalt", "--model", "/m.basalt", "--gpu-plan"])
        bad = mock.Mock(returncode=2, stderr="", stdout='{"devices":"","cards":[],"notes":[],"warning":"","error":"gpu 2: 2 GPUs are visible (0-1)"}')
        with mock.patch("subprocess.run", return_value=bad), self.assertRaisesRegex(ValueError, "2 GPUs are visible"):
            model_plan("/x/basalt", "/m.basalt", "2", [])
        refused = mock.Mock(returncode=2, stdout="", stderr="basalt: error: unknown argument: --kv\nusage: basalt\n")
        with mock.patch("subprocess.run", return_value=refused), self.assertRaisesRegex(ValueError, "unknown argument: --kv"):
            model_plan("/x/basalt", "/m.basalt", None, ["--kv", "int8"])
        with mock.patch("subprocess.run", side_effect=OSError), self.assertRaisesRegex(ValueError, "could not check"):
            model_plan("/x/basalt", "/m.basalt", "auto", [])

    def test_vision_modes(self):
        from serve.engine.vision import vision_mode
        for given, want in ((None, "off"), ("off", "off"), ("dynamic", "dynamic"), ("cpu", "cpu"),
                            ("2", "2"), (1, "1"), ("01", "1")):
            self.assertEqual(vision_mode(given), want)
        for bad in (True, False, "true", "false", "gpu", "on", "peer", "-1", "1.5", "٢", "²"):
            with self.assertRaisesRegex(ValueError, "vision: use one of off, dynamic, cpu or a GPU number"):
                vision_mode(bad)
