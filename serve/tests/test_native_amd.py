"""Opt-in HTTP checks with one resident AMD Qwen4 worker and the local split GGUF."""
import json
import os
import time
import unittest
from contextlib import contextmanager
from http.client import HTTPConnection
from threading import Event

from serve.handler import serve

OPENAI = "/v1/chat/completions"
ANTHROPIC = "/v1/messages"
FIRST = [{"role": "user", "content": "Capital of France? One word."}]


@unittest.skipUnless(os.environ.get("ANDESITE_NATIVE_EXE") and os.environ.get("ANDESITE_NATIVE_SHARD"),
                     "requires a local native AMD worker and Qwen4 GGUF")
class NativeServing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from serve.native_amd import native_service

        cls.svc = native_service(os.environ["ANDESITE_NATIVE_EXE"], os.environ["ANDESITE_NATIVE_SHARD"],
                                 os.environ.get("ANDESITE_NATIVE_SHADERS") or None,
                                 draft=os.environ.get("ANDESITE_NATIVE_DRAFT") == "1")
        cls.addClassCleanup(cls.svc.engine.close)
        server = serve(cls.svc, port=0)
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)
        cls.port = server.server_port

    @contextmanager
    def post(self, path, messages, stream=False, cap=2):
        opts = {"enable_thinking": False} if path == OPENAI else {"thinking": {"type": "disabled"}}
        req = dict(model=self.svc.model, messages=messages, max_tokens=cap, temperature=0, stream=stream, **opts)
        conn = HTTPConnection("127.0.0.1", self.port, timeout=180)
        try:
            conn.request("POST", path, json.dumps(req), {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                if response.status != 200:
                    self.fail(f"{path} HTTP {response.status} {response.read()!r}")
                if stream:
                    self.assertIn("text/event-stream", response.getheader("Content-Type"))
                yield response
        finally:
            conn.close()

    def events(self, response):
        for line in response:
            if line.startswith(b"data: "):
                data = line[6:].strip()
                event = "[DONE]" if data == b"[DONE]" else json.loads(data)
                self.assertNotIn("error", event, event)
                yield event

    def first_turn(self, path):
        with self.post(path, FIRST, cap=1) as response:
            reply = json.load(response)
        if path == OPENAI:
            self.assertEqual(reply["usage"]["completion_tokens"], 1)
            text = reply["choices"][0]["message"]["content"]
        else:
            self.assertEqual(reply["usage"]["output_tokens"], 1)
            text = reply["content"][0]["text"]
        self.assertTrue(text.strip(), reply)
        return text

    def next_turn(self, path, messages):
        with self.post(path, messages, stream=True) as response:
            events = list(self.events(response))
        if path == OPENAI:
            self.assertEqual(events[-1], "[DONE]")
            choices = [event["choices"][0] for event in events[:-1] if event["choices"]]
            self.assertIn(choices[-1]["finish_reason"], ("stop", "length"))
            text = "".join(choice["delta"].get("content") or "" for choice in choices)
        else:
            self.assertEqual(events[0]["type"], "message_start")
            self.assertEqual(events[-1]["type"], "message_stop")
            self.assertEqual(events[-2]["type"], "message_delta")
            self.assertIn(events[-2]["delta"]["stop_reason"], ("end_turn", "max_tokens"))
            text = "".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta")
        self.assertTrue(text.strip(), events)
        return text

    def test_conversation(self):
        turns = []
        for path in (OPENAI, ANTHROPIC):
            first = self.first_turn(path)
            prompt = self.svc.engine.last["prompt_tokens"]
            messages = FIRST + [{"role": "assistant", "content": first}, {"role": "user", "content": "And Germany?"}]
            second = self.next_turn(path, messages)
            reused = self.svc.engine.last["reused"]
            self.assertGreater(prompt, 0)
            self.assertGreaterEqual(reused, prompt)
            self.assertLess(reused, self.svc.engine.last["prompt_tokens"])
            print(f"{path} first={first!r} streamed={second!r} reused={reused}", flush=True)
            turns.append((first, second))
        self.assertEqual(turns[0], turns[1])

    def test_disconnect(self):
        engine = self.svc.engine
        before = engine.cancelled
        with self.post(OPENAI, [{"role": "user", "content": "Count to 100."}], stream=True, cap=64) as response:
            for event in self.events(response):
                if event != "[DONE]" and event["choices"][0]["delta"].get("content"):
                    break
            else:
                self.fail("stream finished before a token arrived")
        deadline = time.monotonic() + 30
        while engine.cancelled == before and time.monotonic() < deadline:
            time.sleep(.05)
        self.assertEqual(engine.cancelled, before + 1)
        text = self.first_turn(OPENAI)
        self.assertEqual(engine.last["reused"], 0)
        print(f"disconnected={engine.cancelled - before} recovery={text!r}", flush=True)

    def test_prompt_chunks(self):
        # Frozen single-row worker predictions for the M13 repeated prompt.
        # Cover a partial chunk, prefix extension and a reset after 64 positions.
        engine = self.svc.engine
        tokens = [760, 6511, 314, 9338, 369] * 13

        def predict(n, count):
            return [t for t in engine.generate(tokens[:n], count, {}, Event()) if t is not None]

        self.assertEqual(predict(16, 1), [6511])
        self.assertEqual(predict(64, 4), [369, 760, 6511, 314])
        self.assertEqual(engine.last["reused"], 16)
        self.assertEqual(predict(5, 4), [11751, 13, 561, 6511])
        self.assertEqual(engine.last["reused"], 0)

    def test_cancel_prefill(self):
        # Close the Anthropic stream while a long prompt is being evaluated.
        engine = self.svc.engine
        before = engine.cancelled
        with self.post(ANTHROPIC, [{"role": "user", "content": "hello " * 512}], stream=True) as response:
            self.assertEqual(next(self.events(response))["type"], "message_start")
            time.sleep(.5)
        deadline = time.monotonic() + 15
        while engine.cancelled == before and time.monotonic() < deadline:
            time.sleep(.05)
        self.assertEqual(engine.cancelled, before + 1)
        self.assertEqual(engine.last["generated"], 0)
        self.assertGreater(engine.last["prompt_tokens"], 500)
        print(f"cancelled during prefill of {engine.last['prompt_tokens']} tokens", flush=True)
