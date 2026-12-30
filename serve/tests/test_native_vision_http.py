"""Opt-in native HTTP image tests with a local GGUF projector and fixtures."""
import base64
import json
import os
import time
import unittest
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

from serve.handler import serve
from serve.native_amd import native_service


@unittest.skipUnless(all(os.getenv(f"ANDESITE_NATIVE_{key}") for key in
                         ("EXE", "SHARD", "PROJECTOR", "VISION_HTTP_FIXTURES")),
                     "requires native worker, split GGUF, projector and vision fixtures")
class NativeVisionHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = Path(os.environ["ANDESITE_NATIVE_VISION_HTTP_FIXTURES"])
        cls.app = native_service(os.environ["ANDESITE_NATIVE_EXE"], os.environ["ANDESITE_NATIVE_SHARD"],
                                 os.getenv("ANDESITE_NATIVE_SHADERS") or None,
                                 projector=os.environ["ANDESITE_NATIVE_PROJECTOR"])
        cls.addClassCleanup(cls.app.vision.close)
        cls.addClassCleanup(cls.app.engine.close)
        server = serve(cls.app, port=0)
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)
        cls.port = server.server_port

    def image(self, api, name):
        media = "image/jpeg" if name.endswith(".jpg") else "image/png"
        data = base64.b64encode((self.fixtures / name).read_bytes()).decode("ascii")
        if api == "openai":
            return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}
        return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}

    @contextmanager
    def post(self, api, text, *, images=(), stream=False, cap=12):
        openai = api == "openai"
        path = "/v1/chat/completions" if openai else "/v1/messages"
        thinking = {"enable_thinking": False} if openai else {"thinking": {"type": "disabled"}}
        content = [*images, {"type": "text", "text": text}]
        request = dict(model=self.app.model, messages=[{"role": "user", "content": content}],
                       max_tokens=cap, temperature=0, stream=stream, **thinking)
        client = HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            client.request("POST", path, json.dumps(request), {"Content-Type": "application/json"})
            with client.getresponse() as response:
                yield response
        finally:
            client.close()

    def events(self, response):
        self.assertEqual(response.status, 200)
        self.assertIn("text/event-stream", response.getheader("Content-Type"))
        for line in response:
            if line.startswith(b"data: "):
                payload = line[6:].strip()
                yield "[DONE]" if payload == b"[DONE]" else json.loads(payload)

    def answer(self, api, question, name=None):
        images = [self.image(api, name)] if name else []
        with self.post(api, question, images=images) as response:
            self.assertEqual(response.status, 200)
            reply = json.load(response)
        if api == "openai":
            if images:
                self.assertGreater(reply["usage"]["prompt_tokens"], 64)
            return reply["choices"][0]["message"]["content"]
        if images:
            self.assertGreater(reply["usage"]["input_tokens"], 64)
        return reply["content"][0]["text"]

    def test_spatial_stream_and_image_replacement(self):
        for name, color in (("left.jpg", "red"), ("blue-left.png", "blue")):
            with self.post("openai", "What color is on the left? Answer with one color word.",
                           images=[self.image("openai", name)], stream=True) as response:
                events = list(self.events(response))
            self.assertEqual(events[-1], "[DONE]")
            answer = "".join(e["choices"][0]["delta"].get("content") or "" for e in events[:-1] if e["choices"])
            print(name, repr(answer), flush=True)
            self.assertTrue(answer.strip().lower().startswith(color), answer)
            self.assertEqual(self.app.engine.last["reused"], 0)

    def test_photographs(self):
        for api, photo, animal in (("openai", "cat.jpg", "cat"), ("anthropic", "dog.jpg", "dog")):
            answer = self.answer(api, "What animal is in this photograph? Answer with one word.", photo)
            print(photo, repr(answer), flush=True)
            self.assertRegex(answer.lower(), rf"^\s*(?:an? |the )?{animal}\b")

    def test_ocr(self):
        for api, name, expected in (("openai", "ocr-word.png", "QUARTZ"), ("anthropic", "ocr-code.png", "271")):
            answer = self.answer(api, "Transcribe the visible text exactly. Output only the text.", name)
            print(name, repr(answer), flush=True)
            self.assertEqual(answer.strip(), expected)

    def test_invalid_images(self):
        image = self.image("openai", "left.jpg")
        with self.post("openai", "Describe both images.", images=[image, image]) as response:
            self.assertEqual(response.status, 400)
            self.assertIn("one image", response.read().decode())
        malformed = {"type": "image_url", "image_url": {"url": "data:image/png;base64,bm90IGFuIGltYWdl"}}
        with self.post("openai", "Describe this image.", images=[malformed]) as response:
            self.assertEqual(response.status, 400)
        with self.post("openai", " hello" * (self.app.engine.max_context - 32), images=[image]) as response:
            self.assertEqual(response.status, 400)
            self.assertIn("context", response.read().decode().lower())
        self.assertIn("paris", self.answer("openai", "Capital of France? One word.").lower())

    def test_disconnect_and_text_recovery(self):
        engine = self.app.engine
        before = engine.cancelled
        with self.post("anthropic", "Describe the image in exhaustive detail.",
                       images=[self.image("anthropic", "cat.jpg")], stream=True, cap=128) as response:
            for event in self.events(response):
                if event.get("type") == "content_block_delta":
                    break
            else:
                self.fail("image stream produced no token")
        deadline = time.monotonic() + 15
        while engine.cancelled == before and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(engine.cancelled, before + 1)
        self.assertIn("paris", self.answer("openai", "Capital of France? One word.").lower())
        self.assertEqual(engine.last["reused"], 0)
