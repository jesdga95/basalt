"""thinking_temperature: the reply thinks at it and answers at `temperature`. The first answer token ends the pass
and the next one extends what the engine holds, so the answer runs at its own temperature without a second read of
the prompt. Nothing changes when the field is absent, equals `temperature`, or thinking is off."""
import http.client
import json
import threading
import unittest
from pathlib import Path

from serve.config import build_parser, checked_sampling, model_settings, sampling_defaults_from_config
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 2048


class PhaseEngine(MockEngine):
    """Thinks THOUGHT, closes and answers, continuing a pass that extends the reply (the server's passes do). Each
    pass records its sampling's temperature. `stop_soon` ends the pass at a window's end with its tokens out, as the
    real engine's does; without it the server stops the pass itself."""
    THOUGHT = "Weighing each option in turn. " * 8
    ANSWER = "The answer is 4."
    WINDOW = 5

    def __init__(self, tok, soft=True):
        super().__init__(tok, "x", max_context=CTX)
        self.temps = []
        self.soft = soft

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        self.temps.append((sampling or {}).get("temperature"))
        text = self.tok.decode(list(ids))
        if text.endswith("</think>\n\n"):
            out = self.ANSWER
        else:
            said = text.split("<think>\n")[-1] if "<think>\n" in text else ""
            full = self.THOUGHT + "</think>\n\n" + self.ANSWER
            out = full[len(said):] if full.startswith(said) else full
        toks = (self.tok.encode(out) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]
        soft = stop_soon if self.soft else None
        for w in range(0, len(toks), self.WINDOW):
            window = toks[w:w + self.WINDOW]
            for t in window:
                if cancel.is_set():
                    return
                yield t
            if soft is not None and soft.is_set():
                return


class HardEngine(PhaseEngine):
    """The same engine without `stop_soon`: the server stops the pass itself."""
    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield from PhaseEngine.generate(self, ids, max_new, sampling, cancel, embeddings, session)


class ThinkingTemperature(unittest.TestCase):
    def start(self, engine):
        tok = ByteTokenizer()
        self.engine = engine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def chat(self, **kw):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
        try:
            body = {"model": "basalt", "messages": [{"role": "user", "content": "two plus two?"}], **kw}
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read().decode())
        finally:
            c.close()

    def test_the_thinking_pass_runs_at_its_own_temperature(self):
        self.start(PhaseEngine)
        self.svc.answer_room = 0                          # no budget: the model closes its thinking itself
        code, b = self.chat(max_tokens=300, temperature=0.3, thinking_temperature=1.2)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.temps, [1.2, 0.3], "the thinking pass, then the answer pass")
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["content"], PhaseEngine.ANSWER)
        self.assertTrue(msg.get("reasoning_content", "").startswith("Weighing"))

    def test_an_engine_without_stop_soon_switches_the_same_way(self):
        self.start(HardEngine)
        self.svc.answer_room = 0
        code, b = self.chat(max_tokens=300, temperature=0.3, thinking_temperature=1.2)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.temps, [1.2, 0.3])
        self.assertEqual(b["choices"][0]["message"]["content"], PhaseEngine.ANSWER)

    def test_a_budget_close_continues_at_the_answer_temperature(self):
        self.start(PhaseEngine)
        code, b = self.chat(max_tokens=300, temperature=0.3, thinking_temperature=1.2, reasoning_budget_tokens=20)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.temps, [1.2, 0.3])
        self.assertEqual(b["choices"][0]["message"]["content"], PhaseEngine.ANSWER)

    def test_thinking_off_keeps_one_temperature(self):
        self.start(PhaseEngine)
        code, b = self.chat(max_tokens=300, temperature=0.3, thinking_temperature=1.2,
                            chat_template_kwargs={"enable_thinking": False})
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.temps, [0.3])
        self.assertEqual(b["choices"][0]["message"]["content"], PhaseEngine.ANSWER)

    def test_equal_temperatures_keep_one_pass(self):
        self.start(PhaseEngine)
        self.svc.answer_room = 0                          # no budget: the reply is one pass either way
        code, b = self.chat(max_tokens=300, temperature=0.7, thinking_temperature=0.7)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.temps, [0.7])

    def test_the_field_absent_changes_nothing(self):
        self.start(PhaseEngine)
        self.svc.answer_room = 0
        code, b = self.chat(max_tokens=300, temperature=0.7)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.temps, [0.7])

    def test_a_bad_value_is_a_400(self):
        self.start(PhaseEngine)
        for bad in (-1, "x", True):
            with self.subTest(bad=bad):
                code, b = self.chat(temperature=0.3, thinking_temperature=bad)
                self.assertEqual(code, 400, b)
                self.assertIn("thinking_temperature", b["error"]["message"])

    def test_the_engine_line_carries_no_thinking_temperature(self):
        from serve.engine.process import ProcessEngine
        keys = ProcessEngine.sampling_keys({"temperature": 1.2, "thinking_temperature": 0.9})
        self.assertIn("temperature=1.2", keys)
        self.assertNotIn("thinking", keys)

    def test_it_validates_like_temperature_everywhere(self):
        self.assertIsNone(checked_sampling({}))                       # absent: fine
        checked_sampling({"thinking_temperature": 0})                 # greedy thinking: fine
        with self.assertRaises(ValueError):
            checked_sampling({"thinking_temperature": -0.5})
        self.assertEqual(sampling_defaults_from_config({"sampling": {"thinking_temperature": 1.2}}),
                         {"thinking_temperature": 1.2})

    def test_the_launch_option_and_a_model_entry_set_the_default(self):
        a = model_settings(build_parser(), ["--thinking-temperature", "1.2"])[0][0]
        self.assertEqual(a.sampling_launch["thinking_temperature"], 1.2)
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"version": 2, "models": [{"model": "m.basalt", "thinking-temperature": 1.2}]}, f)
            f.flush()
            a = model_settings(build_parser(), ["--config", f.name])[0][0]
        self.assertEqual(a.sampling_launch["thinking_temperature"], 1.2)


if __name__ == "__main__":
    unittest.main()