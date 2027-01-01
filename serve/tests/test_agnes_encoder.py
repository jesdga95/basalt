"""The Agnes-3.1-Flash dialect against the model's own reference (encoding_agnes_moe.py): every prompt in the golden file
is the reference's byte for byte and token for token, the reply is parsed as Qwen4's reference parser reads it, and
Qwen4's own dialect is unchanged. Text only: no engine, no pack. Regenerate the golden with tools/agnes_golden.py."""
import json
import sys
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import TemplateRequestError, openai_to_messages
from serve.models import CHAT_PROTOCOL_KEY, chat_protocol, dialect_for
from serve.models.agnes import AGNES_PROTOCOL, Agnes, AgnesChatEncoder
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4, Qwen4Template
from serve.prompt import PromptText
from serve.service import Service
from serve.tests.test_qwen4_dialect import controls
from serve.tests.test_qwen4_encoder import bpe, reference_ids
from serve.util.text import ByteTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import qwen4_golden as Q  # noqa: E402

GOLDEN = json.loads((Path(__file__).resolve().parent / "fixtures" / "agnes_golden.json").read_text(encoding="utf-8"))
QWEN4_GOLDEN = json.loads((Path(__file__).resolve().parent / "fixtures" / "qwen4_golden.json").read_text(encoding="utf-8"))
IDENTITY = AgnesChatEncoder.IDENTITY_SYSTEM


def service(tok=None, dialect=None):
    tok = tok or ByteTokenizer()
    dialect = dialect or Agnes()
    return Service(MockEngine(tok, "x", max_context=4096), tok, dialect.template(""), model_name="agnes", dialect=dialect)


class PromptTest(unittest.TestCase):
    def test_every_case_is_the_references_prompt(self):
        svc = service(bpe())
        for case in GOLDEN["render"]:
            with self.subTest(case["name"]):
                req = case["request"]
                messages, tools, kwargs = openai_to_messages(req)
                want = "".join(text for text, _ in case["segments"])
                kwargs = svc.thinking_kwargs(kwargs)
                if not case["generation_prompt"]:
                    kwargs = dict(kwargs, add_generation_prompt=False)
                prompt, plain, cuts = svc.render_text(messages, tools, kwargs)
                self.assertEqual(prompt, want)
                ids = PromptText(svc.tok, prompt, plain, cuts=cuts).ids()
                self.assertEqual(ids, reference_ids(svc.tok, case["segments"]))

    def test_the_cases_cover_the_identity_effort_and_tools(self):
        names = " ".join(c["name"] for c in GOLDEN["render"])
        for word in ("identity", "effort medium", "effort xhigh", "effort none", "tools", "tool", "parallel", "thinking off",
                     "control tokens", "image", "video"):
            self.assertIn(word, names)
        self.assertTrue({c[0] for c in Q.RENDER} <= {c["name"] for c in GOLDEN["render"]})

    def test_the_identity_turn_follows_the_effort_turn(self):
        self.assertTrue(IDENTITY.startswith("You are Agnes 3.1 Flash, a language model developed by Sapiens AI."))
        prompt = service().render_text([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "x"}], None, {})[0]
        effort, identity, client = (prompt.find("Reasoning effort is set to xhigh."), prompt.find(IDENTITY), prompt.find("Be brief."))
        self.assertLess(effort, identity)
        self.assertLess(identity, client)
        self.assertIn("<|im_end|>\n<|im_start|>system\n" + IDENTITY + "<|im_end|>\n<|im_start|>system\nBe brief.", prompt)

    def test_thinking_off_keeps_the_identity_turn(self):
        svc = service()
        for kwargs in ({"reasoning_effort": "off"}, {"enable_thinking": False}):
            with self.subTest(kwargs):
                prompt = svc.render_text([{"role": "user", "content": "x"}], None, kwargs)[0]
                self.assertIn("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\n"
                              + IDENTITY + "<|im_end|>\n", prompt)
                self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think></think>"))

    def test_medium_is_instructed_as_high_and_xhigh_is_the_default(self):
        t = Agnes().template("")
        default = t.render([{"role": "user", "content": "x"}])
        self.assertIn("Reasoning effort is set to xhigh.", default)
        self.assertEqual(t.render([{"role": "user", "content": "x"}], reasoning_effort="xhigh"), default)
        medium = t.render([{"role": "user", "content": "x"}], reasoning_effort="medium")
        high = t.render([{"role": "user", "content": "x"}], reasoning_effort="high")
        self.assertEqual(medium, high)                      # the reference instructs medium as high
        self.assertEqual(t.render([{"role": "user", "content": "x"}], reasoning_effort="low").count("set to low."), 1)

    def test_conflicting_or_unknown_settings_are_request_errors(self):
        t = Agnes().template("")
        for kw in ({"enable_thinking": False, "reasoning_effort": "high"}, {"reasoning_effort": "maximum"},
                   {"enable_thinking": "no"}, {"preserve_thinking": "no"}):
            with self.subTest(kw), self.assertRaises(TemplateRequestError):
                t.render([{"role": "user", "content": "x"}], **kw)

    def test_the_encoder_refuses_a_bad_message(self):
        with self.assertRaises(TemplateRequestError):
            Agnes().template("").render([{"role": "wizard", "content": "x"}])


class ControlsTest(unittest.TestCase):
    def test_the_servers_levels_map_onto_the_encoders(self):
        d = Agnes()
        self.assertEqual([d.effort_level(x) for x in ("low", "medium", "high", "xhigh", "max")],
                         ["low", "medium", "high", "xhigh", "xhigh"])
        self.assertEqual(AgnesChatEncoder.normalize_thinking_controls(), "xhigh")
        self.assertEqual(AgnesChatEncoder.normalize_thinking_controls(True, "medium"), "medium")
        self.assertEqual(AgnesChatEncoder.REASONING_INSTRUCTIONS["medium"], "Reasoning effort is set to high.")

    def test_the_effort_tiers_read_from_the_template(self):
        svc = service()
        self.assertEqual(svc.supported_efforts(), ["xhigh", "high", "low", "none"])
        self.assertEqual(svc.default_effort(), "xhigh")
        qwen4 = service(dialect=Qwen4())
        self.assertEqual(qwen4.supported_efforts(), ["xhigh", "high", "low", "none"])
        self.assertEqual(qwen4.default_effort(), "high")           # Qwen4 unchanged

    def test_no_terse_block(self):
        self.assertFalse(Agnes.terse_block)
        with self.assertRaises(TemplateRequestError):
            Agnes().template("").render([{"role": "user", "content": "x"}], terse=True)
        self.assertTrue(Qwen4().terse_block)


class SelectionTest(unittest.TestCase):
    def test_the_packs_protocol_picks_the_dialect(self):
        self.assertEqual(CHAT_PROTOCOL_KEY, "tokenizer.chat_protocol")
        self.assertIsInstance(dialect_for("qwen4exp", None, AGNES_PROTOCOL), Agnes)
        self.assertIsInstance(dialect_for("qwen4exp", "{{ broken", AGNES_PROTOCOL), Agnes)
        self.assertIsInstance(dialect_for("qwen4exp", None, "qwen4"), Qwen4)
        self.assertNotIsInstance(dialect_for("qwen4exp", None, "qwen4"), Agnes)
        self.assertIsInstance(dialect_for("qwen4exp", None, None), Qwen)
        self.assertEqual(chat_protocol({CHAT_PROTOCOL_KEY: AGNES_PROTOCOL}), AGNES_PROTOCOL)
        self.assertIsInstance(Agnes(), Qwen4)

    def test_the_qwen4_dialect_is_unchanged(self):
        """Qwen4's own prompt: effort `high` by default, no identity turn, the terse block still available."""
        prompt = Qwen4Template().render([{"role": "user", "content": "x"}])
        self.assertIn("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n", prompt)
        self.assertNotIn(IDENTITY, prompt)
        self.assertNotEqual(Qwen4Template().render([{"role": "user", "content": "x"}], terse=True), prompt)
        for case in QWEN4_GOLDEN["render"]:
            with self.subTest(case["name"]):
                svc = service(bpe(), Qwen4())
                messages, tools, kwargs = openai_to_messages(case["request"])
                kwargs = svc.thinking_kwargs(kwargs)
                if not case["generation_prompt"]:
                    kwargs = dict(kwargs, add_generation_prompt=False)
                prompt, plain, cuts = svc.render_text(messages, tools, kwargs)
                self.assertEqual(prompt, "".join(text for text, _ in case["segments"]))
                self.assertEqual(PromptText(svc.tok, prompt, plain, cuts=cuts).ids(),
                                 reference_ids(svc.tok, case["segments"]))


class ParseTest(unittest.TestCase):
    """Agnes's reply parser is Qwen4's: the reference parser reads the golden replies the same way."""

    @staticmethod
    def parse(case):
        p = Agnes().parser(case["thinking"], case["tools"])
        events = p.feed(controls(case["text"])) + p.finish()
        calls = [{"name": e.call.name, "arguments": e.call.arguments} for e in events if e.kind == "tool_call"]
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content"), calls)

    def test_every_case_is_the_references_reading(self):
        for case in GOLDEN["parse"]:
            ref = case["reference"]
            if "error" in ref:
                continue
            with self.subTest(case["name"]):
                self.assertEqual(self.parse(case), (ref["reasoning_content"] or "", ref["content"] or "", ref["tool_calls"]))


if __name__ == "__main__":
    unittest.main()
