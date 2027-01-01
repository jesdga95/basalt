"""The Qwen4 dialect against the model's own reference (encoding_qwen4.py): the prompt of every request in the golden
file is the reference's byte for byte and token for token (message text is data there, so a control tag in it is text,
and the model's tokenizer reads each segment on its own, so no BPE piece spans two); the reply is parsed as the
reference parser reads it. Text only: no engine, no pack. Regenerate the golden file with tools/qwen4_golden.py."""
import json
import sys
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import TemplateRequestError, openai_to_messages
from serve.models import CHAT_PROTOCOL_KEY, dialect_for
from serve.models.qwen import Qwen
from serve.models.qwen4 import MARK, QWEN4_PROTOCOL, Qwen4, Qwen4Parser, Qwen4Template
from serve.models.qwen4_encoding import Qwen4ChatEncoder
from serve.prompt import PromptText
from serve.service import Service
from serve.tests.test_qwen4_dialect import controls
from serve.util.text import ByteTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import tokenizer as ST  # noqa: E402

GOLDEN = json.loads((Path(__file__).resolve().parent / "fixtures" / "qwen4_golden.json").read_text(encoding="utf-8"))


class Tok(ByteTokenizer):
    """One id per byte, and every control token one id."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
                "<|video_pad|>", "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>", "<think>", "</think>",
                "<tool_call>", "</tool_call>"]


def bpe():
    """A byte-level BPE with Qwen4's pre-tokenizer, every control token one id, and merges that join whitespace runs and
    a space with the letter after it: a BPE piece that crosses a segment boundary gets other ids."""
    letters = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    merges = ["Ċ Ċ", "Ġ Ġ", "Ġ Ċ", "ĠĠ Ġ"] + [f"Ġ {c}" for c in "abcdefghijklmnopqrstuvwxyz"]
    tokens = letters + [m.replace(" ", "") for m in merges] + Tok.SPECIALS
    return ST.Tokenizer(tokens, merges, [1] * (len(tokens) - len(Tok.SPECIALS)) + [3] * len(Tok.SPECIALS), pre="qwen4")


def service(tok=None):
    tok = tok or Tok()
    dialect = Qwen4()
    return Service(MockEngine(tok, "x", max_context=4096), tok, dialect.template(""), model_name="q4", dialect=dialect)


def reference_ids(tok, segments):
    """What the reference tokenizer does: each segment on its own, control tokens read only where it says so."""
    out = []
    for text, special in segments:
        out += tok.encode(text, parse_special=special)
    return out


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
                ids = PromptText(svc.tok, prompt, plain, cuts=cuts).ids()     # as the engine tokenizes the text
                self.assertEqual(ids, reference_ids(svc.tok, case["segments"]))

    def test_a_boundary_changes_the_ids(self):
        """Joined, the tool result's last newline and the one before `<|im_end|>` merge into one token."""
        svc, tok = service(bpe()), bpe()
        case = next(c for c in GOLDEN["render"] if c["name"] == "tool result ending in a newline")
        joined = tok.encode("".join(text for text, _ in case["segments"]), parse_special=True)
        self.assertNotEqual(joined, reference_ids(tok, case["segments"]))
        self.assertIn(tok.ids["ĊĊ"], joined)

    def test_the_cases_cover_what_the_reference_encodes(self):
        names = " ".join(c["name"] for c in GOLDEN["render"])
        for word in ("plain", "system", "reasoning", "tools", "parallel", "effort", "thinking", "image", "video", "control tokens",
                     "ending in a newline", "ending in spaces", "ending in a space"):
            self.assertIn(word, names)


class ReplyIdsTest(unittest.TestCase):
    """The reply is read by token id, as the reference parser reads it: a tag the model writes as ordinary text (prose
    about tool calling) is text; only its control token is the tag."""
    TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}]
    CALL = [("<tool_call>", True), ("\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n", False),
            ("</tool_call>", True)]

    def read(self, pieces, stream_tools=True, *, thinking=True):
        """The reply of `pieces` ((text, as control tokens)) run through the server: (reasoning, content, calls)."""
        svc = service(bpe())
        ids = [t for text, control in pieces for t in svc.tok.encode(text, parse_special=control)]
        svc.engine.script = svc.engine.scripts[0] = ids + svc.tok.encode("<|im_end|>", parse_special=True)
        evs = [ev for kind, ev in svc.run(svc.tok.encode("x"), thinking, self.TOOLS, 1024, {}, threading.Event(),
                                          stream_tools=stream_tools) if kind == "event"]
        return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])

    def test_thinking_off_does_not_guess_from_the_words_of_an_answer(self):
        text = "The user just said hello."
        self.assertEqual(self.read([(text, False)], thinking=False), ("", text, []))
        self.assertEqual(self.read([(text, False), ("</think>", True), ("Hello!", False)]),
                         (text, "Hello!", []))

    def test_tags_written_as_text_are_text(self):
        prose = "To call a tool, write <tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>."
        for stream_tools in (True, False):
            with self.subTest(stream_tools=stream_tools):
                self.assertEqual(self.read([("Explaining. </think> is the end.", False), ("</think>", True), (prose, False)],
                                           stream_tools), ("Explaining. </think> is the end.", prose, []))

    def test_control_tokens_are_the_tags(self):
        for stream_tools in (True, False):
            with self.subTest(stream_tools=stream_tools):
                self.assertEqual(self.read([("hm", False), ("</think>", True), ("Calling.", False)] + self.CALL, stream_tools),
                                 ("hm", "Calling.", [("f", {"a": "x"})]))

    def test_a_call_token_mid_line_while_thinking_is_reasoning_text(self):
        self.assertEqual(self.read([("hm ", False)] + self.CALL + [("</think>", True), ("done", False)]),
                         ("hm <tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>", "done", []))

    def test_a_call_token_on_its_own_line_while_thinking_is_a_call(self):
        # GH #1391: the turn ends on the call, and the server does not close the thinking and let the model call again
        for stream_tools in (True, False):
            with self.subTest(stream_tools=stream_tools):
                self.assertEqual(self.read([("hm\n", False)] + self.CALL, stream_tools), ("hm\n", "", [("f", {"a": "x"})]))

    def test_a_call_the_thinking_goes_on_after_is_thinking(self):
        call = "".join(text for text, _ in self.CALL)
        for stream_tools in (True, False):
            for more in ("\nNo, that is wrong.", " wait", "\n\n- or the other one\n"):
                with self.subTest(stream_tools=stream_tools, more=more):
                    self.assertEqual(self.read([("hm\n", False)] + self.CALL + [(more, False), ("</think>", True), ("done", False)],
                                               stream_tools), ("hm\n" + call + more, "done", []))

    def test_the_call_after_one_the_thinking_dropped_is_the_call(self):
        call = "".join(text for text, _ in self.CALL)
        self.assertEqual(self.read([("hm\n", False)] + self.CALL + [("\nno, again:\n", False)] + self.CALL + [("</think>", True)]),
                         ("hm\n" + call + "\nno, again:\n", "", [("f", {"a": "x"})]))

    def test_calls_in_a_row_that_end_the_thinking_are_all_calls(self):
        for end in ([("</think>", True), ("done", False)], []):
            with self.subTest(end=end):
                self.assertEqual(self.read([("hm\n", False)] + self.CALL + [("\n", False)] + self.CALL + [("\n", False)] + end),
                                 ("hm\n", "done" if end else "", [("f", {"a": "x"})] * 2))

    def test_a_call_the_token_cap_cuts_off_after_is_thinking(self):
        # what the thinking would have gone on with is not known
        call = "".join(MARK.get(text, text) for text, _ in self.CALL)
        for capped, calls in ((True, 0), (False, 1)):
            with self.subTest(capped=capped):
                p = Qwen4Parser(thinking=True, tools=self.TOOLS, stream_tools=False)
                evs = [e for ch in "hm\n" + call for e in p.feed(ch)] + p.finish(capped)
                self.assertEqual(sum(e.kind == "tool_call" for e in evs), calls)
                self.assertEqual({e.kind for e in evs}, {"reasoning", "tool_call"} if calls else {"reasoning"})

    def test_a_call_written_as_text_while_thinking_stays_thinking(self):
        call = "<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(self.read([("hm\n" + call + "\n", False), ("</think>", True), ("done", False)]),
                         ("hm\n" + call + "\n", "done", []))


class ControlsTest(unittest.TestCase):
    def render(self, **kw):
        return Qwen4Template().render([{"role": "user", "content": "x"}], **kw)

    def test_varying_the_token_cap_preserves_the_effort_prefix(self):
        def prompt(effort, cap):
            messages, tools, kwargs = openai_to_messages({
                "messages": [{"role": "system", "content": "stable instructions"},
                             {"role": "user", "content": "question"}],
                "reasoning_effort": effort, "reasoning_budget_tokens": cap,
            })
            return Qwen4Template().render_spans(messages, tools, **kwargs)

        high = prompt("high", 512)
        self.assertEqual(high, prompt("high", 8192))
        low = prompt("low", 512)
        self.assertNotEqual(high[0].split("stable instructions")[0], low[0].split("stable instructions")[0])

    def test_the_effort_the_encoder_names(self):
        for effort in ("xhigh", "high", "low", "off"):
            self.assertIn(f"Reasoning effort is set to {effort}.", self.render(reasoning_effort=effort))

    def test_thinking_off_closes_the_think_block(self):
        self.assertTrue(self.render(enable_thinking=False).endswith("<|im_start|>assistant\n<think></think>"))
        self.assertTrue(self.render(reasoning_effort="off").endswith("<think></think>"))
        self.assertTrue(self.render().endswith("<|im_start|>assistant\n<think>"))

    def test_conflicting_or_unknown_settings_are_request_errors(self):
        for kw in ({"enable_thinking": False, "reasoning_effort": "high"}, {"enable_thinking": True, "reasoning_effort": "off"},
                   {"reasoning_effort": "maximum"}, {"enable_thinking": "no"}, {"preserve_thinking": "no"}):
            with self.subTest(kw), self.assertRaises(TemplateRequestError):
                self.render(**kw)

    def test_a_refused_message_is_a_request_error(self):
        t = Qwen4Template()
        for messages in ([{"role": "wizard", "content": "x"}], [{"role": "user", "content": [{"type": "hologram"}]}]):
            with self.subTest(messages), self.assertRaises(TemplateRequestError):
                t.render(messages)

    def test_the_servers_levels_map_onto_the_encoders(self):
        d = Qwen4()
        self.assertEqual([d.effort_level(x) for x in ("low", "medium", "high", "xhigh", "max")],
                         ["low", "high", "high", "xhigh", "xhigh"])


class TerseTest(unittest.TestCase):
    """The terse block is opt-in (terse=True), appended to the last leading client system message (its own system turn
    after the effort/tools turn when none leads), as the Qwen Sharp template joins it: content trimmed, two newlines,
    the lead for the effort, the shared instructions."""

    def render(self, messages, **kw):
        return Qwen4Template().render(messages, **kw)

    def test_off_by_default(self):
        self.assertNotIn(Qwen4ChatEncoder.TERSE_INSTRUCTIONS, self.render([{"role": "user", "content": "x"}]))

    def test_verbatim_matches_the_sharp_v225_template(self):
        block = Qwen4ChatEncoder.TERSE_INSTRUCTIONS
        self.assertEqual(block, (
            "Never: open with preamble or pleasantries; restate the question; add filler transitions; hedge with "
            "niceties; or repeat a point you've already made.\n"
            "Always: keep essential steps, caveats, uncertainties, and specifics \u2014 never drop correctness or a "
            "needed warning for brevity. Keep the final answer lean. Use the least structure that conveys it "
            "(plain prose when short; lists or code only when they earn their place). If genuinely uncertain, say so "
            "and explain why \u2014 never omit uncertainty for the sake of brevity.\n"
            "If a user request is genuinely ambiguous, ask a sharp question, don't guess."))
        self.assertEqual(Qwen4ChatEncoder.TERSE_LEAD, "Answer directly, after thinking. Lead with the answer, then "
                         "only what it needs to be correct and usable.")
        self.assertEqual(Qwen4ChatEncoder.TERSE_LEAD_OFF, "Answer directly and concisely. Give the answer with only "
                         "what it needs to be correct and usable.")
        self.assertEqual(block.count("\u2014"), 2)             # the template's two em dashes
        self.assertNotIn("\u00e2", block)                      # no double-encoded glyphs
        self.assertEqual(Qwen4ChatEncoder.terse_text("high"), Qwen4ChatEncoder.TERSE_LEAD + "\n" + block)
        self.assertEqual(Qwen4ChatEncoder.terse_text("off"), Qwen4ChatEncoder.TERSE_LEAD_OFF + "\n" + block)

    def test_own_system_turn_after_the_effort_turn_when_no_system_leads(self):
        text = Qwen4ChatEncoder.terse_text("high")
        prompt = self.render([{"role": "user", "content": "x"}], terse=True)
        self.assertIn("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                      "<|im_start|>system\n" + text + "<|im_end|>\n<|im_start|>user\n", prompt)
        self.assertEqual(prompt.count(text), 1)

    def test_on_adds_the_terse_turn_to_the_default_prompt(self):
        text = Qwen4ChatEncoder.terse_text("high")
        off = self.render([{"role": "user", "content": "x"}])
        on = self.render([{"role": "user", "content": "x"}], terse=True)
        self.assertEqual(on, off.replace("<|im_start|>user\n",
                                         "<|im_start|>system\n" + text + "<|im_end|>\n<|im_start|>user\n", 1))

    def test_own_system_turn_follows_the_effort_and_tools_turn(self):
        text = Qwen4ChatEncoder.terse_text("high")
        tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}
        prompt = self.render([{"role": "user", "content": "x"}], tools=[tool], terse=True)
        effort, tools, block = (prompt.find("Reasoning effort is set to high."), prompt.find("# Tools"),
                                prompt.find(text))
        self.assertNotEqual(tools, -1)
        self.assertLess(effort, tools)
        self.assertLess(tools, block)              # the block is its own system turn, after the tools schema
        self.assertLess(block, prompt.find("<|im_start|>user"))
        self.assertIn("<|im_end|>\n<|im_start|>system\n" + text + "<|im_end|>\n<|im_start|>user\n", prompt)

    def test_goes_on_the_last_leading_system_message(self):
        text = Qwen4ChatEncoder.terse_text("high")
        prompt = self.render([{"role": "system", "content": "be brief"}, {"role": "user", "content": "x"}], terse=True)
        self.assertIn("be brief\n\n" + text, prompt)
        self.assertEqual(prompt.count(text), 1)
        self.assertLess(prompt.find("Reasoning effort is set to high."), prompt.find("be brief"))

    def test_leading_system_content_is_trimmed_before_the_block(self):
        text = Qwen4ChatEncoder.terse_text("high")
        prompt = self.render([{"role": "system", "content": "  be brief \n"}, {"role": "user", "content": "x"}],
                             terse=True)
        self.assertIn("<|im_start|>system\nbe brief\n\n" + text + "<|im_end|>\n", prompt)

    def test_list_system_content_is_trimmed_before_the_block(self):
        text = Qwen4ChatEncoder.terse_text("high")
        msg = [{"role": "system", "content": [{"type": "text", "text": "  be brief \n"}]},
               {"role": "user", "content": "x"}]
        self.assertIn("be brief\n\n" + text, self.render(msg, terse=True))

    def test_thinking_off_uses_the_off_lead(self):
        text = Qwen4ChatEncoder.terse_text("off")
        prompt = self.render([{"role": "user", "content": "x"}], enable_thinking=False, terse=True)
        self.assertIn("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                      "<|im_start|>system\n" + text + "<|im_end|>\n", prompt)
        self.assertNotIn(Qwen4ChatEncoder.TERSE_LEAD + "\n", prompt)

    def test_reasoning_effort_off_uses_the_off_lead(self):
        prompt = self.render([{"role": "user", "content": "x"}], reasoning_effort="off", terse=True)
        self.assertIn(Qwen4ChatEncoder.terse_text("off"), prompt)

    def test_thinking_on_uses_the_thinking_lead(self):
        for kw in ({}, {"reasoning_effort": "low"}, {"enable_thinking": True}, {"reasoning_effort": "xhigh"}):
            with self.subTest(kw=kw):
                prompt = self.render([{"role": "user", "content": "x"}], terse=True, **kw)
                self.assertIn(Qwen4ChatEncoder.terse_text("high"), prompt)
                self.assertNotIn(Qwen4ChatEncoder.TERSE_LEAD_OFF + "\n", prompt)


class GrammarTest(unittest.TestCase):
    TOOLS = {"kind": "tools", "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
             "tool_choice": "auto"}

    def sent(self, thinking, grammar):
        svc = service()
        list(svc.run(svc.tok.encode("x"), thinking, None, 4, {"_grammar": grammar} if grammar else None, threading.Event()))
        return (svc.engine.requests[-1][1] or {}).get("_grammar")

    def test_thinking_off_tells_the_grammar(self):
        """With thinking off the guard holds a tool or JSON grammar from the reply's first token and never lets a new
        <think> open; with thinking on it reads the prompt's open block."""
        for grammar in (self.TOOLS, {"kind": "json_schema", "schema": {"type": "object"}}):
            with self.subTest(grammar["kind"]):
                self.assertEqual(self.sent(False, grammar), dict(grammar, think=False))
                self.assertEqual(self.sent(True, grammar), grammar)

    def test_a_request_without_a_grammar_gets_none(self):
        self.assertIsNone(self.sent(False, None))


class SelectionTest(unittest.TestCase):
    def test_the_packs_protocol_picks_the_dialect(self):
        self.assertEqual(CHAT_PROTOCOL_KEY, "tokenizer.chat_protocol")
        self.assertIsInstance(dialect_for("qwen4exp", None, QWEN4_PROTOCOL), Qwen4)
        self.assertIsInstance(dialect_for("qwen4exp", "{{ x }}", QWEN4_PROTOCOL), Qwen4)
        self.assertNotIsInstance(dialect_for("qwen4exp", None, None), Qwen4)
        self.assertNotIsInstance(dialect_for("qwen4exp", None, "other"), Qwen4)
        self.assertIsInstance(dialect_for("qwen4exp", None, None), Qwen)

    def test_the_template_is_ignored_once_the_protocol_is_known(self):
        self.assertIsInstance(Qwen4().template("{{ broken"), Qwen4Template)


class ParseTest(unittest.TestCase):
    @staticmethod
    def events(case, cuts=()):
        p = Qwen4().parser(case["thinking"], case["tools"])
        text = controls(case["text"])     # the reference reads every tag in the golden replies as its control token
        events, last = [], 0
        for c in list(cuts) + [len(text)]:
            events += p.feed(text[last:c])
            last = c
        return events + p.finish()

    @classmethod
    def parse(cls, case, cuts=()):
        events = cls.events(case, cuts)
        calls = [{"name": e.call.name, "arguments": e.call.arguments} for e in events if e.kind == "tool_call"]
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content"), calls)

    @staticmethod
    def reply(text, thinking=True, **props):
        return {"text": text, "thinking": thinking, "tools": [{"name": "f", "parameters": {"type": "object", "properties": props}}]}

    def test_every_case_is_the_references_reading(self):
        for case in GOLDEN["parse"]:
            ref = case["reference"]
            if "error" in ref:
                continue
            with self.subTest(case["name"]):
                self.assertEqual(self.parse(case), (ref["reasoning_content"] or "", ref["content"] or "", ref["tool_calls"]))

    def test_a_reply_cut_anywhere_reads_the_same(self):
        for case in GOLDEN["parse"]:
            if "error" in case["reference"]:
                continue
            whole = self.parse(case)
            for step in (1, 2, 3, 7):
                with self.subTest(case["name"], step=step):
                    self.assertEqual(self.parse(case, range(step, len(controls(case["text"])), step)), whole)

    def test_streamed_arguments_add_up_to_the_call(self):
        case = next(c for c in GOLDEN["parse"] if c["name"] == "json values")
        for cuts in ((), range(3, len(controls(case["text"])), 5)):
            events = self.events(case, cuts)
            starts = [e.call.id for e in events if e.kind == "tool_start"]
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(len(starts), len(calls))
            for call in calls:
                streamed = "".join(e.text for e in events if e.kind == "tool_args" and e.call.id == call.id)
                self.assertEqual(json.loads(streamed), call.arguments)

    CALL = "<tool_call>\n<function=f>\n<parameter=a>\n{}\n</parameter>\n</function>\n</tool_call>"

    def test_a_declared_string_stays_text(self):
        # the reference reads every value as JSON when it can; the declared type is what tells 75001 the code from 75001 the number
        self.assertEqual(self.parse(self.reply("</think>" + self.CALL.format("75001"), a={"type": "string"}))[2],
                         [{"name": "f", "arguments": {"a": "75001"}}])
        self.assertEqual(self.parse(self.reply("</think>" + self.CALL.format("75001"), a={"type": "integer"}))[2],
                         [{"name": "f", "arguments": {"a": 75001}}])

    def test_text_after_a_call_is_kept(self):
        # the reference drops it
        r, c, calls = self.parse(self.reply("</think>" + self.CALL.format("1") + "\nAnd that is it.", a={}))
        self.assertEqual((c, len(calls)), ("And that is it.", 1))

    def test_a_call_inside_reasoning_is_a_call(self):
        # GH #1391: the thinking ends on the call, and the answer follows its </think>
        case = self.reply("hmm\n" + self.CALL.format("1") + "\n</think>done", a={})
        want = ("hmm\n", "done", [{"name": "f", "arguments": {"a": 1}}])
        self.assertEqual(self.parse(case), want)
        self.assertEqual(self.parse(case, range(1, len(controls(case["text"])))), want)

    def test_a_call_inside_reasoning_then_its_end(self):
        case = self.reply("hmm\n" + self.CALL.format("1") + "</think>", a={})
        for cuts in ((), range(1, len(controls(case["text"])))):
            self.assertEqual(self.parse(case, cuts), ("hmm\n", "", [{"name": "f", "arguments": {"a": 1}}]))

    def test_a_call_inside_reasoning_reads_back_from_history(self):
        # the turn as parsed goes back in history and the encoder writes it as the template does (the call after the
        # answer, the reasoning without its last line break): that turn reads as the same reasoning, answer and call
        case = self.reply("hmm\n" + self.CALL.format("1") + "\n</think>done", a={})
        r, c, calls = self.parse(case)
        turn = {"role": "assistant", "content": c, "reasoning_content": r,
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": x["name"], "arguments": json.dumps(x["arguments"])}} for x in calls]}
        tools = [{"type": "function", "function": t} for t in case["tools"]]
        prompt = Qwen4Template().render([{"role": "user", "content": "x"}, turn], tools, add_generation_prompt=False)
        written = prompt[prompt.rindex("<|im_start|>assistant\n<think>") + len("<|im_start|>assistant\n<think>"):
                         prompt.rindex("<|im_end|>")]
        self.assertEqual(written, "hmm</think>done" + self.CALL.format("1"))
        self.assertEqual(self.parse(dict(case, text=written)), (r.rstrip("\n"), c, calls))

    def test_a_reply_that_never_closes_is_kept_as_text(self):
        # the reference raises on a reply missing its </think> or its </tool_call>; the server answers with what came
        self.assertEqual(self.parse(self.reply("still thinking")), ("still thinking", "", []))
        self.assertEqual(self.parse(self.reply("still thinking", thinking=False)), ("", "still thinking", []))


if __name__ == "__main__":
    unittest.main()
