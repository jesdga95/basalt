"""A call tag written as text: a `</tool_call>`, `</parameter>` or `</function>` inside a parameter value (code being
written) does not end the call, and prose that quotes `<tool_call>` stays prose. Every case is read whole and one
character at a time, with thinking off and after a thinking block, by Qwen4's parser (the call's own tags and the
thinking's end as control tokens, the rest as text) and Qwen's."""
import unittest

from serve.models.qwen import Qwen
from serve.models.qwen4 import MARK, Qwen4

OPEN, CLOSE, THINK = "\x00open\x00", "\x00close\x00", "\x00think\x00"   # a call's own tags and the thinking's end

TOOLS = [{"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                                "content": {"type": "string"}}}},
         {"name": "run", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]


def call(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"{OPEN}\n<function={name}>\n{body}</function>\n{CLOSE}"


def written(content, path="a.py", lead=""):
    """A reply that writes `content` to a file: (text, calls, answer text)."""
    return lead + call("write_file", path=path, content=content), [("write_file", {"path": path, "content": content})], \
        lead.strip()


VALUES = {
    "a call close in the value": 's = "</tool_call>"\nprint(s)',
    "a parameter close in the value": 'end = "</parameter>"\nx = 1',
    "a parameter close on its own line": "a\n</parameter>\nb",
    "a function close in the value": 'print("</function>")',
    "a whole call close in the value": 'expected = """\n</parameter>\n</function>\n</tool_call>\n"""\nassert parse(x) == expected',
    "a call open and close in the value": 'x = "<tool_call>"\ny = "</tool_call>"',
}

PROSE = {
    "inline code": "To call a tool the model writes `<tool_call>` and then the function.",
    "mid-sentence": "The model emits <tool_call> when it wants a tool, then stops.",
    "on its own line": "The format starts with\n<tool_call>\nand ends with </tool_call>.",
    "a fenced example": "Example:\n```\n<tool_call>\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n</function>\n"
                        "</tool_call>\n```\nThat is the format.",
}


class ToolTagsInText(unittest.TestCase):
    DIALECTS = (("qwen4", Qwen4(), {OPEN: MARK["<tool_call>"], CLOSE: MARK["</tool_call>"], THINK: MARK["</think>"]}),
                ("qwen", Qwen(), {OPEN: "<tool_call>", CLOSE: "</tool_call>", THINK: "\n</think>\n\n"}))

    def read(self, dialect, thinking, text, chars, tags):
        for placeholder, tag in tags.items():
            text = text.replace(placeholder, tag)
        p = dialect.parser(thinking, TOOLS)
        events = []
        for piece in (list(text) if chars else [text]):
            events += p.feed(piece)
        events += p.finish()
        calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
        return calls, "".join(e.text for e in events if e.kind == "content").strip()

    def check(self, text, calls, answer):
        for name, dialect, tags in self.DIALECTS:
            for thinking in (False, True):
                reply = ("Thinking it over." + THINK if thinking else "") + text
                for chars in (False, True):
                    with self.subTest(dialect=name, thinking=thinking, chars=chars):
                        self.assertEqual(self.read(dialect, thinking, reply, chars, tags), (calls, answer))

    def test_a_close_tag_inside_a_value_does_not_end_the_call(self):
        for what, value in VALUES.items():
            with self.subTest(what):
                self.check(*written(value, lead="Writing it.\n\n"))

    def test_a_shell_value_that_holds_two_close_tags(self):
        value = '"</parameter>\\n</function>"'
        self.check(call("run", cmd=value), [("run", {"cmd": value})], "")

    def test_a_call_glued_to_prose_is_still_a_call(self):
        lead = "I ended up writing a messy draft with unfinished helpers; I will rewrite it cleanly:"
        body = "def answer():\n    return 42"
        text = lead + call("write_file", content=body, path="answer.py")
        self.check(text, [("write_file", {"content": body, "path": "answer.py"})], lead)

    def test_prose_that_quotes_the_call_tag_stays_prose(self):
        for what, text in PROSE.items():
            with self.subTest(what):
                self.check(text, [], text)

    def test_thinking_that_quotes_the_call_tag_stays_thinking(self):
        for name, dialect, tags in self.DIALECTS:
            for thinking in ("Hmm, I would emit <tool_call> here, but no tool fits.",
                             "The syntax is `<tool_call>\n<function=run>` then params."):
                with self.subTest(dialect=name, thinking=thinking):
                    self.assertEqual(self.read(dialect, True, thinking + THINK + "Answer.", True, tags), ([], "Answer."))


if __name__ == "__main__":
    unittest.main()
