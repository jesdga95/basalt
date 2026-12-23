"""A call the model writes when the request offers no tools is text of the channel it is in, as written; the same reply
with the tool offered is the call. The parsers whose dialects have their own test of this are not repeated here."""
import unittest

from serve.models import deepseek41, ernie55, glm5next
from serve.models.deepseek41 import DeepSeek41
from serve.models.ernie55 import Ernie55
from serve.models.glm5next import Glm5Next
from serve.models.hy4flash import Hy4Flash
from serve.models.qwen import Qwen

TOOL = {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}
HY4 = Hy4Flash()
T = HY4.tags
DIALECTS = {
    "qwen": (Qwen(), "</think>", "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"),
    "glm": (Glm5Next(), glm5next.THINK_END, "<tool_call>read<arg_key>path</arg_key><arg_value>a.py</arg_value></tool_call>"),
    "ernie": (Ernie55(), ernie55.THINK_END, '<ernie:tool_call>\n<invoke name="read"><parameter name="path">a.py</parameter>'
                                            "</invoke>\n</ernie:tool_call>"),
    "hy4": (HY4, T.think_end, f"{T.calls}{T.call}read{T.key}path{T.key_end}{T.value}a.py{T.value_end}{T.call_end}{T.calls_end}"),
    "deepseek": (DeepSeek41(), deepseek41.THINK_END,
                 '<｜DSML｜ calls>\n<｜DSML｜ invoke name="read">\n<｜DSML｜ parameter name="path" string="true">a.py'
                 "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
}


def text_of(events, kind):
    return "".join(e.text for e in events if e.kind == kind)


class CallsWithoutTools(unittest.TestCase):
    def check(self, tools, thinking, reply, want):
        """Parse reply(close of the thinking, call) in every dialect; want(events, call) asserts on what came out."""
        for name, (dialect, close, call) in DIALECTS.items():
            text = reply(close, call)
            for stream in (False, True):
                for width in (1, 3, len(text)):
                    with self.subTest(dialect=name, tools=tools, stream=stream, width=width, text=text):
                        parser = dialect.parser(thinking, tools, stream_tools=stream)
                        events = []
                        for i in range(0, len(text), width):
                            events += parser.feed(text[i:i + width])
                        events += parser.finish()
                        want(events, call)

    def check_text(self, reasoning, content, thinking=False, closed=True):
        """The reply comes back as this text ("CALL" stands for the call) in these channels, with no tool event."""
        def want(events, call):
            self.assertLessEqual({e.kind for e in events}, {"reasoning", "content"})
            self.assertEqual((text_of(events, "reasoning"), text_of(events, "content")),
                             (reasoning.replace("CALL", call), content.replace("CALL", call)))

        for tools in (None, []):
            self.check(tools, thinking, lambda close, call: (
                reasoning + (close if thinking and closed else "") + content).replace("CALL", call), want)

    def test_a_call_in_the_answer_is_its_text(self):
        for content in ("CALL", "Before\n\nCALL\n\nAfter\n", "CALL\nCALL"):
            self.check_text("", content)
            self.check_text("plan", content, thinking=True)

    def test_a_call_in_the_thinking_is_thinking(self):
        self.check_text("plan\nCALL", "Answer.", thinking=True)
        self.check_text("plan\nCALL\nmore", "Look:\nCALL", thinking=True)
        self.check_text("plan\nCALL", "", thinking=True, closed=False)

    def test_a_call_after_an_empty_thinking_is_the_answers(self):
        self.check_text("", "CALL\n\nAfter", thinking=True)

    def test_the_offered_tool_is_called(self):
        def want(events, call):
            self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                             [("read", {"path": "a.py"})])
            self.assertEqual(text_of(events, "content"), "")

        self.check([TOOL], False, lambda close, call: call, want)
        self.check([TOOL], True, lambda close, call: "plan" + close + call, want)


if __name__ == "__main__":
    unittest.main()
