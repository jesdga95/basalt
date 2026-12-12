"""The plain-llama dialect (Nanbeige4.3-33B and the llama family): ChatML turns, a `<think>` reasoning block and XML
tool calls -- the Qwen family's forms at the text level, with a thinking switch and no effort levels.

The model's template (chat_template.jinja) writes `<|im_start|>` turns, an assistant turn's reasoning as
`<think>\\n...\\n</think>\\n\\n` before its answer, and its calls as `<tool_call>\\n<function=NAME>\\n<parameter=P>\\nV
\\n</parameter ...>\\n</function>\\n</tool_call>`. A text-only model: the server refuses images and videos before
rendering (no --vision), and the template's own reminder text stands for media inside a message. The template has an
`enable_thinking` switch (on unless a request turns it off) and reads no effort levels.
"""

from __future__ import annotations

from serve import frontend
from serve.models import Dialect
from serve.util.text import IM_END


class Llama(Dialect):
    name = "llama"
    stop_texts = (IM_END, "<|endoftext|>")
    reasoning_close = "\n</think>\n\n"
    grammar_bans_thinking = (
        True  # a prompt with thinking off already holds its <think></think>
    )
    # chat_template.jinja: tools and several calls per turn, a leading system turn, `enable_thinking` with no levels
    # and `preserve_thinking`; text only, so no image or video pad is ever asked for
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": False,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }

    def effort_level(self, level):
        """The frontend's level as the model takes it: every level thinks, `none` is the thinking switch's -- the
        template reads no levels."""
        if isinstance(level, int):
            raise ValueError(
                f"unknown reasoning effort {level!r}: use none, low, medium, high or max"
            )
        return level

    def template_kwargs(self, kwargs):
        """The template reads no effort levels: a level only says whether thinking is on."""
        out = super().template_kwargs(kwargs)
        out.pop("reasoning_effort", None)
        return out

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(
            thinking=thinking, tools=tools, stream_tools=stream_tools
        )

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return frontend.CALL_START + (f"\n<function={name}>\n" if name else "\n")
