"""The Hy-MT3 dialect (Tencent's translation models, architecture hyv3): the model's Jinja chat template, a turn written as
`<｜hy_User｜>` text and answered after `<｜hy_Assistant｜>`, closed by the release's `<eos:...>` token.

The template writes an empty `<think></think>` in front of a reply that does not think (its default level, `no_think`), so the
reply starts as plain text; a prompt that ends inside an open `<think>` makes the first part of the reply reasoning. The
template's calls (`<tool_calls>` with `<tool_call>NAME<tool_sep>`) are not parsed: the model is a translator.
"""
from __future__ import annotations

from serve import frontend
from serve.models.qwen import Qwen
from serve.prompt import PromptText

THINK_END = "</think>"


class HyMT3(Qwen):
    name = "hyv3"
    # the release's end token; its suffix is the release's own, so the template's `eos_token` is read as well (stop_texts)
    stop_texts = ("<eos:6124c78e>", "<｜hy_end▁of▁sentence｜>")
    reasoning_close = "</think>"
    reasoning_wrap_up = "\n</think>"
    effort_turn = ""                    # the template states the effort in its system turn, not as a trailing turn
    video_pad = ""
    video_marker = ""
    grammar_bans_thinking = False
    caps = {"supports_tool_calls": False, "supports_parallel_tool_calls": False, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def parser_for_prompt(self, prompt, tokenizer, thinking, tools, stream_tools=True, grammar=None):
        # the prompt ends in `<think></think>` when the reply does not think: it starts as the answer
        if isinstance(prompt, PromptText):
            closed = prompt.text.endswith(THINK_END)
        else:
            closing = tokenizer.encode(THINK_END, parse_special=True)
            closed = bool(closing) and list(prompt[-len(closing):]) == closing
        return self.parser(thinking and not closed, tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)
