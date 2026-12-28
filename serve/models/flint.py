"""The Flint 1.1 dialect: the release's Jinja chat template, <think> reasoning and `<tool_call>` blocks.

    <|assistant|><think>REASONING</think>ANSWER<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>

A turn ends at the next role token or `<|end_of_text|>`. The template has no thinking switch and no effort levels: the
model decides each turn whether to open a thinking block, so a reply is never assumed to start inside one. Thinking off
is a grammar's to enforce (`grammar_bans_thinking`). The call form is GLM's, so GLM's parser reads it.
"""
from __future__ import annotations

from serve import frontend
from serve.models import Dialect
from serve.models.glm5next import CALL, THINK, THINK_END, Glm5Next, GlmParser

# the texts the template itself removes from, or escapes in, every text but the assistant's own
SANITIZED = (THINK, THINK_END, "<|begin_of_text|>", "<|end_of_text|>", "<|system|>", "<|developer|>", "<|user|>",
             "<|assistant|>", "<|observation|>")
# the other tags of the template that are tokens (<tool_call> and <tool_response> are the frontend's)
OWN_TAGS = ("<tools>", "</tools>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")
MARK0 = 0xF2900                         # the marks of SANITIZED while a message is rendered
_RESTORE = {MARK0 + k: tag for k, tag in enumerate(SANITIZED)}
_DEVELOPER = "developer\x00"            # a developer message's role while the frontend reads the request


class FlintParser(GlmParser):
    """GlmParser for a reply that may or may not open with <think>: `state` is "between" until its first characters
    say which. A thinking block the model opens later, or with thinking off, is read as one all the same."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        super().__init__(thinking=False, tools=tools, stream_tools=stream_tools)
        if thinking:
            self.state = "between"

    def feed(self, delta: str) -> list:
        if self.state == "between":
            text = self.buf + delta
            if len(text) < len(THINK) and THINK.startswith(text):
                self.buf = text
                return []
            self.buf = ""
            self.state = "content"          # GlmParser reads a leading <think> from here
            delta = text
        return super().feed(delta)

    def finish(self) -> list:
        if self.state == "between":
            self.state = "content"
        return super().finish()


class _Renderer:
    """The model's template, given back the tags it sanitizes itself: the frontend marks them as plain text before
    rendering, which would hide them from the template. An assistant message keeps the marks: the template writes it
    as it is, and the marked tags are then encoded as text."""

    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        messages = [dict(m, content=m["content"].translate(_RESTORE))
                    if m.get("role") != "assistant" and isinstance(m.get("content"), str) else m for m in messages]
        return self.inner.render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)


class Flint(Dialect):
    name = "flint"
    # generation_config.json's eos_token_id [150001, 150003, 150005, 150018]
    stop_texts = ("<|end_of_text|>", "<|user|>", "<|observation|>", "<|developer|>")
    reasoning_close = THINK_END
    reasoning_ban = THINK               # no second thinking block after one the server closed
    grammar_bans_thinking = True        # the prompt is the same with thinking off: the grammar keeps <think> shut
    call_newlines = 0                   # the template writes the thinking, the answer and the calls with nothing between
    late_system = True                  # the template writes a system turn wherever the conversation holds one
    # chat_template.jinja: tools and several calls per turn, system and developer turns, every assistant turn's
    # reasoning_content kept, no thinking switch and no effort
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def openai_to_messages(self, req):
        """A developer message keeps its role: the template has a token for it."""
        messages = frontend._object_list(req.get("messages"), "messages")
        messages = [dict(m, role=_DEVELOPER) if m.get("role") == "developer" else m for m in messages]
        messages, tools, kwargs = super().openai_to_messages(dict(req, messages=messages))
        return [dict(m, role="developer") if m["role"] == _DEVELOPER else m for m in messages], tools, kwargs

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return level

    def template_kwargs(self, kwargs):
        """The template takes none of the thinking kwargs."""
        return {k: v for k, v in kwargs.items() if k not in ("enable_thinking", "reasoning_effort", "preserve_reasoning")}

    def template(self, source):
        return _Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return FlintParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        own = {tag: chr(mark) for mark, tag in _RESTORE.items()}
        tags = {**frontend.literal_tags([*controls, *OWN_TAGS]), **own}
        return dict(sorted(tags.items(), key=lambda kv: -len(kv[0])))

    def forced_opening(self, name):
        return CALL + (name or "")

    unguarded_opening = Glm5Next.unguarded_opening      # <arg_key> follows the name when an argument is required
