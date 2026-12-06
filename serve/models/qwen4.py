"""The Qwen4 dialect: prompts from the model's own chat encoder (serve/models/qwen4_encoding.py), which has no Jinja template,
and a reply of compact thinking (`<think>` reasoning `</think>` answer, nothing between), then `<tool_call>` calls.

The pack says it is Qwen4's by `CHAT_PROTOCOL_KEY` (serve/models) holding `QWEN4_PROTOCOL` in its metadata, or by Qwen4's
pre-tokenizer (`chat_protocol`); a pack that carries the model's compatibility Jinja template is told by what that template
writes (`is_qwen4_template`).
"""
from __future__ import annotations

from serve import frontend
from serve.models.qwen import Qwen
from serve.models.qwen4_encoding import Qwen4ChatEncoder

QWEN4_PROTOCOL = "qwen4"        # the value of the pack's CHAT_PROTOCOL_KEY


class Qwen4Template:
    """Renders messages with Qwen4's encoder, taking the keyword arguments of its Jinja template: `enable_thinking`,
    `reasoning_effort` (xhigh, high, low, off) and `preserve_thinking`. A request the encoder refuses is a 400."""

    source = "qwen4 encoder (serve/models/qwen4_encoding.py)"

    def __init__(self):
        self.encoder = Qwen4ChatEncoder()

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None,
                     reasoning_effort=None, preserve_thinking=True, **_) -> tuple[str, list, list]:
        """(prompt, plain, cuts): the encoder's segments joined, the character spans of its data segments (control-token
        text there is text) and the offsets between segments. The model's tokenizer reads each segment on its own, so
        tokenizing starts afresh at every cut."""
        # text the client sent in parts is read part by part, as the encoder takes a list of text parts
        messages = [dict(m, content=[{"type": "text", "text": p} for p in m["content"].parts])
                    if isinstance(m.get("content"), frontend.TextParts) else m for m in messages]
        try:
            segments = self.encoder.encode(messages, tools, add_generation_prompt=add_generation_prompt,
                                           enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
                                           preserve_thinking=preserve_thinking)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            raise frontend.TemplateRequestError(str(e)) from None
        texts, plain, cuts, at = [], [], [], 0
        for seg in segments:
            if not seg.text:
                continue
            if not seg.allow_special:
                plain.append((at, at + len(seg.text)))
            texts.append(seg.text)
            at += len(seg.text)
            cuts.append(at)
        return "".join(texts), plain, cuts[:-1]


class Qwen4Parser(frontend.OutputParser):
    """The reply as the model's reference parser reads it: reasoning ends at `</think>` only, the answer and the text
    before a call are taken as written, and a call opens at `<tool_call>` (a bare `<function=` is text)."""
    trim_newlines = False
    call_in_reasoning = False


class Qwen4(Qwen):
    """Qwen4 (`Qwen4-35B-A3B`): the same tool calls as Qwen3.5, thinking written compactly, the effort in the system
    turn (xhigh, high, low or off) and the tool results in their own role."""
    name = "qwen4"
    reasoning_close = "</think>"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.</think>"
    effort_turn = ""
    video_max_tokens = 12288    # the video processor's own budget (video_preprocessor_config.json's longest_edge)

    def template(self, source):
        return Qwen4Template()

    def video_text(self, times, rows):
        # Qwen4's processor replaces only the marker's pad, so the template's own start and end stay around the groups
        return "<|vision_start|>" + super().video_text(times, rows) + "<|vision_end|>"

    def parser(self, thinking, tools, stream_tools=True):
        return Qwen4Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def effort_level(self, level):
        """The frontend's level as the encoder takes it: it knows xhigh, high and low, so medium is high, its default."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"max": "xhigh", "xhigh": "xhigh", "high": "high", "medium": "high", "low": "low"}.get(level, level)


def is_qwen4_template(source: str) -> bool:
    """A template that writes thinking off as `<think></think>` (Qwen3.5's writes it with newlines): Qwen4's."""
    try:
        prompt = frontend.ChatTemplate(source).render([{"role": "user", "content": "x"}], enable_thinking=False)
    except Exception:       # a template that cannot render this is not Qwen4's
        return False
    return prompt.endswith("<think></think>")
