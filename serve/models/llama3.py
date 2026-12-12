"""The Llama-3 dialect (Llama-3.1-8B and its finetunes): `<|start_header_id|>role<|end_header_id|>` turns ended by
`<|eot_id|>`, no reasoning block at all, and a text-only model.

The model's template (chat_template.jinja) writes every turn as `<|start_header_id|>{role}<|end_header_id|>\n\n` +
text + `<|eot_id|>`, and puts tools in the first user message (`tools_in_user_message` defaults to true) rather than a
system turn. It writes no thinking block and reads no `enable_thinking` or effort level: the reply is the answer. Its
own tool form (`<|python_tag|>` then `{"name": NAME, "parameters": {...}}`, one call per turn) is what the grammar
constrains a call to and what `Llama3Parser` reads back; the template itself writes a written-back call as the JSON
object alone, without the tag, which the tag is only a generation-time opener for. `<|eom_id|>` ends a built-in-tool
call the template's other branch writes, so it stops a turn too.
"""

from __future__ import annotations

import json
import re

from serve import frontend
from serve.frontend import Event, JsonPrefix, ToolCall
from serve.models import Dialect

OPEN = "<|python_tag|>"  # what opens a generated call (the template never writes it)
END = "<|eot_id|>"  # what ends the turn, and with it the call
NAME = re.compile(r'"name"\s*:\s*"([^"]*)"')
PARAMS = re.compile(r'"(?:parameters|arguments)"\s*:\s*')
HELD = (OPEN, END)  # markers a reply may still be starting when it is cut off mid-token


class Llama3Parser:
    """The reply of a Llama-3 model: answer text, and a call that opens with `<|python_tag|>` and is written as one
    JSON object `{"name": NAME, "parameters": {...}}` (the pack's own template writes a tool turn exactly that way),
    ended by the turn's `<|eot_id|>`. The model writes no thinking block, so the reply starts in its answer.

    A request that offers no tools (none given, or `tool_choice: none`) writes no calls: what the model writes as one
    stays text. A body the model left incomplete, or JSON that is not a call, is passed on as text too — a reply is
    never held back waiting for a call that never comes."""

    def __init__(
        self,
        thinking: bool = True,
        tools: list[dict] | None = None,
        stream_tools: bool = True,
    ):
        self.state = "content"  # the model writes no thinking: the reply is its answer
        self.buf = ""
        self.stream_tools = stream_tools
        self.calls = bool(tools)
        self.body = ""  # the call's JSON while it is read
        self.call: ToolCall | None = None
        self.started = False  # its "tool_start" sent (waits for the name)
        self.args_at = (
            -1
        )  # where the parameters value starts in the body, -1 until seen
        self.json = (
            JsonPrefix()
        )  # the arguments read, up to where they close into valid JSON
        self.fed = 0  # characters of the arguments fed to it
        self.streamed = 0  # characters of its arguments already streamed

    # ---------------------------------------------------------------- answer text
    def _content(self, out: list) -> bool:
        """Answer text up to the next call marker; keeps back what may still be the start of one."""
        at = self.buf.find(OPEN) if self.calls else -1
        if at < 0:
            keep = frontend.hold_back(self.buf, (OPEN,)) if self.calls else 0
            if len(self.buf) > keep:
                out.append(Event("content", self.buf[: len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep :]
            return False
        if at:
            out.append(Event("content", self.buf[:at]))
        self.body, self.buf, self.state = "", self.buf[at + len(OPEN) :], "body"
        return True

    # ---------------------------------------------------------------- a call's body
    def _open(self, out: list) -> bool:
        """The name and the arguments' start, as far as the body has been written."""
        if not self.started:
            hit = NAME.search(self.body)
            if not hit:
                return False
            self.call = ToolCall(name=hit.group(1), arguments={})
            out.append(Event("tool_start", call=self.call))
            self.started = True
        if self.args_at < 0:
            hit = PARAMS.search(self.body)
            if not hit:
                return False
            self.args_at = hit.end()
        return True

    def _stream(self, out: list) -> None:
        if not self.stream_tools or self.args_at < 0:
            return
        rest = self.body[self.args_at :]
        if len(rest) > self.fed:
            self.json.feed(rest[self.fed :])
            self.fed = len(rest)
        if self.json.safe > self.streamed:
            out.append(
                Event("tool_args", rest[self.streamed : self.json.safe], call=self.call)
            )
            self.streamed = self.json.safe

    def _close(self, out: list) -> None:
        """The call ends: the arguments are completed from the body's own text and the call is handed over."""
        if not self._open(
            out
        ):  # the last chunk may hold the name or the parameters key
            out.append(Event("content", OPEN + self.body))
            self._reset()
            self.state = "content"
            return
        self._stream(out)
        try:
            obj = json.loads(self.body)
        except ValueError:
            obj = None
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            # not a call after all: the marker and its body go on as the answer's text
            out.append(Event("content", OPEN + self.body))
            self._reset()
            self.state = "content"
            return
        args = obj.get("parameters")
        if not isinstance(args, dict):
            alt = obj.get("arguments")
            args = alt if isinstance(alt, dict) else {}
        rest = self.body[self.args_at :] if self.args_at >= 0 else ""
        if self.stream_tools and self.json.closer and self.streamed < len(rest):
            out.append(Event("tool_args", self.json.closer, call=self.call))
        if self.buf.startswith(
            END
        ):  # the call's own end token: it is not the answer's text
            self.buf = self.buf[len(END) :].lstrip("\n")
        out.append(
            Event(
                "tool_call",
                call=ToolCall(
                    name=obj["name"],
                    arguments=args,
                    id=self.call.id if self.call else "call_" + obj["name"],
                ),
            )
        )
        self._reset()
        self.state = "content"

    def _reset(self) -> None:
        self.body, self.call, self.started = "", None, False
        self.args_at, self.json, self.fed, self.streamed = -1, JsonPrefix(), 0, 0

    @staticmethod
    def _closed_at(text: str) -> int:
        """The index just after the one JSON object `text` holds, or -1 while its braces are still open. Outside
        strings only: the grammar writes the call, so a body that never closes falls back to text at the reply's end.
        """
        depth, in_str, esc = 0, False, False
        for i, c in enumerate(text):
            if esc:
                esc = False
                continue
            if in_str:
                if c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
        return -1

    def _ended(self):
        """The call's split once it is complete: (body, text after it), or None while it still streams."""
        at = self.buf.find(END)
        if at >= 0:  # the end token stays in the buffer: only a real call consumes it
            return self.body + self.buf[:at], self.buf[at:]
        cut = self._closed_at(
            self.body + self.buf
        )  # the object closed itself before the turn did
        if cut > 0:
            whole = self.body + self.buf
            return whole[:cut], whole[cut:]
        return None

    # ---------------------------------------------------------------- the interface
    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "content":
                if not self._content(out):
                    return out
                continue
            split = self._ended()
            if split is None:
                self.body, self.buf = self.body + self.buf, ""
                if self._open(out):
                    self._stream(out)
                return out
            self.body, self.buf = split[0], split[1].lstrip("\n")
            self.state = "content"
            self._close(out)

    def finish(self) -> list[Event]:
        out: list[Event] = []
        if self.state == "body":  # a call the reply left unfinished goes on as text
            out.append(Event("content", OPEN + self.body + self.buf))
            self._reset()
            self.buf, self.state = "", "content"
        elif self.buf:
            out.append(Event("content", self.buf))
            self.buf = ""
        return out


class Llama3(Dialect):
    name = "llama3"
    stop_texts = ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>")
    # no thinking: the template writes none, so nothing is forced closed and no tag is banned on a thinking-off request
    grammar_bans_thinking = False
    # chat_template.jinja: a leading system turn, tools in the first user turn, at most one call per turn, and no
    # `enable_thinking`, no effort level and no `preserve_thinking` switch; text only, so no image or video pad.
    # The one call a turn may hold is `<|python_tag|>` and its JSON; parallel calls the template refuses are off.
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": False,
        "supports_reasoning_effort": False,
        "supports_system_role": True,
        "supports_preserve_reasoning": False,
    }

    def template_kwargs(self, kwargs: dict) -> dict:
        """The template reads no thinking switch and no effort level, so neither is passed to it: a level only says
        whether thinking is on, and this model has none."""
        out = super().template_kwargs(kwargs)
        out.pop("reasoning_effort", None)
        out.pop("enable_thinking", None)
        return out

    def effort_level(self, level):
        """Every level is thinking off here: the template writes no thinking block to size by a level."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none")
        return "none"

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return Llama3Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)
