"""MiniCPM5 text chat with the pack's template and its boolean thinking switch."""
import math
import re

from serve import frontend
from serve.tool_calls import ToolCall, _decode_param, _deref, _text_kinds, _tool_properties
from serve.models import Dialect
from serve.util.text import IM_END


class MiniCPM5(Dialect):
    name = "minicpm5"
    stop_texts = (IM_END, "</s>")
    reasoning_close = "\n</think>\n\n"
    grammar_bans_thinking = True
    caps = {**Dialect.caps, "supports_system_role": True, "supports_tool_calls": True,
            "supports_parallel_tool_calls": True}

    def template_kwargs(self, kwargs):
        out = super().template_kwargs(dict(kwargs))
        out.pop("reasoning_effort", None)
        out["bos_token"] = "<s>"
        return out

    def template(self, source):
        # Split before the final '>' so replayed tool arguments remain valid CDATA.
        assignment = r"{%[-+]?\s*set\s+val_str\s*=\s*param_value"
        end = r"(?=\s*[-+]?%})"
        escape = r"\g<0> | replace(']]>', ']]]]><![CDATA[>')"
        source, count = re.subn(assignment + end, escape, source)
        if "<![CDATA[" in source and not count:
            raise ValueError("minicpm5: cannot escape tool arguments in this CDATA template")
        source = re.sub(assignment + r"\s*\|\s*tojson(?:\([^)]*\))?" + end, escape, source)
        # Keep a string spelling null distinct from a JSON null on replay.
        source = re.sub(r"({%[-+]?\s*if\s+)(?=['\"]<['\"]\s+in\s+val_str\b)",
                        lambda m: m[1] + "(param_value is string and (val_str | trim == 'null' or "
                        "'&' in val_str or '\\n' in val_str)) or ", source)
        source = source.replace("wrap it in a CDATA block:",
                                "wrap it in a CDATA block (write ]]> as ]]]]><![CDATA[> inside it):")
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        if not tools:
            return frontend.OutputParser(thinking=thinking, tools=None, stream_tools=False)
        # Emit each complete call together so CDATA delimiters never leak into streamed arguments.
        return MiniCPM5Parser(thinking=thinking, tools=tools, stream_tools=False)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return MiniCPM5Parser.call_open + (f'{name}">' if name else "")


class MiniCPM5Parser(frontend.OutputParser):
    param_types = {"array": (list,), "object": (dict,), "integer": (int,), "number": (int, float),
                   "boolean": (bool,), "null": (type(None),)}
    call_open = '<function name="'
    function_prefix = ""
    call_close = "</function>"
    param = re.compile(r'\s*<param name="([^"<>]+)">(<!\[CDATA\[.*?\]\]>|.*?)</param>', re.S)

    def _call_end(self, final):
        pos = 0
        while True:
            close = self.buf.find(self.call_close, pos)
            if close < 0:
                return -1
            start = self.buf.find("<![CDATA[", pos)
            if start < 0 or start > close:
                return close
            end = self.buf.find("]]>", start + 9)
            if end < 0:
                return -1
            pos = end + 3

    def _parse_call(self, body):
        name, sep, params = body.partition('">')
        if not sep or not name or '"' in name or '<' in name:
            raise ValueError("invalid function name")
        tool = self.schemas.get(name) or {}
        root = tool.get("parameters") or {}
        schema = _tool_properties(tool)
        additional = root.get("additionalProperties") if isinstance(root, dict) else None
        args = {}
        pos = 0
        params = params.rstrip()
        while pos < len(params):
            match = self.param.match(params, pos)
            if not match:
                raise ValueError("invalid function parameter")
            key, value = match.groups()
            if key in args:
                raise ValueError("duplicate function parameter")
            prop = _deref(root, schema.get(key, additional))
            kind = prop.get("type") if isinstance(prop, dict) else None
            wrapped = value.startswith("<![CDATA[")
            text, _ = _text_kinds(prop)
            if wrapped:
                if not value.endswith("]]>"):
                    raise ValueError("unterminated CDATA parameter")
                sections = value[9:-3].split("]]>")
                for i in range(1, len(sections)):
                    if not sections[i - 1].endswith("]]") or not sections[i].startswith("<![CDATA[>"):
                        raise ValueError("ambiguous CDATA split")
                    sections[i] = sections[i][9:]
                value = "".join(sections)
            elif "<" in value or (text and ("&" in value or "\n" in value or "]]>" in value)):
                raise ValueError("unescaped markup in function parameter")
            decoded = value if wrapped and text else _decode_param(value, prop)
            if isinstance(kind, str) and kind in self.param_types:
                # bool is a subclass of int in Python, but a distinct JSON type.
                if type(decoded) not in self.param_types[kind] or (isinstance(decoded, float) and not math.isfinite(decoded)):
                    raise ValueError(f"invalid {kind} parameter")
            args[key] = decoded
            pos = match.end()
        return ToolCall(name=name, arguments=args)
