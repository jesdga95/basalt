"""MiniCPM5 text chat with the pack's template and its boolean thinking switch."""
from serve import frontend
from serve.models import Dialect
from serve.util.text import IM_END


class MiniCPM5(Dialect):
    name = "minicpm5"
    stop_texts = (IM_END, "</s>")
    reasoning_close = "\n</think>\n\n"
    grammar_bans_thinking = True
    caps = {**Dialect.caps, "supports_system_role": True}

    def template_kwargs(self, kwargs):
        out = super().template_kwargs(dict(kwargs))
        out.pop("reasoning_effort", None)
        out["bos_token"] = "<s>"
        return out

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(thinking=thinking, tools=None, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        raise frontend.TemplateRequestError("MiniCPM5 tool calls are not supported")
