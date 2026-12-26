"""The Dory 2.0 dialect: the release's ChatML template over the shared Qwen dialect. Its `<tool_call>` calls, `<tool_response>`
results and `<think>` blocks are the shared form. Its effort is two switches: `enable_thinking` for none, and `medium_effort`
for low and medium (the template words it as an efficient reasoning level); higher efforts set neither."""
from __future__ import annotations

from serve.models.qwen import Qwen
from serve.util.text import IM_END


class Dory2(Qwen):
    name = "dory2"
    effort_turn = ""                        # the template states no effort in a trailing turn
    caps = {**Qwen.caps, "supports_preserve_reasoning": False}
    stop_texts = (IM_END, "</s>")          # the release's end tokens; "<|endoftext|>" is no token of its vocabulary

    def template_kwargs(self, kwargs: dict) -> dict:
        out = super().template_kwargs(kwargs)
        if "reasoning_effort" not in out:
            return out
        out = dict(out)
        if out.pop("reasoning_effort") in ("low", "medium"):
            out["medium_effort"] = True
        return out
