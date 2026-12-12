"""Per-model chat dialects: how a model's prompt is rendered, its output parsed and its turn ended.

The server picks one from the model file's architecture; a file of an unknown architecture is refused.
"""
from __future__ import annotations

from serve import frontend


CHAT_PROTOCOL_KEY = "tokenizer.chat_protocol"      # the pack's gguf_kv key naming the protocol its chat is written in
PROTOCOL_PRETOKENIZERS = {"qwen4": "qwen4", "llama3": "llama3"}   # a pre-tokenizer only one chat protocol's models use -> that protocol


def chat_protocol(kv: dict) -> str | None:
    """The protocol a pack's chat is written in, from its gguf_kv: CHAT_PROTOCOL_KEY, else the one its pre-tokenizer
    implies (a pack converted without the key: Qwen4's tokenizer is only Qwen4's)."""
    return kv.get(CHAT_PROTOCOL_KEY) or PROTOCOL_PRETOKENIZERS.get(kv.get("tokenizer.ggml.pre"))


class Dialect:
    name = ""
    uses_template_source = True             # template() reads the supplied Jinja source
    stop_texts: tuple[str, ...] = ()        # texts that end the model's turn
    reasoning_close = ""                    # closes thinking the model left open, or that repeats one token
    reasoning_wrap_up = ""                  # closes thinking that reached its budget: a short wrap-up, then the close
    answer_lead = ""                        # opens the next block after reasoning_close when no tool call is forced
    reasoning_ban = ""                      # token text banned via logit_bias after a forced close so thinking cannot reopen
    forced_call_ends_reply = False          # a named tool_choice ends the reply after its one call
    nothink_lead = ""                       # text between a no-thinking prompt and a forced call's opening
    call_newlines = 2                       # newlines the model writes between its thinking and a call
    image_pad = "<|image_pad|>"             # the prompt token that stands for one row of an image's embeddings
    image_start = "<|vision_start|>"        # the token an image's pad run follows ("" : every pad is an image row)
    video_pad = ""                          # the prompt token for one row of a video group ("": the model reads no video)
    video_marker = ""                       # what the template writes for a video, replaced by video_text
    video_max_tokens = 0                    # one video's merged tokens when --video-max-tokens is not given (0: the server's)
    in_engine_vision = False                # the image encoder always lives in the engine (only --vision dynamic)
    effort_turn = ""                        # a trailing turn that states the reasoning effort ("{}" for its text)
    marked_controls: tuple[str, ...] = ()   # control tokens the reply parser reads by id, as the Detokenizer's marks
    thinks_in_blocks = False                # its thinking is a block of its reply: the grammar is told when it is off
    grammar_bans_thinking = False           # thinking off: a request's grammar is told, so its think tag never opens
    minimal_effort = False                  # the template has a `minimal` level (else minimal is thinking off)
    none_effort = False                     # the template has a `none` level that still opens a short thinking block
    # what the model's template does with a conversation, as llama.cpp's /props `chat_template_caps` names it
    caps = {"supports_tool_calls": False, "supports_parallel_tool_calls": False, "supports_reasoning_effort": False,
            "supports_system_role": False, "supports_preserve_reasoning": False}

    def template_kwargs(self, kwargs: dict) -> dict:
        """The frontend's template kwargs as this model's template names them: `preserve_reasoning` (keep earlier
        turns' thinking in the prompt) becomes the template's own switch."""
        if "preserve_reasoning" not in kwargs:
            return kwargs
        out = dict(kwargs)
        out["preserve_thinking"] = out.pop("preserve_reasoning")
        return out

    def effort_level(self, level):
        """The frontend's reasoning level (low, medium, high, max or a number) as this model's template takes it."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return "xhigh" if level in ("high", "max") else level

    def supported_efforts(self) -> list[str]:
        """The reasoning effort tiers a client may name for this model, as /v1/models lists them in
        `reasoning.supported_efforts`: the frontend tiers the template takes a level for, highest first as
        OpenRouter's /models lists them, then `none` (thinking off, every model's switch) last. `minimal` is one
        only where the template has that level, elsewhere it is thinking off, which `none` already is. An aliased
        tier (Qwen4's `medium` runs as its `high`) is listed as the client spells it; `effort_level` normalizes at
        request time."""
        if not self.caps["supports_reasoning_effort"]:
            return ["none"]                       # the thinking switch only, no levels to name (Gemma 4)
        tiers = []
        for tier in ("max", "xhigh", "high", "medium", "low", "minimal"):
            if tier == "minimal" and not self.minimal_effort:
                continue
            self.effort_level(frontend.EFFORT[tier])    # a tier the template refuses raises here
            tiers.append(tier)
        tiers.append("none")                      # thinking off last, where OpenRouter's descending order ends
        return tiers

    def template(self, source: str):
        """The prompt renderer: an object with `render(messages, tools=, add_generation_prompt=, **kwargs)` and
        `source`. `source` is the model's exported template text, which a dialect may ignore."""
        raise NotImplementedError

    def parser(self, thinking: bool, tools: list[dict] | None, stream_tools: bool = True):
        """An incremental output parser: `feed(text)` and `finish()` return events; `state` and `buf` tell the
        server where it is."""
        raise NotImplementedError

    def literal_tags(self, controls) -> dict[str, str]:
        """Texts that stay plain text inside a message, with the private-use mark standing for each while the
        prompt is rendered."""
        raise NotImplementedError

    def video_text(self, times: list[float], rows: int) -> str:
        """The prompt text for a video in place of video_marker: per two-frame group its time (seconds) and its run of
        `rows` video pads."""
        raise NotImplementedError

    def forced_opening(self, name: str | None) -> str:
        """The text that opens a call to tool `name` (None: any tool), for a forced tool choice."""
        raise NotImplementedError


def dialect_for(arch: str | None, template: str | None = None, protocol: str | None = None) -> Dialect:
    """The dialect of a model file's architecture; None (no file: the mock engine) is the plain chat-template one. Qwen4's
    and Qwen3.5's are both architecture qwen4exp: the pack's chat `protocol` (its metadata, CHAT_PROTOCOL_KEY)
    says Qwen4's, else the model's own chat `template` does by what it writes."""
    if arch == "deepseek41":
        from serve.models.deepseek41 import DeepSeek41
        return DeepSeek41()
    if arch == "gemma4":
        from serve.models.gemma4 import Gemma4
        return Gemma4()
    if arch == "ernie55":
        from serve.models.ernie55 import Ernie55
        return Ernie55()
    if arch in ("glm5next", "glm5-next"):
        from serve.models.glm5next import Glm5Next
        return Glm5Next()
    if arch in ("hy4flash", "hy_v4_flash"):
        from serve.models.hy4flash import Hy4Flash
        return Hy4Flash()
    if arch == "inkling2":
        from serve.models.inkling2 import Inkling2
        return Inkling2()
    if arch == "llama":
        # the plain-llama family carries two chats: the Metaspace family as Nanbeige4.3-33B writes ChatML with a <think>
        # block, Llama-3.1-8B `<|start_header_id|>` turns and none. The pack's `pre` says which by its pre-tokenizer
        # (PROTOCOL_PRETOKENIZERS), and its own Jinja template says so by the tool tag only Llama-3 writes.
        if protocol == "llama3" or (template is not None and "<|python_tag|>" in template):
            from serve.models.llama3 import Llama3
            return Llama3()
        from serve.models.llama import Llama
        return Llama()
    if arch in ("qwen4exp", "qwen35", "qwen35moe", None):
        from serve.models.qwen import Qwen
        from serve.models.qwen4 import QWEN4_PROTOCOL, Qwen4, is_qwen4_template
        if protocol == QWEN4_PROTOCOL or (template is not None and is_qwen4_template(template)):
            return Qwen4()
        return Qwen()
    raise ValueError(f"no dialect for architecture {arch!r}")
