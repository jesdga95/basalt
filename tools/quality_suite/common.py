"""Shared helpers for quality suite v2: the chat family of a checkpoint, token roles from its chat markup (Gemma 4, Qwen4, MiniCPM5),
reference-file IO."""
import json, os
import numpy as np

# role codes per token: 0 = BOS/none, 1 = assistant (generated, scored headline), 2 = user/system/template/tool-response
ROLE_ASSISTANT, ROLE_OTHER = 1, 2


def special_ids(tok):
    n = ["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_response>", "<tool_response|>", "<bos>"]
    return {k: tok.convert_tokens_to_ids(k) for k in n}


def token_roles(ids, S, model_id):
    """Role per token. Assistant span: after "<|turn> model \\n" (and an optional "<|channel>...<channel|>"
    empty-thought header) up to and including "<turn|>". Tool-response blocks inside an assistant turn are
    role 2 (they are fed by the harness, not generated). Everything else (except BOS) is role 2."""
    roles = np.full(len(ids), ROLE_OTHER, dtype=np.uint8)
    i, n = 0, len(ids)
    while i < n:
        if ids[i] == S["<bos>"]:
            roles[i] = 0
        if ids[i] == S["<|turn>"] and i + 1 < n and ids[i + 1] == model_id:
            j = i + 2
            if j < n and ids[j] != S["<|channel>"]:
                j += 1  # the newline after the role name
            elif j < n:
                pass
            # newline token follows "model"; then optional empty thought header
            j = i + 3 if (i + 2 < n) else n
            if j < n and ids[j] == S["<|channel>"]:
                while j < n and ids[j] != S["<channel|>"]:
                    j += 1
                j += 1
            in_tool = False
            while j < n:
                t = ids[j]
                if t == S["<|tool_response>"] and not in_tool:
                    roles[j] = ROLE_ASSISTANT  # generated stop token that triggers the tool
                    in_tool = True
                    j += 1
                    continue
                if in_tool:
                    roles[j] = ROLE_OTHER
                    if t == S["<tool_response|>"]:
                        in_tool = False
                    j += 1
                    continue
                roles[j] = ROLE_ASSISTANT
                j += 1
                if t == S["<turn|>"]:
                    break
            i = j
            continue
        i += 1
    return roles


def chat_family(model_dir):
    """The chat markup a checkpoint uses, from its config.json model_type."""
    with open(os.path.join(model_dir, "config.json")) as f:
        mt = json.load(f).get("model_type", "")
    for fam in ("gemma4", "qwen4", "minicpm5"):
        if mt.startswith(fam): return fam
    raise SystemExit(f"{model_dir}: model_type {mt!r} has no chat markup in tools/quality_suite")


def qwen4_special_ids(tok):
    n = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "<|endoftext|>"]
    return {k: tok.convert_tokens_to_ids(k) for k in n}


def qwen4_roles(ids, S, assistant_id):
    """Role per token for Qwen4's chat encoding. Assistant span: after "<|im_start|> assistant \n" and the prefilled think
    block ("<think></think>" with thinking off) up to and including "<|im_end|>"; a tool call ("<tool_call>" ...
    "</tool_call>") is generated text and the "<|im_end|>" after it is the stop that hands over to the tool. Tool results are
    their own "<|im_start|>tool" turn, role 2 like the system and user turns and the newline after each "<|im_end|>"."""
    roles = np.full(len(ids), ROLE_OTHER, dtype=np.uint8)
    i, n = 0, len(ids)
    while i < n:
        if ids[i] == S["<|im_start|>"] and i + 1 < n and ids[i + 1] == assistant_id:
            j = i + 3  # role name and newline
            if j < n and ids[j] == S["<think>"]:
                while j < n and ids[j] != S["</think>"]:
                    j += 1
                j += 1
            while j < n:
                roles[j] = ROLE_ASSISTANT
                j += 1
                if ids[j - 1] == S["<|im_end|>"]:
                    break
            i = j
            continue
        i += 1
    return roles


def chatml_next(c, g, stops, has_call, next_turn):
    """Continue after a generated turn, using the dataset's tool result at most once."""
    if not g or g[-1] not in stops:
        c["done"] = True
    elif has_call(g[:-1], c.get("tools")):
        if c.get("tool_resp") is None: c["done"] = True; return
        c["ids"] += next_turn("tool", c["tool_resp"])
        c["tool_resp"] = None; c["max_tokens"] = 400
    elif c["nuser"] < len(c["users"]):
        u = c["users"][c["nuser"]]; c["nuser"] += 1
        c["ids"] += next_turn("user", u)
    else:
        c["done"] = True


class MiniCPM5Chat:
    """Thinking off. Keep the template's single BOS and append subsequent turns after the generated stop."""

    def __init__(self, tok):
        self.tok = tok
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.stops = [self.end, tok.eos_token_id]
        self.header = tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    def prompt_ids(self, messages, tools=None):
        text = self.tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        ids = self.tok.encode(text, add_special_tokens=False)
        if ids[:1] != [self.tok.bos_token_id] or ids[-len(self.header):] != self.header:
            raise ValueError("unexpected MiniCPM5 chat template or thinking header")
        return ids

    def next_turn(self, role, content):
        turn = self.prompt_ids([{"role": role, "content": content}])
        return self.tok.encode("\n", add_special_tokens=False) + turn[1:]

    def has_call(self, ids, tools):
        if not tools:
            return False
        from serve.models.minicpm5 import MiniCPM5
        functions = [tool["function"] for tool in tools]
        names = {fn["name"] for fn in functions}
        parser = MiniCPM5().parser(False, functions)
        events = list(parser.feed(self.tok.decode(ids, skip_special_tokens=False))) + parser.finish()
        return any(event.kind == "tool_call" and event.call.name in names for event in events)

    def roles(self, ids):
        if isinstance(ids, np.ndarray):
            ids = ids.tolist()
        roles = np.full(len(ids), ROLE_OTHER, dtype=np.uint8)
        if ids and ids[0] == self.tok.bos_token_id:
            roles[0] = 0
        i = 0
        while i < len(ids):
            if ids[i] == self.header[0] and ids[i:i + len(self.header)] == self.header:
                i += len(self.header)
                while i < len(ids):
                    roles[i] = ROLE_ASSISTANT
                    i += 1
                    if ids[i - 1] in self.stops:
                        break
            else:
                i += 1
        return roles


def chat_roles(family, tok):
    """roles(ids) for a checkpoint's chat family."""
    if family == "minicpm5":
        return MiniCPM5Chat(tok).roles
    if family == "qwen4":
        S, aid = qwen4_special_ids(tok), tok.tokenize_segment("assistant")[0]
        return lambda ids: qwen4_roles(ids, S, aid)
    S, model_id = special_ids(tok), tok.encode("model", add_special_tokens=False)[0]
    return lambda ids: token_roles(ids, S, model_id)


def smoke_convs(conv_off, stride=20, max_len=5000):
    """--smoke: a fixed deterministic slice of the corpus, every `stride`-th conversation shorter than max_len tokens
    (the corpus is ordered chat, code, reasoning, multilingual, tools, long, so this mixes the kinds)."""
    n = len(conv_off) - 1
    return [c for c in range(n) if c % stride == 0 and conv_off[c + 1] - conv_off[c] < max_len]
