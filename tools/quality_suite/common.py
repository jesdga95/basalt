"""Shared helpers for quality suite v2: the chat family of a checkpoint, token roles from its chat markup (Gemma 4, Qwen4),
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


LLAMA3_MARK, CHATML_MARK = "<|start_header_id|>", "<|im_start|>"


def chat_template_source(model_dir):
    """The checkpoint's chat template as text: `chat_template.jinja` when it ships one, else the template embedded in
    `tokenizer_config.json`; "" when it carries neither."""
    jinja = os.path.join(model_dir, "chat_template.jinja")
    if os.path.isfile(jinja):
        with open(jinja, encoding="utf-8", errors="replace") as f:
            return f.read()
    try:
        with open(os.path.join(model_dir, "tokenizer_config.json"), encoding="utf-8", errors="replace") as f:
            return str(json.load(f).get("chat_template", ""))
    except OSError:
        return ""


def llama_family(model_dir):
    """Which plain-llama chat a `model_type: llama` checkpoint writes. Llama-3's turns are `<|start_header_id|>` ones;
    a ChatML checkpoint (Nanbeige4.3-33B and its like) shares the model type but not the markup, and masking it as
    Llama-3 would score a chat the model never saw — so an unusable markup is a refusal, not a fallback. A checkpoint
    that carries no template at all is refused for the same reason: nothing here can tell what it writes.
    """
    src = chat_template_source(model_dir)
    if CHATML_MARK in src:
        raise SystemExit(f"{model_dir}: its chat is ChatML ({CHATML_MARK}), not Llama-3's; the suite masks the "
                         "Llama-3 markup alone, so this checkpoint has no chat markup in tools/quality_suite yet")
    if LLAMA3_MARK in src:
        return "llama"
    raise SystemExit(f"{model_dir}: no chat template to read, so the suite cannot tell which plain-llama chat it "
                     "writes (Llama-3's `<|start_header_id|>` turns, or ChatML)")


def chat_family(model_dir):
    """The chat markup a checkpoint uses, from its config.json model_type: "gemma4", "qwen4" or "llama" (Llama-3's,
    told from a ChatML checkpoint that shares the type by its own chat template — see llama_family)."""
    mt = json.load(open(os.path.join(model_dir, "config.json"))).get("model_type", "")
    for fam in ("gemma4", "qwen4", "llama"):
        if mt.startswith(fam):
            return llama_family(model_dir) if fam == "llama" else fam
    raise SystemExit(f"{model_dir}: model_type {mt!r} has no chat markup in tools/quality_suite "
                     "(Gemma 4, Qwen4 and plain Llama do)")


LLAMA_LEAD = "<|start_header_id|>assistant<|end_header_id|>\n\n"   # what opens the turn the model writes next


def llama_turn(role, content):
    """One Llama-3 turn as text, in the form the checkpoint's own Jinja template writes it: the role header, two line
    feeds, the content, and the `<|eot_id|>` that ends the turn. A harness-fed tool result is an `ipython` turn and
    the template JSON-encodes its content **without escaping non-ASCII** (its `tojson` keeps `ç` as itself, where
    `json.dumps` would turn it into `\\u00e7` and change how the text tokenizes), which is why a `tool` role is
    spelled that way here.

    The template puts no newline between turns, so this is exactly what follows the `<|eot_id|>` the model wrote.
    """
    header = "ipython" if role == "tool" else role
    body = json.dumps(content, ensure_ascii=False) if role == "tool" else content
    return f"<|start_header_id|>{header}<|end_header_id|>\n\n{body}<|eot_id|>"


def llama_next_turn(tok, role, content):
    """`llama_turn` as token ids: the special tokens are control tokens of the vocabulary, so encoding with
    `add_special_tokens=False` keeps them whole. `LLAMA_LEAD` follows: the next assistant header."""
    return tok.encode(llama_turn(role, content) + LLAMA_LEAD, add_special_tokens=False)


def _all_newline(tok, tid):
    """True when a token decodes to nothing but newlines: the Llama-3 header writes its own line feed after the role."""
    text = tok.decode([tid]) or ""
    return bool(text) and all(c in "\r\n" for c in text)


def llama_special_ids(tok):
    n = ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>", "<|python_tag|>",
         "<|end_of_text|>", "<|begin_of_text|>"]
    return {k: tok.convert_tokens_to_ids(k) for k in n}


def llama_roles(ids, S, assistant_id, tok):
    """Role per token for the Llama-3 chat markup. Assistant span: after "<|start_header_id|> assistant <|end_header_id|>"
    and its newline, up to and including the "<|eot_id|>" that ends the turn (or the "<|eom_id|>" that ends a built-in-tool
    call, which hands over to the ipython turn); a "<|python_tag|>" call is generated text like any other. The model writes
    no thinking block, so nothing is skipped before the answer. Every other turn (system, user, ipython, the header's
    role-name tokens and the newline after each "<|eot_id|>") is role 2."""
    roles = np.full(len(ids), ROLE_OTHER, dtype=np.uint8)
    SH, EOH, EOT, EOM = S["<|start_header_id|>"], S["<|end_header_id|>"], S["<|eot_id|>"], S["<|eom_id|>"]
    i, n = 0, len(ids)
    while i < n:
        if ids[i] == S["<|begin_of_text|>"]:
            roles[i] = 0
        if ids[i] == SH and i + 2 < n and ids[i + 1] == assistant_id and ids[i + 2] == EOH:
            j = i + 3                                   # the newline(s) after the header
            while j < n and _all_newline(tok, ids[j]):
                j += 1
            while j < n:
                roles[j] = ROLE_ASSISTANT
                j += 1
                if ids[j - 1] in (EOT, EOM):
                    break
            i = j
            continue
        i += 1
    return roles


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


def chat_roles(family, tok):
    """roles(ids) for a checkpoint's chat family (token_roles for Gemma 4, qwen4_roles for Qwen4)."""
    if family == "qwen4":
        S, aid = qwen4_special_ids(tok), tok.tokenize_segment("assistant")[0]
        return lambda ids: qwen4_roles(ids, S, aid)
    if family == "llama":
        S, aid = llama_special_ids(tok), tok.encode("assistant", add_special_tokens=False)[0]
        return lambda ids: llama_roles(ids, S, aid, tok)
    S, model_id = special_ids(tok), tok.encode("model", add_special_tokens=False)[0]
    return lambda ids: token_roles(ids, S, model_id)


def smoke_convs(conv_off, stride=20, max_len=5000):
    """--smoke: a fixed deterministic slice of the corpus, every `stride`-th conversation shorter than max_len tokens
    (the corpus is ordered chat, code, reasoning, multilingual, tools, long, so this mixes the kinds)."""
    n = len(conv_off) - 1
    return [c for c in range(n) if c % stride == 0 and conv_off[c + 1] - conv_off[c] < max_len]
