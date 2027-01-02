"""OpenAI's Responses API (POST /v1/responses), stateless, on the chat path.

A request becomes the chat path's template messages and tools; Service.run's events come back as Responses items and
typed SSE events.
  * Stateless: the client resends the whole conversation in `input` (`store: false`). Nothing is kept between
    requests, so a response id cannot be continued: `previous_response_id`, `conversation` and `background` are
    refused (400, `unsupported_parameter`), stored prompt templates too, and `GET /v1/responses/{id}` and the
    `/cancel` route are a 404 (`not_found`) naming the stateless contract. A `store: true` is not refused (OpenAI's
    SDKs send `store: false`; a client that asks is served the answer it wants and just cannot retrieve it later).
  * Leading `instructions`/`developer` messages merge into one system message so the cache prefix is stable.
  * Function, `namespace` and `custom` tools are supported; hosted tools are dropped except `tool_search`, which
    Codex serves itself (its calls leave as dedicated `tool_search_call` items); `additional_tools` items,
    the tool declarations Codex replays from a session's history, are skipped.
  * Replayed agent messages retain explicit input text as assistant history. Encrypted parts are unavailable.
  * Foreign compaction items leave one unavailable-context notice. Visible history is retained.
    If no readable conversation remains, the request is refused.
  * Thinking returns on exactly one channel. A request that asks for a summary (`reasoning.summary` `auto`,
    `concise` or `detailed`, as Codex sends) gets it on the summary channel (the `response.reasoning_summary_*`
    events and the item's `summary`), with no `content`: the raw thinking, not a compression of it (a local model
    has no summarizer). Any other request (no summary, `null` or `"none"`) gets it as `reasoning_text` (the
    `response.reasoning_text.*` events and the item's `content`) with an empty `summary`, as open-weight servers
    send it. An opaque `encrypted_content` (base64, not encrypted) rides along on request; one form of a replayed
    item is restored into the prompt (content, else our encrypted_content, else the summary), never two.
  * Event order: response.created, response.in_progress, output_item.added, deltas, done events,
    output_item.done, then response.completed / incomplete / failed.

Based on a contribution by CC-David-CC (item/event assembler, namespace tools, tool-result ordering).
"""
from __future__ import annotations

import base64
import json

from serve.api.logprobs import MAX_TOP as MAX_TOP_LOGPROBS
from serve.api.response_events import (ENCRYPTED_PREFIX, SUMMARY_LEVELS, Assembler as Assembler, _search_arguments,
                                       collect as collect, new_id as new_id)
from serve.frontend import (IMAGE_PARTS, MAX_TOOL_REFERENCE_BYTES, VIDEO_OPTIONS, VIDEO_PARTS, ToolsWithDeferred,
                            _parts_of, effort_kwargs, place_late_system, stable_tool_order)

COMPACTION_ITEMS = ("compaction", "context_compaction")
HOSTED_TOOLS = ("web_search", "web_search_preview", "file_search", "computer_use_preview", "computer_use",
                "code_interpreter", "image_generation", "local_shell", "mcp", "tool_search")


class ResponsesError(ValueError):
    """A request error in the Responses format: {"error": {"message", "type", "param", "code"}}."""

    def __init__(self, message, param=None, code=None, status=400, kind="invalid_request_error"):
        super().__init__(message)
        self.param, self.code, self.status, self.kind = param, code, status, kind

    def body(self):
        return error_body(str(self), self.kind, self.param, self.code)


def error_body(message, kind="invalid_request_error", param=None, code=None) -> dict:
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}


# ------------------------------------------------------------------------------------------------ request -> chat
def _content(content, param):
    """A message's (or a tool output's) content -> the template's form: a string, or text and image parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ResponsesError("expected a string or an array of content parts", param)
    parts = []
    for j, part in enumerate(content):
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            raise ResponsesError("expected a content part object", f"{param}[{j}]")
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
            text = part.get("text")
            if text is not None and not isinstance(text, str):
                raise ResponsesError("text must be a string", f"{param}[{j}].text")
            parts.append({"type": "text", "text": text or ""})
        elif kind == "refusal":
            refusal = part.get("refusal")
            if refusal is not None and not isinstance(refusal, str):
                raise ResponsesError("refusal must be a string", f"{param}[{j}].refusal")
            parts.append({"type": "text", "text": refusal or ""})
        elif kind == "input_file":
            if not (part.get("file_data") or part.get("file_url")):
                field = "file_id" if part.get("file_id") else "file_data"
                raise ResponsesError("only files given as file_data (a data: URL with the file's bytes) or file_url "
                                     "are read; this server keeps no files", f"{param}[{j}].{field}",
                                     "unsupported_parameter")
            parts.append(part)
        elif kind in IMAGE_PARTS:
            img = part.get("image_url")
            ok = (isinstance(img, str) and bool(img)) or (
                isinstance(img, dict) and isinstance(img.get("url"), str) and bool(img["url"]))
            if not ok:
                print("[server] error: an image part has no image_url", flush=True)
                raise ResponsesError("only images given as image_url (a data: or http(s) URL) are supported; "
                                     "this server keeps no files", f"{param}[{j}]", "unsupported_parameter")
            parts.append({"type": "input_image", "image_url": img})
        elif kind in VIDEO_PARTS:
            if not isinstance(part.get("video_url"), str) or not part["video_url"]:
                raise ResponsesError("only videos given as video_url (a data: or http(s) URL) are supported; "
                                     "this server keeps no files", f"{param}[{j}]", "unsupported_parameter")
            parts.append({**{k: part[k] for k in VIDEO_OPTIONS if k in part},
                          "type": "input_video", "video_url": part["video_url"]})
        else:
            raise ResponsesError(f"content parts of type {kind!r} are not supported (text, images, videos and files are)",
                                 f"{param}[{j}].type", "unsupported_parameter")
    return _parts_of(parts)


def _agent_history(item, param) -> str:
    """Keep explicit text in a replayed agent message without interpreting encrypted bytes."""
    content = item.get("content")
    if not isinstance(content, list):
        raise ResponsesError("agent message content must be an array", param + ".content")
    texts = []
    readable = False
    for j, part in enumerate(content):
        path = f"{param}.content[{j}]"
        if not isinstance(part, dict):
            raise ResponsesError("expected a content part object", path)
        kind = part.get("type")
        if kind == "encrypted_content":
            texts.append("[Encrypted part unavailable]")
        elif kind == "input_text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ResponsesError("text must be a string", path + ".text")
            if text.strip():
                readable = True
                texts.append(text)
        else:
            raise ResponsesError(f"agent message content parts of type {kind!r} are not supported",
                                 path + ".type", "unsupported_parameter")
    return "[Inter-agent message]\n" + "\n".join(texts) if readable else ""


def _reasoning_text(item, param) -> str:
    """The thinking of a reasoning item: reasoning_text content, else our own encrypted_content, else a summary part."""
    content = item.get("content")
    if content is not None and not isinstance(content, list):
        raise ResponsesError("reasoning content must be an array", param + ".content")
    texts = []
    for j, p in enumerate(content or []):
        if isinstance(p, dict) and p.get("type") in ("reasoning_text", "text"):
            text = p.get("text")
            if text is not None and not isinstance(text, str):
                raise ResponsesError("reasoning text must be a string", f"{param}.content[{j}].text")
            texts.append(text or "")
    if texts:
        return "".join(texts)
    enc = item.get("encrypted_content")
    if isinstance(enc, str) and enc.startswith(ENCRYPTED_PREFIX):
        try:
            payload = json.loads(base64.b64decode(enc[len(ENCRYPTED_PREFIX):], validate=True).decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                raise ValueError("not a reasoning payload")
            return payload["text"]
        except (ValueError, KeyError, TypeError, UnicodeError):
            raise ResponsesError("this reasoning item's encrypted_content is damaged", param + ".encrypted_content",
                                 "invalid_encrypted_content") from None
    # A client that replays what it kept: summary parts carry the thinking when no content or encrypted_content does.
    summary = item.get("summary")
    if isinstance(summary, list):
        sums = [p.get("text") for p in summary if isinstance(p, dict) and p.get("type") == "summary_text"
                and isinstance(p.get("text"), str)]
        if sums:
            return "".join(sums)
    return ""


def _arguments(raw, param) -> dict:
    """A function_call's arguments as the mapping the template renders; non-object arguments are kept as text."""
    if isinstance(raw, dict):
        return raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if not isinstance(raw, str):
        raise ResponsesError("function_call arguments must be a JSON string", param)
    try:
        value = json.loads(raw)
    except ValueError:
        return {"arguments": raw}
    return value if isinstance(value, dict) else {"arguments": value}


def _tool_output(item, param):
    out = item.get("output")
    if isinstance(out, dict):
        if out.get("type") in IMAGE_PARTS + VIDEO_PARTS or out.get("type") == "input_file":
            return _content([out], param + ".output")
        return json.dumps(out, ensure_ascii=False)   # some clients send a JSON result as an object
    return out if isinstance(out, str) else _content(out, param + ".output")


def _normalize_search_entry(entry, namespace=None, ns_description="", deferred_by_name=None):
    """Yield each callable schema separately so expansion can stop inside a namespace."""
    if not isinstance(entry, dict):
        return
    kind = entry.get("type")
    if kind == "namespace":
        ns, members = entry.get("name"), entry.get("tools")
        desc = entry.get("description")
        if namespace is None and isinstance(ns, str) and ns and isinstance(members, list):
            ns_desc = desc if isinstance(desc, str) else ""
            for member in members:
                yield from _normalize_search_entry(member, ns, ns_desc, deferred_by_name)
        return
    if kind == "tool_reference":
        ref_name = entry.get("tool_name")
        if isinstance(ref_name, str) and deferred_by_name and ref_name in deferred_by_name:
            yield deferred_by_name[ref_name]
        return
    if kind not in (None, "function", "custom"):
        return
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        return
    flat = f"{namespace}.{name}" if namespace else name
    if deferred_by_name and flat in deferred_by_name:
        yield deferred_by_name[flat]
        return
    if kind == "custom":
        desc = entry.get("description")
        description = desc if isinstance(desc, str) else ""
        if ns_description:
            description = ns_description + ("\n\n" + description if description else "")
        fmt = entry.get("format") or {}
        if isinstance(fmt, dict) and fmt.get("type") == "grammar" and fmt.get("definition"):
            syntax = fmt.get("syntax", "")
            defn = fmt["definition"]
            if not isinstance(defn, str) or (syntax is not None and not isinstance(syntax, str)):
                return
            description += f"\n\nThe input must follow this {syntax or ''} grammar:\n{defn}"
        params = {"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}},
                  "required": ["input"]}
        yield {"name": flat, "description": description, "parameters": params}
        return
    desc = entry.get("description")
    description = desc if isinstance(desc, str) else ""
    if ns_description:
        description = ns_description + ("\n\n" + description if description else "")
    key = "inputSchema" if "inputSchema" in entry and "parameters" not in entry else "parameters"
    params = entry.get(key)
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}}
    elif not params and entry.get("strict") is not True:
        params = {"type": "object", "properties": {}}
    out = {"name": flat, "description": description, "parameters": params}
    if entry.get("strict") is True:
        out["strict"] = True
    yield out


def _declared_tools(req: dict, strict: bool = False) -> list[tuple]:
    """Return declared `(tool, param)` pairs from top-level `tools`, or `additional_tools` input items when omitted."""
    if "tools" in req:
        given = req.get("tools") or []
        if not isinstance(given, list):
            if strict:
                raise ResponsesError("tools must be an array", "tools")
            return []
        return [(tool, f"tools[{i}]") for i, tool in enumerate(given)]
    # Some clients (Codex with use_responses_lite) send the live tool set only inside an
    # additional_tools input item and no top-level `tools` array. With the field omitted,
    # those declarations are the live set; when a top-level array exists (even an empty one)
    # they stay replayed history, skipped like any other input item. Exact replays are deduplicated.
    declared = []
    seen = set()
    input_items = req.get("input")
    if isinstance(input_items, list):
        for i, item in enumerate(input_items):
            if not isinstance(item, dict) or item.get("type") != "additional_tools":
                continue
            extra = item.get("tools")
            if not isinstance(extra, list):
                if strict:
                    raise ResponsesError("additional_tools tools must be an array", f"input[{i}].tools")
                continue
            for j, tool in enumerate(extra):
                try:
                    fingerprint = json.dumps(tool, sort_keys=True, default=str)
                except (TypeError, ValueError):
                    fingerprint = None
                if fingerprint is not None:
                    if fingerprint in seen:
                        continue
                    seen.add(fingerprint)
                declared.append((tool, f"input[{i}].tools[{j}]"))
    return declared


def _custom_tool_entry(tool: dict, namespace=None, ns_description="") -> dict | None:
    """Build the normalized callable tool dict for a directly declared `type: "custom"` tool."""
    name = tool.get("name")
    if not isinstance(name, str) or not name:
        return None
    flat = f"{namespace}.{name}" if namespace else name
    desc = tool.get("description")
    description = desc if isinstance(desc, str) else ""
    if ns_description:
        description = ns_description + ("\n\n" + description if description else "")
    fmt = tool.get("format") or {}
    if isinstance(fmt, dict) and fmt.get("type") == "grammar" and fmt.get("definition"):
        syntax = fmt.get("syntax", "")
        defn = fmt["definition"]
        if isinstance(defn, str) and (syntax is None or isinstance(syntax, str)):
            description += f"\n\nThe input must follow this {syntax or ''} grammar:\n{defn}"
    params = {"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}},
              "required": ["input"]}
    return {"name": flat, "description": description, "parameters": params}


def _deferred_index(req: dict) -> dict[str, dict]:
    """Map declared deferred tool names (top-level `tools` or `additional_tools`) to normalized schemas."""
    out = {}

    def record(tool, namespace=None, ns_description="", defer=False):
        if not defer or not isinstance(tool, dict):
            return
        if tool.get("type") == "custom":
            entry = _custom_tool_entry(tool, namespace, ns_description)
            if entry is not None:
                out.setdefault(entry["name"], entry)
            return
        for normalized in _normalize_search_entry(tool, namespace, ns_description):
            out.setdefault(normalized["name"], normalized)

    for tool, _ in _declared_tools(req, strict=False):
        if not isinstance(tool, dict):
            continue
        kind = tool.get("type")
        if kind in ("function", "custom"):
            record(tool, defer=tool.get("defer_loading") is True)
        elif kind == "namespace":
            ns = tool.get("name")
            desc = tool.get("description")
            members = tool.get("tools")
            if isinstance(ns, str) and ns and isinstance(members, list):
                ns_defer = tool.get("defer_loading") is True
                ns_desc = desc if isinstance(desc, str) else ""
                for member in members:
                    if not isinstance(member, dict):
                        continue
                    m_defer = (member.get("defer_loading") is not False) if ns_defer else (
                        member.get("defer_loading") is True)
                    record({"type": "function", **member}, ns, ns_desc, defer=m_defer)
    return out


def input_messages(req: dict, late_system: bool = False) -> list[dict]:
    """`instructions` + `input` -> the chat template's messages. `late_system`: as in frontend.openai_to_messages."""
    messages = []
    instructions = req.get("instructions")
    if instructions not in (None, ""):
        messages.append({"role": "system", "content": _content(instructions, "instructions")
                         if not isinstance(instructions, str) else instructions})
    items = req.get("input")
    if items is None:
        raise ResponsesError("input is required: a string or an array of input items", "input", "missing_required_parameter")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    if not isinstance(items, list):
        raise ResponsesError("input must be a string or an array of input items", "input")
    thinking: list[str] = []                         # reasoning waiting for the assistant turn it belongs to
    open_turn: dict | None = None                    # the assistant message the next function_call joins
    turn_content: list = []                          # open_turn's content fragments, joined once on close
    turn_thinking: list[str] = []                    # open_turn's thinking groups, joined once on close
    skipped_compaction = False
    skipped_agent_history = False
    deferred_by_name = None
    search_bytes_left = MAX_TOOL_REFERENCE_BYTES

    def search_result(tools, param):
        nonlocal deferred_by_name

        def charge(size):
            nonlocal search_bytes_left
            search_bytes_left -= size
            if search_bytes_left < 0:
                raise ResponsesError("tool_search_output exceeds the 64 MiB limit", param)

        if isinstance(tools, list) and tools:
            if deferred_by_name is None:
                deferred_by_name = _deferred_index(req)
            expanded = []
            for entry in tools:
                for schema in _normalize_search_entry(entry, deferred_by_name=deferred_by_name):
                    text = json.dumps(schema, ensure_ascii=False)
                    charge(len(text.encode()) + 2)  # brackets or separator
                    expanded.append(text)
            if expanded:
                return "[" + ", ".join(expanded) + "]"
            content = json.dumps(tools, ensure_ascii=False)
        else:
            content = tools if isinstance(tools, str) else "No matching deferred tools were found."
        charge(len(content.encode()))
        return content

    def join_texts(chunks: list[str]) -> str:
        if not chunks:
            return ""
        if len(chunks) == 1:
            return chunks[0]
        parts: list[str] = []
        prev = ""
        for chunk in chunks:
            if not chunk:
                continue
            if prev and not prev.endswith("\n") and not chunk.startswith("\n"):
                parts.append("\n")
            parts.append(chunk)
            prev = chunk
        return "".join(parts)

    def merge_contents(fragments: list):
        if not fragments:
            return ""
        if len(fragments) == 1:
            return fragments[0]
        if all(isinstance(f, str) for f in fragments):
            return join_texts(fragments)
        out_parts: list[dict] = []
        text_run: list[str] = []

        def flush_text_run() -> None:
            if text_run:
                out_parts.append({"type": "text", "text": join_texts(text_run)})
                text_run.clear()

        for frag in fragments:
            if isinstance(frag, str):
                if frag:
                    text_run.append(frag)
                continue
            if not frag:
                continue
            start = 0
            if frag[0].get("type") == "text":
                if frag[0].get("text"):
                    text_run.append(frag[0]["text"])
                elif not text_run:
                    out_parts.append(dict(frag[0]))
                start = 1
            if start < len(frag):
                flush_text_run()
                end = len(frag)
                if frag[-1].get("type") == "text":
                    end -= 1
                out_parts.extend(frag[start:end])
                if end < len(frag):
                    if frag[-1].get("text"):
                        text_run.append(frag[-1]["text"])
                    else:
                        out_parts.append(dict(frag[-1]))
        flush_text_run()
        return out_parts

    def claim_thinking() -> None:
        if thinking:
            turn_thinking.append("".join(thinking))
            thinking.clear()

    def close_turn() -> None:
        nonlocal open_turn
        if open_turn is None:
            return
        if open_turn.get("tool_calls"):
            claim_thinking()
        open_turn["content"] = merge_contents(turn_content)
        if turn_thinking:
            open_turn["reasoning_content"] = join_texts(turn_thinking)
        turn_content.clear()
        turn_thinking.clear()
        open_turn = None

    def clear_turn() -> None:
        close_turn()
        thinking.clear()

    def turn(content=""):
        nonlocal open_turn
        close_turn()
        open_turn = {"role": "assistant", "content": ""}
        if content:
            turn_content.append(content)
        claim_thinking()
        messages.append(open_turn)
        return open_turn

    def call_turn() -> dict:
        if open_turn is not None:
            claim_thinking()
            return open_turn
        return turn()

    for i, item in enumerate(items):
        param = f"input[{i}]"
        if not isinstance(item, dict):
            raise ResponsesError("expected an input item object", param)
        kind = item.get("type") or ("message" if "role" in item else None)
        if kind == "message":
            role = item.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise ResponsesError(f"unknown message role {role!r}", param + ".role")
            content = _content(item.get("content"), param + ".content")
            if role == "assistant":
                if open_turn is not None and open_turn.get("tool_calls"):
                    claim_thinking()
                    if content:
                        turn_content.append(content)
                else:
                    turn(content)
            else:
                clear_turn()
                messages.append({"role": "system" if role == "developer" else role, "content": content})
        elif kind == "reasoning":
            text = _reasoning_text(item, param)
            if text:
                if open_turn is not None and not open_turn.get("tool_calls") and turn_content:
                    close_turn()                     # thinking after a finished text turn starts a new model turn
                thinking.append(text)
        elif kind in ("function_call", "custom_tool_call"):
            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise ResponsesError("a function_call needs a name", param + ".name")
            ns = item.get("namespace")
            if ns is not None and not isinstance(ns, str):
                raise ResponsesError("namespace must be a string", param + ".namespace")
            if ns:
                name = f"{ns}.{name}"
            call_id = item.get("call_id")
            if call_id is not None and not isinstance(call_id, str):
                raise ResponsesError("call_id must be a string", param + ".call_id")
            if kind == "function_call":
                args = _arguments(item.get("arguments"), param + ".arguments")
            else:
                args = {"input": item.get("input") if isinstance(item.get("input"), str) else ""}
            target = call_turn()
            target.setdefault("tool_calls", []).append({"function": {"name": name, "arguments": args},
                                                        "_call_id": call_id})
        elif kind in ("function_call_output", "custom_tool_call_output"):
            call_id = item.get("call_id")
            if call_id is not None and not isinstance(call_id, str):
                raise ResponsesError("call_id must be a string", param + ".call_id")
            clear_turn()
            messages.append({"role": "tool", "content": _tool_output(item, param), "_call_id": call_id})
        elif kind == "tool_search_call":
            # replayed history: the model's own tool_search call, which the client executed itself
            call_id = item.get("call_id")
            if call_id is not None and not isinstance(call_id, str):
                raise ResponsesError("call_id must be a string", param + ".call_id")
            args = item.get("arguments")
            if not isinstance(args, dict):
                args = _search_arguments(args)
            target = call_turn()
            target.setdefault("tool_calls", []).append({"function": {"name": "tool_search", "arguments": args},
                                                        "_call_id": call_id})
        elif kind == "tool_search_output":
            # the client's search result: expand the discovered schemas here so the leading prompt prefix stays stable
            call_id = item.get("call_id")
            if call_id is not None and not isinstance(call_id, str):
                raise ResponsesError("call_id must be a string", param + ".call_id")
            content = search_result(item.get("tools"), param)
            clear_turn()
            messages.append({"role": "tool", "content": content, "_call_id": call_id})
        elif kind == "item_reference":
            raise ResponsesError("item references need stored responses, and this server keeps none: send the items "
                                 "themselves", param, "unsupported_parameter")
        elif kind == "additional_tools":
            continue                                # replayed tool declarations; the request's tools are the live set
        elif kind == "agent_message":
            content = _agent_history(item, param)
            clear_turn()
            if content:
                messages.append({"role": "assistant", "content": content})
            else:
                skipped_agent_history = True
        elif kind in COMPACTION_ITEMS:
            skipped_compaction = True
            clear_turn()
        else:
            raise ResponsesError(f"input items of type {kind!r} are not supported", param + ".type",
                                 "unsupported_parameter")
    close_turn()
    if (skipped_compaction or skipped_agent_history) and not any(m["role"] != "system" and (m["content"] or m.get("tool_calls"))
                                      for m in messages):
        omitted = "compaction history" if skipped_compaction else "inter-agent history"
        raise ResponsesError(f"no conversation remains after skipping unreadable {omitted}; "
                             "resend readable history or send a new message", "input", "unsupported_parameter")
    _order_tool_results(messages)
    # leading system/developer messages merge into one system message; later ones stay in their place
    lead = 0
    while lead < len(messages) and messages[lead]["role"] == "system" and isinstance(messages[lead]["content"], str):
        lead += 1
    if skipped_compaction:
        # A single static notice cannot separate a tool call from its results or count as readable history.
        messages.insert(lead, {"role": "system", "content": "[Compacted context unavailable]"})
        lead += 1
    if lead > 1:
        messages[:lead] = [{"role": "system", "content": "\n\n".join(m["content"] for m in messages[:lead])}]
    return place_late_system(messages, late_system)


def _order_tool_results(messages):
    """Reorder each run of tool messages to match the preceding assistant turn's calls, then drop the private ids."""
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        order = [c.get("_call_id") for c in prev.get("tool_calls") or []]
        rank = {cid: k for k, cid in enumerate(order) if isinstance(cid, str) and cid}
        messages[i:j] = sorted(
            messages[i:j],
            key=lambda m: rank.get(m.get("_call_id"), len(order)) if isinstance(m.get("_call_id"), str) else len(order),
        )
        i = j
    for m in messages:
        m.pop("_call_id", None)
        for c in m.get("tool_calls") or []:
            c.pop("_call_id", None)


def request_tools(req: dict):
    """-> (template tools or None, {template name: (namespace, name, kind)}, names of hosted tools left out)."""
    eager, deferred, names, skipped = [], [], {}, []
    declared = _declared_tools(req, strict=True)

    def add(tool, param, namespace=None, ns_description="", defer=False):
        kind = tool.get("type")
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise ResponsesError("a tool needs a name", param + ".name")
        flat = f"{namespace}.{name}" if namespace else name
        if names.get(flat) == (None, "tool_search", "tool_search"):
            raise ResponsesError("tool_search conflicts with a declared tool", param + ".name")
        description = tool.get("description")
        if description is not None and not isinstance(description, str):
            raise ResponsesError("tool description must be a string", param + ".description")
        description = description or ""
        if ns_description:
            description = ns_description + ("\n\n" + description if description else "")
        if kind == "function":
            # Match the Chat and Messages adapters for MCP functions in mixed lists.
            key = "inputSchema" if "inputSchema" in tool and "parameters" not in tool else "parameters"
            params = tool.get(key)
            if params is not None and not isinstance(params, dict):
                raise ResponsesError(f'tool "{name}": "{key}" must be an object (its JSON schema)',
                                     f"{param}.{key}")
            if isinstance(params, dict) and params.get("properties") is not None and not isinstance(params["properties"], dict):
                raise ResponsesError(f'tool "{name}": "{key}.properties" must be an object',
                                     f"{param}.{key}.properties")
            if params is None or (not params and tool.get("strict") is not True):
                params = {"type": "object", "properties": {}}
        else:                                        # custom: free-form text, maybe in a grammar the model reads
            fmt = tool.get("format") or {}
            if isinstance(fmt, dict) and fmt.get("type") == "grammar" and fmt.get("definition"):
                syntax = fmt.get("syntax", "")
                defn = fmt["definition"]
                if not isinstance(defn, str) or (syntax is not None and not isinstance(syntax, str)):
                    raise ResponsesError("custom tool grammar definition and syntax must be strings", param + ".format")
                description += f"\n\nThe input must follow this {syntax or ''} grammar:\n{defn}"
            params = {"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}},
                      "required": ["input"]}
        entry = {"name": flat, "description": description, "parameters": params}
        if kind == "function" and tool.get("strict") is True:
            entry["strict"] = True
        (deferred if defer else eager).append(entry)
        names[flat] = (namespace, name, kind)

    for tool, param in declared:
        if not isinstance(tool, dict):
            raise ResponsesError("expected a tool object", param)
        kind = tool.get("type")
        if kind in ("function", "custom"):
            add(tool, param, defer=tool.get("defer_loading") is True)
        elif kind == "namespace":
            ns_name = tool.get("name")
            if not isinstance(ns_name, str) or not ns_name:
                raise ResponsesError("a namespace needs a name", param + ".name")
            ns_desc = tool.get("description")
            if ns_desc is not None and not isinstance(ns_desc, str):
                raise ResponsesError("namespace description must be a string", param + ".description")
            ns_tools = tool.get("tools")
            if ns_tools is not None and not isinstance(ns_tools, list):
                raise ResponsesError("namespace tools must be an array", param + ".tools")
            ns_defer = tool.get("defer_loading") is True
            for j, member in enumerate(ns_tools or []):
                if not isinstance(member, dict) or member.get("type", "function") not in ("function", "custom"):
                    raise ResponsesError("a namespace holds function tools", f"{param}.tools[{j}]")
                m_defer = (member.get("defer_loading") is not False) if ns_defer else (
                    member.get("defer_loading") is True)
                add({"type": "function", **member}, f"{param}.tools[{j}]", ns_name, ns_desc or "", defer=m_defer)
        elif kind == "tool_search":
            # Codex loads its deferred tool namespaces (goals, apps, MCP) through tool_search and
            # serves the call itself. The declaration goes to the model as a plain function tool,
            # but its calls must leave as dedicated tool_search_call items (execution "client"):
            # the client's tool_search handler rejects plain function_call items as an unsupported
            # payload, so a passthrough function_call would kill the turn.
            if tool.get("execution") not in (None, "client"):
                skipped.append(kind)
                continue
            if tool.get("name") not in (None, "tool_search"):
                raise ResponsesError("the hosted tool_search has a fixed name", param + ".name")
            if "tool_search" in names:
                raise ResponsesError("tool_search conflicts with a declared tool", param + ".name")
            params = tool.get("parameters")
            if not isinstance(params, dict):
                params = {"type": "object",
                          "properties": {"query": {"type": "string",
                                                   "description": "Search query for deferred tools."},
                                         "limit": {"type": "number",
                                                   "description": "Maximum number of tools to return."}},
                          "required": ["query"]}
            add({"type": "function", "name": "tool_search",
                 "description": tool.get("description")
                                or "Search the available deferred tools (apps, namespaces) by keyword",
                 "parameters": params}, param)
            names["tool_search"] = (None, "tool_search", "tool_search")
        elif kind in HOSTED_TOOLS or isinstance(kind, str):
            skipped.append(kind)                     # the model cannot run OpenAI's hosted tools: left out
        else:
            raise ResponsesError("a tool needs a type", param + ".type")
    # Codex defers tools until tool_search finds them, but the request's tools array stays the
    # live set: found tools are not re-advertised, and the engine can only call tools the template
    # advertises. Re-advertise what earlier tool_search_output items in the history found. A
    # namespaced tool keeps its namespace (advertised as the flat "ns.tool"): the client resolves a
    # call to ToolName{namespace, name}, so a flattened plain name misses the registration (the goal
    # tools live under the "goals" namespace) and is rejected as an unsupported call.
    input_items = req.get("input")
    if names.get("tool_search") == (None, "tool_search", "tool_search") and isinstance(input_items, list):
        def redeclare(entry, namespace=None, ns_description=""):
            if not isinstance(entry, dict):
                return
            if entry.get("type") == "namespace":
                ns, members = entry.get("name"), entry.get("tools")
                desc = entry.get("description")
                if namespace is None and isinstance(ns, str) and ns and isinstance(members, list):
                    for member in members:
                        redeclare(member, ns, desc if isinstance(desc, str) else "")
                return
            kind = entry.get("type")
            if kind not in (None, "function", "custom"):
                return
            name = entry.get("name")
            if not isinstance(name, str) or not name:
                return
            flat = f"{namespace}.{name}" if namespace else name
            if flat in names:
                return
            desc = entry.get("description")
            if kind == "custom":
                redeclared = {"type": "custom", "name": name,
                              "description": desc if isinstance(desc, str) else ""}
                fmt = entry.get("format")
                if isinstance(fmt, dict):
                    redeclared["format"] = fmt
                try:
                    add(redeclared, "input.tool_search_output.tools", namespace, ns_description, defer=True)
                except ResponsesError:
                    return
                return
            params = entry.get("parameters", entry.get("inputSchema"))
            redeclared = {"type": "function", "name": name,
                          "description": desc if isinstance(desc, str) else "",
                          "parameters": params if isinstance(params, dict) else None}
            if entry.get("strict") is True:
                redeclared["strict"] = True
            add(redeclared, "input.tool_search_output.tools", namespace, ns_description, defer=True)

        for item in input_items:
            if isinstance(item, dict) and item.get("type") == "tool_search_output":
                found = item.get("tools")
                if isinstance(found, list):
                    for entry in found:
                        redeclare(entry)
    # Keep only initially available tools in the leading prompt prefix so discovery turns reuse the KV cache;
    # the grammar and reply parser still see every eager and discovered tool through ToolsWithDeferred.
    eager = stable_tool_order(eager, lambda t: t["name"])
    if deferred:
        deferred = stable_tool_order(deferred, lambda t: t["name"])
        return ToolsWithDeferred(eager, deferred), names, skipped
    return (eager or None), names, skipped


def allowed_tool_choice(choice, tools, names):
    """Resolve a Responses allowlist against the tools this server can offer."""
    if not isinstance(choice, dict) or choice.get("type") != "allowed_tools":
        return tools, choice
    mode = choice.get("mode")
    if mode not in ("auto", "required"):
        raise ResponsesError("allowed_tools mode must be auto or required", "tool_choice.mode")
    entries = choice.get("tools")
    if not isinstance(entries, list) or not entries:
        raise ResponsesError("allowed_tools needs a non-empty list of tools", "tool_choice.tools")
    selected = set()
    for i, entry in enumerate(entries):
        param = f"tool_choice.tools[{i}]"
        if not isinstance(entry, dict):
            raise ResponsesError("expected a tool object", param)
        kind, name, namespace = entry.get("type"), entry.get("name"), entry.get("namespace")
        if kind not in ("function", "custom") or not isinstance(name, str) or not name:
            raise ResponsesError("expected a named function or custom tool", param)
        if namespace is not None and (not isinstance(namespace, str) or not namespace):
            raise ResponsesError("namespace must be a non-empty string", param + ".namespace")
        flat = f"{namespace}.{name}" if namespace else name
        if names.get(flat) != (namespace, name, kind):
            raise ResponsesError("the allowed tool must match a tool declared in this request", param)
        selected.add(flat)
    filtered = [tool for tool in tools or [] if tool["name"] in selected]
    if len(filtered) != len(selected):
        raise ResponsesError("allowed tool names must be unambiguous", "tool_choice.tools")
    if isinstance(tools, ToolsWithDeferred):
        eager_names = {t["name"] for t in (tools.eager or [])}
        filtered_eager = [t for t in filtered if t["name"] in eager_names]
        filtered_deferred = [t for t in filtered if t["name"] not in eager_names]
        filtered = ToolsWithDeferred(filtered_eager, filtered_deferred) if filtered_deferred else filtered_eager
    return filtered, mode


def text_format(req: dict):
    """`text.format` -> the chat path's response_format (None: plain text)."""
    text = req.get("text")
    if text is None:
        return None
    if not isinstance(text, dict):
        raise ResponsesError("text must be an object", "text")
    fmt = text.get("format")
    if fmt is None:
        return None
    if not isinstance(fmt, dict):
        raise ResponsesError("text.format must be an object", "text.format")
    kind = fmt.get("type")
    if kind in (None, "text"):
        return None
    if kind == "json_object":
        return {"type": "json_object"}
    if kind == "json_schema":
        spec = {k: fmt[k] for k in ("name", "schema", "strict", "description") if k in fmt}
        return {"type": "json_schema", "json_schema": spec}
    raise ResponsesError("text.format.type must be text, json_object or json_schema", "text.format.type")


def check_request(req: dict, *, allow_unset_limit: bool = False) -> None:
    """What this stateless server cannot do, refused before anything runs."""
    if req.get("previous_response_id"):
        raise ResponsesError("this server keeps no responses (stateless): send the whole conversation in input "
                             "instead of previous_response_id", "previous_response_id", "unsupported_parameter")
    if req.get("conversation"):
        raise ResponsesError("this server keeps no conversations (stateless): send the whole conversation in input",
                             "conversation", "unsupported_parameter")
    if req.get("background"):
        raise ResponsesError("background responses are not supported: use stream or wait for the answer",
                             "background", "unsupported_parameter")
    if req.get("prompt"):
        raise ResponsesError("stored prompt templates are not supported: send instructions and input",
                             "prompt", "unsupported_parameter")
    n = req.get("max_output_tokens")
    minimum = -1 if allow_unset_limit else 1
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < minimum):
        expected = "an integer >= -1" if allow_unset_limit else "a positive whole number"
        raise ResponsesError(f"max_output_tokens must be {expected}", "max_output_tokens")
    reasoning = req.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ResponsesError("reasoning must be an object", "reasoning")
    summary = (reasoning or {}).get("summary")
    if summary is not None and summary not in (*SUMMARY_LEVELS, "none"):
        raise ResponsesError("reasoning.summary must be one of auto, concise, detailed or none", "reasoning.summary")


def requested_logprobs(req: dict) -> int | None:
    """The alternatives a response's output text carries (`top_logprobs`, 0..20) when `include` names
    message.output_text.logprobs, else None; a bad top_logprobs is refused."""
    top = req.get("top_logprobs")
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= MAX_TOP_LOGPROBS):
        raise ResponsesError(f"top_logprobs must be a whole number from 0 to {MAX_TOP_LOGPROBS}", "top_logprobs")
    include = req.get("include") if isinstance(req.get("include"), list) else []
    return (top or 0) if "message.output_text.logprobs" in include else None


def template_kwargs(req: dict) -> dict:
    effort = (req.get("reasoning") or {}).get("effort")
    try:
        return effort_kwargs(effort)
    except ValueError as e:
        raise ResponsesError(str(e), "reasoning.effort") from None
