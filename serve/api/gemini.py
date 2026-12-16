"""Google Gemini generateContent: a request as the engine takes it (generationConfig, toolConfig, the tools this server
cannot run), and the reply in Gemini's shape, as GenerateContentResponse chunks or folded into one response.

Gemini's streaming (`:streamGenerateContent`, or any action with `?alt=sse`) sends each GenerateContentResponse as a
`data:` line; there is no end sentinel, the last chunk carries `finishReason`. The official SDK sends some fields in
camelCase and others in snake_case (fileData.file_uri, inlineData.mime_type, thinkingConfig.thinking_level), so every
field is read under both spellings."""
from __future__ import annotations

import base64

from serve.api.gemini_schema import json_schema
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY
from serve.frontend import Event, GEMINI_HOSTED_TOOLS
from serve.service import Service

# an engine request key as the Gemini field it came from, for the engine's own refusals
GEMINI_NAMES = {"temperature": "generationConfig.temperature", "top_p": "generationConfig.topP", "top_k": "generationConfig.topK",
                "presence_penalty": "generationConfig.presencePenalty", "frequency_penalty": "generationConfig.frequencyPenalty",
                "seed": "generationConfig.seed", "max_tokens": "generationConfig.maxOutputTokens",
                "stop": "generationConfig.stopSequences", "reasoning_budget_tokens": "generationConfig.thinkingConfig.thinkingBudget"}
STATUS_WORDS = {400: "INVALID_ARGUMENT", 401: "UNAUTHENTICATED", 403: "PERMISSION_DENIED", 404: "NOT_FOUND",
                408: "INVALID_ARGUMENT", 409: "ABORTED", 413: "RESOURCE_EXHAUSTED", 415: "INVALID_ARGUMENT", 429: "RESOURCE_EXHAUSTED",
                500: "INTERNAL", 501: "UNIMPLEMENTED", 503: "UNAVAILABLE", 504: "DEADLINE_EXCEEDED"}


def field(obj, camel: str, snake: str | None = None):
    """`obj`'s value under its camelCase or snake_case name, None when neither is set (null reads as unset)."""
    if not isinstance(obj, dict):
        return None
    for key in (camel, snake or camel):
        if obj.get(key) is not None:
            return obj[key]
    return None


def error_body(status: int, message: str, word: str | None = None) -> dict:
    """A Gemini error: google.rpc.Status as its REST clients read it."""
    return {"error": {"code": status, "message": message, "status": word or STATUS_WORDS.get(status, "UNKNOWN")}}


def renamed(error: ValueError) -> ValueError:
    """A refusal that names an engine request key, naming the Gemini field instead."""
    text = str(error)
    for key, name in GEMINI_NAMES.items():
        if text.startswith(key + ":"):
            return ValueError(name + text[len(key):])
    return error


def finish_reason(finish: str) -> str:
    """Service.run's done reason as a Gemini finishReason: the token cap is MAX_TOKENS; a stop, a cancel, an engine
    error and a client that left are STOP, the only ordinary word Gemini has for them."""
    return "MAX_TOKENS" if finish == "length" else "STOP"


def model_row(model: dict) -> dict:
    """One served model as a Gemini models[] entry."""
    mid = model.get("id", "")
    row = {"name": f"models/{mid}", "baseModelId": mid, "version": mid, "displayName": mid, "description": "",
           "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens", "computeTokens",
                                          "createCachedContent"]}
    ctx = model.get("context_length") or (model.get("meta") or {}).get("n_ctx")
    if ctx:
        row["inputTokenLimit"] = row["outputTokenLimit"] = ctx
    return row


# ------------------------------------------------------------------------------------------------ request

def check_request(req: dict) -> None:
    """The request's shape beyond its contents: each field of its type or a 400, unknown fields left alone."""
    for name in ("generationConfig", "generation_config", "toolConfig", "tool_config"):
        if req.get(name) is not None and not isinstance(req[name], dict):
            raise ValueError(f"{name} must be an object")
    tools = req.get("tools")
    if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
        raise ValueError("tools must be a list of tool objects")
    safety = req.get("safetySettings")
    if safety is not None and (not isinstance(safety, list) or not all(isinstance(s, dict) for s in safety)):
        raise ValueError("safetySettings must be a list of objects")
    system = req.get("systemInstruction", req.get("system_instruction"))
    if system is not None and not isinstance(system, (dict, str)):
        raise ValueError("systemInstruction must be a Content object")
    cache = field(req, "cachedContent", "cached_content")
    if cache is not None and not isinstance(cache, str):
        raise ValueError("cachedContent must be the name of a cached content")


def generation_config(req: dict) -> dict | None:
    """Lift generationConfig into the request's sampling keys (temperature, top_p, ...) and return the response format
    it asks for, in the shape the chat path checks ({"type": "json_schema", ...} or {"type": "json_object"}), or None
    for text."""
    gc = field(req, "generationConfig", "generation_config") or {}
    for camel, snake, key in (("temperature", "temperature", "temperature"), ("topP", "top_p", "top_p"),
                              ("topK", "top_k", "top_k"), ("presencePenalty", "presence_penalty", "presence_penalty"),
                              ("frequencyPenalty", "frequency_penalty", "frequency_penalty"), ("seed", "seed", "seed")):
        value = field(gc, camel, snake)
        if value is not None:
            if camel == "topK" and isinstance(value, float) and value.is_integer():
                value = int(value)
            req[key] = value
    stops = field(gc, "stopSequences", "stop_sequences")
    if stops is not None:
        if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
            raise ValueError("generationConfig.stopSequences must be a list of strings")
        req["stop"] = stops
    cap = field(gc, "maxOutputTokens", "max_output_tokens")
    if cap is not None:
        req["max_tokens"] = cap
    count = field(gc, "candidateCount", "candidate_count")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 1):
        raise ValueError(f"generationConfig.candidateCount: this server answers one candidate per request, not {count!r}")
    on = field(gc, "responseLogprobs", "response_logprobs")
    top = field(gc, "logprobs", "logprobs")
    req[LOGPROBS_KEY] = _logprobs(on, top)
    return _response_format(gc)


def _logprobs(on, top) -> int | None:
    """generationConfig.responseLogprobs / logprobs as the engine's alternatives count (None: no logprobs)."""
    if on is not None and not isinstance(on, bool):
        raise ValueError("generationConfig.responseLogprobs must be true or false")
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= 20):
        raise ValueError("generationConfig.logprobs: an integer from 0 to 20")
    if not on:
        if top:
            raise ValueError("generationConfig.logprobs needs responseLogprobs to be true")
        return None
    return top or 0


def _response_format(gc) -> dict | None:
    modalities = field(gc, "responseModalities", "response_modalities")
    if modalities and (not isinstance(modalities, list) or any(str(m).upper() != "TEXT" for m in modalities)):
        raise ValueError("generationConfig.responseModalities: the model answers in text only")
    schema = field(gc, "responseSchema", "response_schema")
    json_schema_ = field(gc, "responseJsonSchema", "response_json_schema")
    mime = field(gc, "responseMimeType", "response_mime_type")
    if json_schema_ is not None:
        if not isinstance(json_schema_, dict):
            raise ValueError("generationConfig.responseJsonSchema must be a JSON Schema object")
        return {"type": "json_schema", "json_schema": {"name": "response", "schema": json_schema_}}
    if schema is not None:
        converted = json_schema(schema, "generationConfig.responseSchema")
        return {"type": "json_schema", "json_schema": {"name": "response", "schema": converted}}
    if mime in (None, "text/plain"):
        return None
    if mime == "application/json":
        return {"type": "json_object"}
    if mime == "text/x.enum":
        raise ValueError("generationConfig.responseMimeType: text/x.enum needs a responseSchema of type STRING with an enum")
    raise ValueError(f"generationConfig.responseMimeType: the model answers in text, not {mime!r}")


def skipped_tools(req: dict, noted: set) -> list[str]:
    """The hosted tools in `tools` this server cannot run: their names, logged once per server."""
    fresh = []
    for tool in req.get("tools") or []:
        for key in GEMINI_HOSTED_TOOLS:
            if tool.get(key) is not None and key not in noted:
                noted.add(key)
                fresh.append(key)
    return fresh


def function_calling(req: dict, tools: list | None) -> tuple[list | None, object]:
    """toolConfig.functionCallingConfig -> (the tools to offer, the engine's tool_choice)."""
    cfg = field(req, "toolConfig", "tool_config") or {}
    fcc = field(cfg, "functionCallingConfig", "function_calling_config")
    if fcc is None:
        return tools, None
    if not isinstance(fcc, dict):
        raise ValueError("toolConfig.functionCallingConfig must be an object")
    where = "toolConfig.functionCallingConfig"
    mode = field(fcc, "mode", "mode") or "AUTO"
    names = field(fcc, "allowedFunctionNames", "allowed_function_names")
    if not isinstance(mode, str) or mode.upper() not in ("AUTO", "ANY", "NONE", "VALIDATED", "MODE_UNSPECIFIED"):
        raise ValueError(f"{where}.mode: AUTO, ANY, NONE or VALIDATED, not {mode!r}")
    if names is not None and (not isinstance(names, list) or not all(isinstance(n, str) and n for n in names)):
        raise ValueError(f"{where}.allowedFunctionNames must be a list of function names")
    mode = mode.upper()
    if mode in ("AUTO", "MODE_UNSPECIFIED"):
        return tools, None
    if mode == "NONE":
        return None, None
    offered = [t for t in tools or [] if names is None or t.get("name") in names]
    if not offered:
        raise ValueError(f"{where}: no allowed function is declared in tools")
    if len(offered) == 1:
        return offered, {"type": "function", "function": {"name": offered[0]["name"]}}
    return offered, "required"


# ------------------------------------------------------------------------------------------------ response

def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def logprobs_result(entries: list[dict], alternatives: bool) -> dict | None:
    """Entries of the engine's logprob shape (api.logprobs.entry) as Gemini's logprobsResult."""
    if not entries:
        return None
    def one(e: dict) -> dict:
        out = {"token": e["token"], "logProbability": e["logprob"]}
        if e.get("bytes") is not None:
            out["tokenBytes"] = _b64(bytes(e["bytes"]))
        return out
    out = {"chosenCandidates": [one(e) for e in entries]}
    if alternatives:
        out["topCandidates"] = [{"candidates": [one(a) for a in e.get("top_logprobs") or []],
                                 "logProbabilitySum": sum(a["logprob"] for a in e.get("top_logprobs") or [])}
                                for e in entries]
    return out


def usage_metadata(prompt: int, completion: int = 0, reasoning: int = 0, reused: int = 0) -> dict:
    """usageMetadata: the prompt's tokens alone while the answer is still to come (as the first chunk of a stream
    carries it), then with the answer's and the details of the whole exchange."""
    out = {"promptTokenCount": prompt, "totalTokenCount": prompt + completion,
           "promptTokensDetails": [{"modality": "TEXT", "tokenCount": prompt}]}
    if completion:
        out["candidatesTokenCount"] = completion
        out["candidatesTokensDetails"] = [{"modality": "TEXT", "tokenCount": completion}]
    if reasoning:
        out["thoughtsTokenCount"] = reasoning
    if reused:
        out["cachedContentTokenCount"] = reused
    return out


def gemini_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, session=None, live=None,
                  pin_session: bool = False, response_id: str = "", initial: bool = True):
    """Yield Gemini GenerateContentResponse chunks (one per SSE `data:` line), or None for a heartbeat. The first
    carries the prompt's usageMetadata, the last finishReason and the whole usage.

    A function call goes out whole on its `tool_call` event: Gemini's functionCall part carries the complete arguments.
    Reasoning rides as thought parts only when generationConfig.thinkingConfig.includeThoughts is set, since a client that
    does not know the `thought` flag would render it as the answer."""
    model = svc.model
    gc = field(req, "generationConfig", "generation_config") or {}
    tc = field(gc, "thinkingConfig", "thinking_config")
    thoughts = bool(field(tc, "includeThoughts", "include_thoughts")) if isinstance(tc, dict) else False
    alternatives = (req.get(LOGPROBS_KEY) or 0) > 0
    entries: list[dict] = []                       # every chosen token's entry, for the last chunk's logprobsResult

    def chunk(parts, finish=None, usage=None, result=None, average=None):
        candidate = {"content": {"role": "model", "parts": parts}, "index": 0}
        if finish is not None:
            candidate["finishReason"] = finish
        if result is not None:
            candidate["logprobsResult"] = result
        if average is not None:
            candidate["avgLogprobs"] = average
        out = {"candidates": [candidate], "modelVersion": model, "responseId": response_id}
        if usage is not None:
            out["usageMetadata"] = usage
        return out

    if initial:
        yield chunk([], usage=usage_metadata(len(ids)))

    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, session=session, live=live,
                           pin_session=pin_session, stream_tools=bool(req.get("stream"))):
        if kind == "ping":
            yield None
        elif kind == "logprobs":                       # the whole reply's entries ride its last chunk, as Google's do
            entries.append(x[1])
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                if thoughts:
                    yield chunk([{"thought": True, "text": ev.text}])
            elif ev.kind == "content" and ev.text:
                yield chunk([{"text": ev.text}])
            elif ev.kind == "tool_call" and ev.call is not None:
                call = {"name": ev.call.name, "args": ev.call.arguments}
                if ev.call.id:
                    call["id"] = ev.call.id
                yield chunk([{"functionCall": call}])
        else:
            done = x
            average = round(sum(e["logprob"] for e in entries) / len(entries), 3) if entries else None
            yield chunk([], finish_reason(done["finish"]),
                        usage=usage_metadata(len(ids), done["completion_tokens"], done.get("reasoning_tokens") or 0,
                                             min(done.get("reused") or 0, len(ids))),
                        result=logprobs_result(entries, alternatives), average=average)


def gemini_collect(chunks) -> dict:
    """Fold the streamed chunks into one GenerateContentResponse for a non-streaming request."""
    parts, finish, usage, model, rid, result = [], None, None, "", "", None
    average = None
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        model, rid = c.get("modelVersion", model), c.get("responseId", rid)
        if c.get("usageMetadata"):
            usage = c["usageMetadata"]
        for cand in c.get("candidates") or []:
            if cand.get("finishReason"):
                finish = cand["finishReason"]
            average = cand.get("avgLogprobs", average)
            parts.extend((cand.get("content") or {}).get("parts") or [])
            if cand.get("logprobsResult"):
                if result is None:
                    result = {"chosenCandidates": [], "topCandidates": []}
                for key in ("chosenCandidates", "topCandidates"):
                    result[key].extend(cand["logprobsResult"].get(key) or [])
                result = {k: v for k, v in result.items() if v}
    candidate = {"content": {"role": "model", "parts": parts or [{"text": ""}]}, "index": 0, "finishReason": finish or "STOP"}
    if result:
        candidate["logprobsResult"] = result
    if average is not None:
        candidate["avgLogprobs"] = average
    out = {"candidates": [candidate], "modelVersion": model, "responseId": rid}
    if usage:
        out["usageMetadata"] = usage
    return out


def token_counts(prompt: list[int]) -> dict:
    """countTokens' reply."""
    return {"totalTokens": len(prompt)}


def compute_tokens(svc: Service, messages: list, tools, kw) -> dict:
    """computeTokens' reply: the prompt's tokens by the content each belongs to (tokenIds, and tokens as base64 of
    each token's bytes). A content's share is the growth of the rendered prompt as the contents are added one by one;
    the template's own closing tokens go to the last."""
    tok = svc.tok
    infos, previous = [], 0
    for i in range(1, len(messages) + 1):
        ids = svc.encode_prompt(messages[:i], tools, kw)
        share = ids[previous:]
        previous = len(ids)
        if not share:
            continue
        role = {"assistant": "model"}.get(messages[i - 1].get("role"), "user")
        pieces = [tok.token_bytes(t) if hasattr(tok, "token_bytes") else tok.decode([t]).encode("utf-8") for t in share]
        infos.append({"role": role, "tokenIds": share, "tokens": [_b64(p) for p in pieces]})
    return {"tokensInfo": infos}
