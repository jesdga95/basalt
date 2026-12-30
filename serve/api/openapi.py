"""The server's API as one OpenAPI 3.1 document, and the /docs and /redoc pages that render it.

The document is written to the routes the server answers; serve/tests/test_openapi.py holds the set of paths and
operations it must cover, so a route added without a word here fails a test. A request's schema says what a client
may send; the fields Basalt adds beyond OpenAI's own (the reasoning effort tiers, the thinking switches, the
penalties) are described in each request's text and kept by `additionalProperties`, where the model takes them.
The pages load Swagger UI and ReDoc from a CDN and ask them for `openapi.json` by a relative URL, so a server
behind a proxy prefix serves all three; the spec itself is answered by this process, and an offline server still
serves /openapi.json.
"""
from __future__ import annotations

OPENAPI = "3.1.0"


# Why the server closed the thinking itself; absent when it ended on its own
_WRAP_UP = {"type": "string", "enum": ["budget", "loop"],
            "description": "first thinking stop: the token budget, or a loop (repetition, code-block limit or reopening after a forced close)"}


def _ref(name: str) -> dict:
    return {"$ref": f"#/components/schemas/{name}"}


def _err():
    return {"description": "the refusal, in the format of the route", "content": {"application/json": {
        "schema": _ref("Error")}}}


def _schemas() -> dict:
    effort = ("The model's effort tiers are listed highest first in `reasoning.supported_efforts` at `/v1/models`. "
              "Depending on the model, `none` or `minimal` may still produce reasoning tokens.")
    text_part = {"type": "object", "properties": {"type": {"type": "string"}, "text": {"type": "string"}},
                 "required": ["type"]}
    image_part = {"type": "object", "properties": {"type": {"type": "string"},
                                                   "image_url": {"oneOf": [{"type": "string"},
                                                                           {"type": "object", "properties": {
                                                                               "url": {"type": "string"},
                                                                               "detail": {"type": "string"}}}]}},
                  "required": ["type", "image_url"]}
    image_uuid = {"type": "string", "minLength": 1, "maxLength": 1024,
                  "description": "an image identifier in this caller's image cache; a retained UUID names its original pixels"}
    image_url = {"oneOf": [{"type": "string", "minLength": 1},
                          {"type": "object", "properties": {"url": {"type": "string", "minLength": 1},
                                                           "detail": {"type": "string"}}, "required": ["url"]}]}
    image_types = ["image_url", "input_image", "image"]
    uuid_images = [_ref(name) for name in ("ImageUploadPart", "ImageReferencePart",
                                         "MessagesImageUploadPart", "MessagesImageReferencePart")]
    without_uuid_images = {"not": {"anyOf": [
        {"properties": {"type": {"enum": image_types}}, "required": ["type", "uuid"]},
        {"properties": {"type": {"enum": ["image_url", "input_image"]}, "image_url": {"type": "null"}},
         "required": ["type", "image_url"]}]}}
    # A namespace member or a flat Chat tool can omit the type. Top-level Responses tools must name it.
    flat_tool = {"type": "object", "properties": {
        "type": {"type": "string", "enum": ["function", "custom"]},
        "name": {"type": "string", "minLength": 1}, "description": {"type": "string"},
        "parameters": {"type": "object"}, "strict": {"type": "boolean"},
        "format": {"type": "object"}}, "required": ["name"]}
    response_tools = {"type": "array", "items": _ref("ResponsesTool")}
    return {
        "Error": {"type": "object", "properties": {"error": {"type": "object", "properties": {
            "message": {"type": "string"}, "type": {"type": "string"}, "param": {"type": ["string", "null"]},
            "code": {"type": ["string", "null"]}}}}},
        "Usage": {"type": "object", "properties": {
            "prompt_tokens": {"type": "integer"}, "completion_tokens": {"type": "integer"},
            "total_tokens": {"type": "integer"},
            "prompt_tokens_details": {"type": "object", "properties": {"cached_tokens": {"type": "integer"}}},
            "completion_tokens_details": {"type": "object", "properties": {"reasoning_tokens": {"type": "integer"},
                                                                           "reasoning_wrap_up": _WRAP_UP}},
            # /v1/responses reports the same counts under its own names
            "output_tokens_details": {"type": "object", "properties": {"reasoning_tokens": {"type": "integer"},
                                                                       "reasoning_wrap_up": _WRAP_UP}}}},
        "TextPart": text_part,
        "ImagePart": image_part,
        "InputAudio": {"type": "object", "required": ["data", "format"], "additionalProperties": False,
                       "properties": {"data": {"type": "string", "contentEncoding": "base64"},
                                      "format": {"enum": ["wav", "mp3"]}}},
        "AudioPart": {"type": "object", "required": ["type", "input_audio"],
                      "description": "Speech is projected in place by the served model. Up to four clips, 25 MiB total.",
                      "properties": {"type": {"const": "input_audio"}, "input_audio": _ref("InputAudio")}},
        "ImageUploadPart": {"type": "object", "properties": {
            "type": {"enum": ["image_url", "input_image"]}, "image_url": image_url, "uuid": image_uuid},
            "required": ["type", "image_url"],
            "examples": [{"type": "image_url", "uuid": "frame-1",
                          "image_url": {"url": "https://example.com/frame.png"}}]},
        "ImageReferencePart": {"type": "object", "properties": {
            "type": {"enum": ["image_url", "input_image"]}, "image_url": {"type": "null"}, "uuid": image_uuid},
            "required": ["type", "image_url", "uuid"],
            "examples": [{"type": "image_url", "uuid": "frame-1", "image_url": None}]},
        "MessagesImageUploadPart": {"type": "object", "properties": {
            "type": {"const": "image"}, "uuid": image_uuid, "source": {"oneOf": [
                {"type": "object", "properties": {"type": {"const": "base64"}, "data": {"type": "string"},
                                                  "media_type": {"type": "string"}}, "required": ["type", "data"]},
                {"type": "object", "properties": {"type": {"const": "url"}, "url": {"type": "string", "minLength": 1}},
                 "required": ["type", "url"]}]}},
            "required": ["type", "source"],
            "examples": [{"type": "image", "uuid": "frame-1",
                          "source": {"type": "url", "url": "https://example.com/frame.png"}}]},
        "MessagesImageReferencePart": {"type": "object", "properties": {
            "type": {"const": "image"}, "uuid": image_uuid, "source": {"type": "null"}},
            "required": ["type", "uuid"], "examples": [{"type": "image", "uuid": "frame-1"}]},
        # anyOf, not oneOf: a text part matches the text variant and the permissive object alike, and oneOf would
        # refuse it for matching twice
        "ContentPart": {"anyOf": [text_part, image_part, _ref("AudioPart"), {"type": "object", "properties": {
            "type": {"type": "string"},
            "video_url": {"oneOf": [{"type": "string"},
                                    {"type": "object", "properties": {"url": {"type": "string"}}}]},
            "timestamp_offset": {"type": "number", "minimum": 0, "default": 0,
                                 "description": "Seconds added to this video's time labels in the prompt."},
            "file_data": {"type": "string"}, "file_url": {"type": "string"}}}]},
        "ChatContentPart": {"anyOf": [
            {"allOf": [_ref("ContentPart"), without_uuid_images]}, *uuid_images]},
        "ChatMessage": {"type": "object", "properties": {
            "role": {"type": "string", "enum": ["system", "developer", "user", "assistant", "tool"]},
            "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("ChatContentPart")},
                                  _ref("ChatContentPart"),
                                  {"type": "null"}]},
            "name": {"type": "string"}, "tool_call_id": {"type": "string"},
            "tool_calls": {"type": "array", "items": {"type": "object"}},
            "reasoning_content": {"type": "string"}, "reasoning": {"type": "string"}}, "required": ["role"]},
        "Tool": {**flat_tool, "required": ["type", "name"]},
        "ToolNamespace": {"type": "object", "required": ["type", "name"], "properties": {
            "type": {"const": "namespace"}, "name": {"type": "string", "minLength": 1},
            "description": {"type": ["string", "null"]}, "tools": {"type": "array", "items": flat_tool}}},
        "ResponsesTool": {"oneOf": [
            _ref("Tool"), _ref("ToolNamespace"),
            {"type": "object", "required": ["type"], "properties": {
                "type": {"const": "tool_search"}, "execution": {"const": "client"}, "name": {"const": "tool_search"},
                "description": {"type": "string"}, "parameters": {"type": "object"}}}]},
        # Chat Completions names a function tool's shape inside "function"; Responses and the custom tools name
        # it on the tool itself
        "ChatTool": {"anyOf": [
            {"type": "object", "properties": {
                "type": {"const": "function"},
                "function": {"type": "object", "properties": {
                    "name": {"type": "string"}, "description": {"type": "string"},
                    "parameters": {"type": "object"}, "strict": {"type": "boolean"}},
                    "required": ["name"]}},
                "required": ["type", "function"]},
            flat_tool],
            "additionalProperties": True},
        "CompletionRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "prompt": {"oneOf": [{"type": "string"},
                                 {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1}],
                       "description": "the raw prompt the model continues: a string, or a list of exactly one"},
            "suffix": {"type": "string", "description": "the text the model reads after the prompt"},
            "echo": {"type": "boolean"},
            "stream": {"type": "boolean"},
            "stream_options": {"type": "object"},
            "max_tokens": {"type": "integer"}, "max_completion_tokens": {"type": "integer"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "min_p": {"type": "number"}, "seed": {"type": "integer"},
            "presence_penalty": {"type": "number"}, "frequency_penalty": {"type": "number"},
            "repetition_penalty": {"type": "number"}, "penalty_last_n": {"type": "integer"},
            "logprobs": {"type": "boolean"}, "top_logprobs": {"type": "integer", "maximum": 20},
            "grammar": {"type": "string"}, "grammar_schema": {"type": "object"}},
            "required": ["prompt"], "additionalProperties": True},
        # /v1/completions/stream's first body line: what /v1/completions takes, less the prompt - the input
        # arrives as the lines after it. The raw samplers /v1/completions takes are taken as well.
        "SessionRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "stream": {"type": "boolean",
                       "description": "true (the default): the session answers as text/event-stream events; "
                                      "false: the whole session as one JSON object"},
            "max_tokens": {"type": "integer"}, "max_completion_tokens": {"type": "integer"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                     "description": "string stops; a token-id session (prompt_tokens) takes none - a stop can "
                                    "cut a token, which the session's token-id continuation cannot represent exactly"},
            "grammar": {"type": "string"}, "grammar_schema": {"type": "object"}},
            "additionalProperties": True},
        "ChatRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "the loaded model's alias; one model loaded: any name"},
            "messages": {"type": "array", "items": _ref("ChatMessage")},
            "stream": {"type": "boolean", "description": "the reply as server-sent events: one `chat.completion.chunk` per step, a final `usage` chunk under `stream_options`"},
            "stream_options": {"type": "object", "properties": {"include_usage": {"type": "boolean"}}},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "min_p": {"type": "number"}, "seed": {"type": "integer"},
            "max_tokens": {"type": "integer"}, "max_completion_tokens": {"type": "integer"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            "presence_penalty": {"type": "number"}, "frequency_penalty": {"type": "number"},
            "repetition_penalty": {"type": "number", "description": "Basalt's own: the multiplier on the last `penalty_last_n` tokens' picks"},
            "penalty_last_n": {"type": "integer", "description": "Basalt's own: the window `repetition_penalty` reads"},
            "logprobs": {"type": "boolean"}, "top_logprobs": {"type": "integer", "maximum": 20},
            "tools": {"type": "array", "items": _ref("ChatTool")},
            "tool_choice": {"description": "\"auto\", \"none\", \"required\", one tool, or `{\"type\": \"allowed_tools\", \"mode\": ..., \"tools\": [...]}`"},
            "parallel_tool_calls": {"type": "boolean"},
            "response_format": {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["text", "json_object", "json_schema"]},
                "json_schema": {"type": "object"}},
                "description": "`json_object` and `json_schema` are held to their schema by the engine's grammar"},
            "reasoning_effort": {"type": "string", "description": effort},
            "reasoning_budget_tokens": {"type": "integer", "description": "Thinking token limit. Omit to use the server settings. An explicit value of zero or less removes the thinking limit and opts out of the answer reserve."},
            "thinking": {"type": "boolean", "description": "Basalt's own: the thinking switch a request names"},
            "thinking_temperature": {"type": "number", "description": "Basalt's own: the thinking block's sampling"},
            "session_id": {"type": "string", "description": "Basalt's own: the conversation the request continues"},
            "enable_thinking": {"type": "boolean", "description": "llama.cpp's name for `thinking`"}},
            "required": ["messages"], "additionalProperties": True},
        "ChatCompletion": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"type": "string"}, "created": {"type": "integer"},
            "model": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "object", "properties": {
                "index": {"type": "integer"},
                "message": {"type": "object", "properties": {
                    "role": {"type": "string"}, "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array"}, "reasoning_content": {"type": ["string", "null"]}}},
                "finish_reason": {"type": ["string", "null"]}}}},
            "usage": _ref("Usage")}},
        "ChatChunk": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"type": "string"}, "created": {"type": "integer"},
            "model": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "object", "properties": {
                "index": {"type": "integer"},
                "delta": {"type": "object", "properties": {
                    "role": {"type": "string"}, "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array"}, "reasoning_content": {"type": ["string", "null"]}}},
                "finish_reason": {"type": ["string", "null"]}}}},
            "usage": _ref("Usage")}},
        "ResponsesContentPart": {"anyOf": [
            {"allOf": [_ref("ContentPart"), without_uuid_images]},
            _ref("ImageUploadPart"), _ref("ImageReferencePart")]},
        "ResponsesInputItem": {"oneOf": [
            {"type": "object", "properties": {"type": {"const": "message"}, "role": {"type": "string"},
                                              "content": {"oneOf": [{"type": "string"},
                                                                    {"type": "array", "items": _ref("ResponsesContentPart")}]}}},
            {"type": "object", "required": ["type"], "properties": {"type": {"const": "reasoning"}, "summary": {"type": "array"},
                                              "content": {"type": "array"}}},
            {"type": "object", "required": ["type", "name"], "properties": {
                "type": {"const": "function_call"}, "call_id": {"type": "string"}, "name": {"type": "string", "minLength": 1},
                "namespace": {"type": ["string", "null"]}, "arguments": {"type": ["string", "object"]}}},
            {"type": "object", "required": ["type", "name"], "properties": {
                "type": {"const": "custom_tool_call"}, "call_id": {"type": "string"}, "name": {"type": "string", "minLength": 1},
                "namespace": {"type": ["string", "null"]}, "input": {"type": "string"}}},
            {"type": "object", "required": ["type"], "properties": {
                "type": {"const": "tool_search_call"}, "call_id": {"type": "string"}, "execution": {"const": "client"},
                "arguments": {"type": ["object", "string"]}}},
            {"type": "object", "required": ["type"], "properties": {
                "type": {"const": "tool_search_output"}, "call_id": {"type": "string"}, "execution": {"const": "client"},
                "tools": {"oneOf": [{"type": "string"},
                                    {"type": "array", "items": {"oneOf": [flat_tool, _ref("ToolNamespace")]}}]}}},
            {"type": "object", "required": ["type", "tools"], "properties": {
                "type": {"const": "additional_tools"}, "tools": response_tools}},
            {"type": "object", "required": ["type"], "properties": {
                "type": {"enum": ["function_call_output", "custom_tool_call_output"]}, "call_id": {"type": "string"},
                "output": {"description": "Tool output may include input_image parts with UUIDs.",
                           "anyOf": [{"type": "string"}, _ref("ResponsesContentPart"),
                                     {"type": "array", "items": {"anyOf": [
                                         {"type": "string"}, _ref("ResponsesContentPart")]}}]}}}]},
        "ResponsesRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "input": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("ResponsesInputItem")}]},
            "instructions": {"oneOf": [{"type": "string"},
                                       {"type": "array", "items": _ref("ResponsesContentPart")}]},
            "stream": {"type": "boolean", "description": "the reply as server-sent events of typed `response.*` events; a reasoning item's thinking rides one channel: `reasoning_summary_text` when `reasoning.summary` asks for a summary, else `reasoning_text`"},
            "stream_options": {"type": "object"},
            "tools": response_tools,
            "tool_choice": {"description": "as on Chat Completions"},
            "reasoning": {"type": "object", "properties": {
                "effort": {"description": effort},
                "summary": {"type": ["string", "null"], "enum": ["auto", "concise", "detailed", "none", None], "description": "`auto`, `concise` or `detailed` sends the thinking only on the summary channel (the item's `summary`, the `response.reasoning_summary_*` events), the raw thinking whatever the level; omitted, `null` or `none` sends it only as `reasoning_text` (the item's `content`, the `response.reasoning_text.*` events)"}}},
            "text": {"type": "object", "properties": {"format": {"type": "object"}}},
            "max_output_tokens": {"type": "integer"},
            "include": {"type": "array", "items": {"type": "string"},
                        "description": "`message.output_text.logprobs` and `reasoning.encrypted_content`"},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "seed": {"type": "integer"},
            "store": {"type": "boolean", "description": "the server keeps nothing: a `store: true` is answered and not retrievable"},
            "parallel_tool_calls": {"type": "boolean"},
            "previous_response_id": {"type": "string", "description": "refused: the server is stateless, send the whole conversation"},
            "background": {"type": "boolean", "description": "refused: use `stream` or wait for the answer"}},
            "required": ["input"], "additionalProperties": True},
        "ResponseTimings": {"type": "object", "description": "Engine timings when reported. Durations are in milliseconds.",
                            "properties": {
            "cache_n": {"type": "integer"}, "prompt_n": {"type": "integer"}, "prompt_ms": {"type": "number"},
            "prompt_per_token_ms": {"type": ["number", "null"]}, "prompt_per_second": {"type": ["number", "null"]},
            "predicted_n": {"type": "integer"}, "predicted_ms": {"type": "number"},
            "predicted_per_token_ms": {"type": ["number", "null"]}, "predicted_per_second": {"type": ["number", "null"]},
            "read_ms": {"type": "number"}, "read_per_second": {"type": ["number", "null"]},
            "decode_windows": {"type": "integer"}, "decode_window_tokens": {"type": "integer"},
            "draft_n": {"type": "integer"}, "draft_n_accepted": {"type": "integer"}}},
        "ResponseObject": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"const": "response"}, "created_at": {"type": "integer"},
            "status": {"type": "string", "enum": ["completed", "failed", "in_progress", "incomplete"]},
            "error": {"type": ["object", "null"]}, "incomplete_details": {"type": ["object", "null"]},
            "model": {"type": "string"}, "output": {"type": "array", "items": {"type": "object"}},
            "usage": _ref("Usage"), "timings": _ref("ResponseTimings"), "store": {"type": "boolean"}}},
        "MessagesBlock": {"oneOf": [
            {"type": "object", "properties": {"type": {"const": "text"}, "text": {"type": "string"}}},
            _ref("AudioPart"),
            {"type": "object", "required": ["type", "source"], "properties": {
                "type": {"const": "audio"}, "source": {"type": "object", "additionalProperties": False,
                    "required": ["type", "media_type", "data"], "properties": {
                        "type": {"const": "base64"}, "data": {"type": "string", "contentEncoding": "base64"},
                        "media_type": {"enum": ["audio/wav", "audio/x-wav", "audio/wave", "audio/mpeg", "audio/mp3"]}}}}},
            {"type": "object", "properties": {"type": {"const": "thinking"}, "thinking": {"type": "string"},
                                              "signature": {"type": "string"}}},
            {"type": "object", "properties": {"type": {"const": "tool_use"}, "id": {"type": "string"},
                                              "name": {"type": "string"}, "input": {"type": "object"}}},
            {"type": "object", "properties": {"type": {"const": "tool_result"}, "tool_use_id": {"type": "string"},
                                              "is_error": {"type": "boolean"}, "content": {}}}]},
        "MessagesInputBlock": {"anyOf": [
            {"allOf": [_ref("MessagesBlock"), without_uuid_images]}, *uuid_images]},
        "MessagesRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "messages": {"type": "array", "items": {"type": "object", "properties": {
                "role": {"type": "string", "enum": ["user", "assistant"]},
                "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("MessagesInputBlock")}]}}},
                "required": ["role"]},
            "max_tokens": {"type": "integer"},
            "stream": {"type": "boolean", "description": "server-sent events of Anthropic's `message_*` events"},
            "system": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "tools": {"type": "array", "items": {"type": "object"}},
            "tool_choice": {"type": "object", "description": "`disable_parallel_tool_use: true` limits a reply to one tool call, as `parallel_tool_calls: false` does on Chat Completions; both hold only where the reply has a grammar (the `grammar` setting on, or `strict: true`)"},
            "thinking": {"type": "object", "properties": {"type": {"type": "string", "enum": ["enabled", "disabled"]},
                                                          "budget_tokens": {"type": "integer"}}},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "stop_sequences": {"type": "array", "items": {"type": "string"}}},
            "required": ["model", "messages", "max_tokens"], "additionalProperties": True},
        "CountTokensRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "messages": {"type": "array", "items": {"type": "object", "properties": {
                "role": {"type": "string", "enum": ["user", "assistant"]},
                "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": _ref("MessagesInputBlock")}]}}},
                "required": ["role"]},
            "system": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "tools": {"type": "array", "items": {"type": "object"}},
            "tool_choice": {"type": "object"},
            "thinking": {"type": "object", "properties": {"type": {"type": "string", "enum": ["enabled", "disabled"]},
                                                          "budget_tokens": {"type": "integer"}}}},
            "required": ["model", "messages"], "additionalProperties": True},
        "CountTokensResponse": {"type": "object", "properties": {"input_tokens": {"type": "integer"}}},
        "MessagesResponse": {"type": "object", "properties": {
            "id": {"type": "string"}, "type": {"const": "message"}, "role": {"const": "assistant"},
            "content": {"type": "array", "items": _ref("MessagesBlock")},
            "stop_reason": {"type": ["string", "null"]},
            "stop_sequence": {"type": ["string", "null"]},
            "usage": {"type": "object", "properties": {"input_tokens": {"type": "integer"},
                                                       "output_tokens": {"type": "integer"},
                                                       "reasoning_wrap_up": _WRAP_UP}}}},
        "Model": {"type": "object", "required": ["id", "object", "created", "owned_by", "status", "meta"], "properties": {
            "id": {"type": "string"}, "object": {"const": "model"}, "created": {"type": "integer"},
            "owned_by": {"type": "string"}, "source": {"type": "string"},
            "status": {"type": "object", "required": ["value"], "properties": {
                "value": {"type": "string", "enum": ["starting", "loading", "loaded", "unloaded", "failed"],
                          "description": "starting while the server checks the model; loading while it loads or wakes"},
                "error": {"type": "string", "description": "why the check or load failed"}}},
            "asleep": {"type": "boolean"},
            "parked_mib": {"type": ["integer", "null"], "description": "RAM held for a parked model, null if not parked"},
            "running": {"type": "integer", "description": "requests granted to this model with max-loaded-models above one"},
            "queued": {"type": "integer", "description": "requests waiting for this model with max-loaded-models above one"},
            "basalt": {"type": "object", "properties": {
                "gpus": {"type": "integer"}, "gpu_ids": {"type": "array", "items": {"type": "integer"}},
                "kv": {"type": "string"}, "slots": {"type": "integer"}, "video": {"type": "boolean"}}},
            "context_length": {"type": "integer", "description": "omitted when the context is not yet known"},
            "meta": {"type": "object", "required": ["n_ctx"], "properties": {
                "n_ctx": {"type": "integer", "description": "context length, or 0 if unknown"}}},
            "architecture": {"type": "object", "required": ["input_modalities", "output_modalities"], "properties": {
                "input_modalities": {"type": "array", "items": {"type": "string", "enum": ["text", "image", "video"]}},
                "output_modalities": {"type": "array", "items": {"type": "string", "enum": ["text"]}}}},
            "kv": {"type": "object", "properties": {
                "supported": {"type": "array", "items": {"type": "string"}},
                "default": {"type": "string"},
                "experimental": {"type": "array", "items": {"type": "string"}}}},
            "parent": {"type": "string", "description": "an adapter entry: the id of the model whose engine it runs on"},
            "reasoning": {"type": "object", "properties": {
                "supported_efforts": {"type": "array", "items": {"type": "string"}},
                "default_effort": {"type": ["string", "null"], "description": "the level a request naming no effort gets, one of supported_efforts; null for a model with no effort levels"}}}}},
        "ModelList": {"type": "object", "required": ["object", "data", "models"], "properties": {
            "object": {"const": "list"}, "data": {"type": "array", "items": _ref("Model")},
            "models": {"type": "array", "items": _ref("Model")}}},
        "TokenizeRequest": {"type": "object", "properties": {
            "content": {"type": "string"},
            "parse_special": {"type": "boolean", "description": "special-token text read as its token (the default)"}},
            "required": ["content"]},
        "Tokens": {"type": "object", "properties": {"tokens": {"type": "array", "items": {"type": "integer"}}}},
        "DetokenizeRequest": {"type": "object", "properties": {
            "tokens": {"type": "array", "items": {"type": "integer"}}}, "required": ["tokens"]},
        "KoboldRequest": {"type": "object", "properties": {
            "prompt": {"type": "string"}, "token_count": {"type": "integer"}, "template": {"type": "string"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}},
            "additionalProperties": True},
        "ControlRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "the model the control names; one loaded: any name"}},
            "additionalProperties": True},
        "PauseRequest": {"type": "object", "properties": {
            "unload": {"type": "boolean",
                       "description": "unload loaded models too. Retry if busy while a request runs or waits"}},
            "additionalProperties": False},
        "Health": {"type": "object", "properties": {
            "status": {"type": "string"}, "model": {"type": "string"}, "max_context": {"type": "integer"},
            "images": {"type": "boolean"}, "api_key": {"type": "boolean"}, "loaded": {"type": "boolean"},
            "loading": {"type": "boolean"}, "percent": {"type": ["number", "null"]},
            "progress": {"type": ["number", "null"]}, "message": {"type": ["string", "null"]}}},
    }


def _paths() -> dict:
    image_session = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    image_session_parameter = {
        "name": "X-Basalt-Image-Session", "in": "header", "required": False, "schema": image_session,
        "description": "Optional, case-insensitive HTTP header. Without an API key, send the image-session token "
                       "returned by an earlier UUID image upload. With an API key, images belong to that key."}
    image_session_headers = {"X-Basalt-Image-Session": {
        "required": False, "schema": image_session,
        "description": "Returned for an unkeyed request containing UUID images. Send this token on later image "
                       "requests to retain the same caller scope; absent on ordinary requests and keyed requests."}}

    def post(tag, op, desc, req, extra=None):
        out = {"tags": [tag], "summary": desc, "operationId": op,
               "requestBody": {"required": True, "content": {"application/json": {"schema": _ref(req)}}},
               "responses": {"200": {"description": "the answer"}, "400": _err(), "401": _err()}}
        if extra:
            out.update(extra)
        return out

    def transcriptions():
        fields = {"model": {"type": "string", "description": "Served model name with embedded audio"},
                  "response_format": {"enum": ["json", "text", "verbose_json"], "default": "json"},
                  "stream": {"type": "boolean", "default": False, "description": "SSE for json only"},
                  "temperature": {"const": 0}, "chunking_strategy": {"const": "auto"},
                  "language": {"type": "string", "description": "Advisory; language detection is automatic"}}
        clip = {"type": "object", "required": ["data", "format"], "additionalProperties": False,
                "properties": {"data": {"type": "string", "contentEncoding": "base64"},
                               "format": {"enum": ["wav", "mp3", "flac", "ogg"]}}}
        content = {}
        for media, key, schema in (("multipart/form-data", "file", {"type": "string", "format": "binary"}),
                                   ("application/json", "input_audio", clip)):
            timing = ({"timestamp_granularities[]": {"const": "segment"}} if key == "file" else
                      {"timestamp_granularities": {"const": ["segment"]}})
            content[media] = {"schema": {"type": "object", "required": ["model", key], "additionalProperties": False,
                                         "properties": {**fields, **timing, key: schema}}}
        success = {"description": "the transcript", "content": {
            "application/json": {"schema": {"type": "object", "required": ["text"],
                                              "properties": {"text": {"type": "string"}, "task": {"const": "transcribe"},
                                                             "duration": {"type": "number"},
                                                             "segments": {"type": "array", "items": {"type": "object"}}}}},
            "text/event-stream": {"schema": {"type": "string"}},
            "text/plain": {"schema": {"type": "string"}}}}
        return {"post": {"tags": ["Audio"], "operationId": "createTranscription",
                         "summary": "Transcribe speech with the served model",
                         "description": "Upload WAV, MP3, FLAC or Ogg Vorbis. Up to 25 MiB and 30 minutes. "
                                        "Use verbose_json for segment timestamps, or stream=true for finalized windows.",
                         "requestBody": {"required": True, "content": content},
                         "responses": {"200": success, **{str(code): _err() for code in
                                                          (400, 401, 403, 404, 413, 415, 429, 501, 503, 504)}}}}

    return {
        "/v1/audio/transcriptions": transcriptions(),
        "/v1/realtime": {"get": {
            "tags": ["Audio"], "operationId": "realtimeTranscription", "summary": "WebSocket microphone transcription",
            "description": "Upgrade to WebSocket. Send session.update, input_audio_buffer.append with base64 mono "
                           "PCM16 LE at 16 kHz, then input_audio_buffer.commit. "
                           "See docs/configuration/dictation.md for the event contract.",
            "parameters": [{"in": "query", "name": "model", "schema": {"type": "string"}}],
            "responses": {"101": {"description": "Switching protocols to WebSocket"},
                          "400": _err(), "401": _err(), "403": _err(), "501": _err(), "503": _err()}}},
        "/v1/chat/completions": {"post": post(
            "Chat", "createChatCompletion", "one answer, streamed or not", "ChatRequest",
            {"parameters": [image_session_parameter],
             "responses": {"200": {"description": "the completion, or `text/event-stream` chunks under `stream`",
                                   "headers": image_session_headers,
                                   "content": {"application/json": {"schema": _ref("ChatCompletion")},
                                               "text/event-stream": {"schema": _ref("ChatChunk")}}},
                           "400": _err(), "401": _err()}})},
        "/v1/completions": {"post": post("Chat", "createCompletion", "the raw completion path", "CompletionRequest")},
        "/v1/completions/stream": {"post": {
            "tags": ["Chat"], "summary": "a streaming-input session: the body's lines feed it as it runs",
            "operationId": "createCompletionStream",
            "requestBody": {"required": True, "content": {"application/x-ndjson": {"schema": _ref("SessionRequest")}},
                "description": "NDJSON: the first line is the request object (SessionRequest); every line after "
                               "is one input chunk, {\"prompt\": text} or {\"prompt_tokens\": [ids]}, optionally "
                               "with \"sampling\" overrides or a \"max_tokens\" cap; each chunk continues the "
                               "session's context. The body's end ends the session's input. Chunked or by "
                               "Content-Length."},
            "responses": {"200": {"description": "the session: text/event-stream events (\"chunk\"/\"text\", "
                                                  "\"chunk\"/\"done\", \"done\", keep-alives) by default, or one "
                                                  "JSON object under \"stream\": false",
                                   "content": {"text/event-stream": {"schema": {"type": "string"}},
                                               "application/json": {"schema": {"type": "string"}}}},
                          "400": _err(), "401": _err()}}},
        "/v1/messages": {"post": post("Messages", "createMessage", "one answer, streamed or not", "MessagesRequest",
                                      {"parameters": [image_session_parameter],
                                       "responses": {"200": {"description": "the message, or `text/event-stream` events under `stream`",
                                                             "headers": image_session_headers,
                                                             "content": {"application/json": {"schema": _ref("MessagesResponse")},
                                                                         "text/event-stream": {"schema": {"type": "string"}}}},
                                                     "400": _err(), "401": _err()}})},
        "/v1/messages/count_tokens": {"post": post(
            "Messages", "countTokens", "the prompt's token count", "CountTokensRequest",
            {"parameters": [image_session_parameter],
             "responses": {"200": {"description": "the token count", "headers": image_session_headers,
                                   "content": {"application/json": {"schema": _ref("CountTokensResponse")}}},
                           "400": _err(), "401": _err()}})},
        "/v1/responses": {"post": post("Responses", "createResponse", "one stateless response, streamed or not",
                                       "ResponsesRequest",
                                       {"parameters": [image_session_parameter],
                                        "responses": {"200": {"description": "the response object, or `text/event-stream` events under `stream`",
                                                              "headers": image_session_headers,
                                                              "content": {"application/json": {"schema": _ref("ResponseObject")},
                                                                          "text/event-stream": {"schema": {
                                                                              "type": "string",
                                                                              "description": "Optional `timings` appear beside `response` "
                                                                                             "on `response.completed` or `response.incomplete`."}}}},
                                                      "400": _err(), "401": _err()}})},
        "/v1/models": {"get": {"tags": ["Models"], "summary": "the configured models and their status", "operationId": "listModels",
                               "description": "Includes models still starting and those whose checks failed. Their capabilities are not yet known.",
                               "responses": {"200": {"description": "the list",
                                                     "content": {"application/json": {"schema": _ref("ModelList")}}},
                                             "401": _err()}}},
        "/v1/models/{model}": {"get": {"tags": ["Models"], "summary": "one configured model by id and its status", "operationId": "getModel",
                                       "parameters": [{"name": "model", "in": "path", "required": True,
                                                       "schema": {"type": "string"}}],
                                       "responses": {"200": {"description": "the model",
                                                             "content": {"application/json": {"schema": _ref("Model")}}},
                                                     "401": _err(), "404": _err()}}},
        "/tokenize": {"post": post("Tokenization", "tokenize", "the model's token ids for a text", "TokenizeRequest",
                                   {"responses": {"200": {"description": "the token ids",
                                                          "content": {"application/json": {"schema": _ref("Tokens")}}},
                                                  "400": _err(), "401": _err()}})},
        "/detokenize": {"post": post("Tokenization", "detokenize", "the text of token ids", "DetokenizeRequest")},
        "/health": {"get": {"tags": ["Server"], "summary": "the server's health", "operationId": "health",
                            "security": [],
                            "responses": {"200": {"description": "ok, or the load in progress",
                                                  "content": {"application/json": {"schema": _ref("Health")}}},
                                          "503": _err()}}},
        "/metrics": {"get": {"tags": ["Server"], "summary": "the engine's figures, or Prometheus text under `Accept` or `?format=prometheus`",
                             "operationId": "metrics",
                             "parameters": [
                                 {"name": "model", "in": "query", "schema": {"type": "string"}},
                                 {"name": "format", "in": "query", "schema": {"type": "string", "enum": ["prometheus"]}}],
                             "responses": {"200": {"description": "the figures"}, "401": _err(), "404": _err()}}},
        "/props": {"get": {"tags": ["Server"], "summary": "llama.cpp's server properties", "operationId": "props",
                           "responses": {"200": {"description": "the properties"}, "404": _err(), "503": _err()}}},
        "/slots": {"get": {"tags": ["Server"], "summary": "the request slots' rows", "operationId": "slots",
                           "responses": {"200": {"description": "the rows"}}}},
        "/status": {"get": {"tags": ["Server"], "summary": "the newest request's state and rate", "operationId": "status",
                            "responses": {"200": {"description": "the state"}, "401": _err()}}},
        "/v1/status": {"get": {"tags": ["Server"], "summary": "the loaded models, queue and engine status",
                               "operationId": "v1Status",
                               "responses": {"200": {"description": "the status"}, "401": _err()}}},
        "/v1/load": {"post": post("Control", "loadModel", "load a model ahead of a request", "ControlRequest")},
        "/v1/unload": {"post": post("Control", "unloadModel", "unload a model", "ControlRequest")},
        "/sleep": {"post": post("Control", "sleep", "put the server or a model to sleep", "ControlRequest")},
        "/wake": {"post": post("Control", "wake", "wake the server or a model", "ControlRequest")},
        "/pause": {"post": post("Control", "pause", "pause the server: new requests are refused with 503 and "
                                                    "Retry-After until POST /wake", "PauseRequest",
                                {"requestBody": {"required": False,
                                                 "content": {"application/json": {"schema": _ref("PauseRequest")}}}})},
        "/v1/vram": {"post": post("Control", "setVramReserve", "resize the VRAM reserve", "ControlRequest")},
        "/v1/trace": {"post": post("Control", "traceDump", "write the flight recorder's dump", "ControlRequest")},
        "/v1/cache/clear": {"post": post("Control", "clearCache", "empty the conversation cache", "ControlRequest")},
        "/v1/answer_now": {"post": post("Control", "answerNow", "end a running reply's thinking and answer",
                                        "ControlRequest")},
        "/api/v1/generate": {"post": post("Compat", "koboldGenerate", "llama.cpp's generate", "KoboldRequest")},
        "/api/extra/generate/stream": {"post": post(
            "Compat", "koboldGenerateStream", "llama.cpp's streamed generate", "KoboldRequest")},
        "/api/extra/tokencount": {"post": post("Compat", "koboldTokenCount", "the token count of a text",
                                               "KoboldRequest")},
        "/apply-template": {"post": post("Compat", "applyTemplate", "render the chat template without generating",
                                         "ChatRequest")},
    }


def spec(version: str | None = None) -> dict:
    """The document. `version` is the engine's build when the server knows one, else None."""
    return {
        "openapi": OPENAPI,
        "info": {"title": "Basalt", "version": version or "0",
                 "summary": "a local inference engine for NVIDIA Blackwell: one OpenAI-shaped server, three APIs",
                 "license": {"name": "MIT"}},
        "servers": [{"url": "./"}],   # the document's own place: a proxy prefix keeps every API call under it
        "security": [{"bearerAuth": []}, {"apiKey": []}],
        "tags": [{"name": t} for t in ("Chat", "Messages", "Responses", "Models", "Tokenization", "Server",
                                       "Control", "Compat", "Audio")],
        "paths": _paths(),
        "components": {"schemas": _schemas(), "securitySchemes": {
            "bearerAuth": {"type": "http", "scheme": "bearer", "description": "`--api-key KEY`"},
            "apiKey": {"type": "apiKey", "in": "header", "name": "x-api-key", "description": "`--api-key KEY`"}}},
    }


_DOCS = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Basalt API — {title}</title>
{head}
</head>
<body>
<div id="{dom}"></div>
{tail}
</body>
</html>
"""


def docs_page(kind: str) -> str:
    """The /docs and /redoc pages: the UI from a CDN, the spec by a relative URL."""
    spec_url = f'location.pathname.endsWith("{kind}/") ? "../openapi.json" : "openapi.json"'
    if kind == "/docs":
        return _DOCS.format(
            title="Swagger UI",
            head='<link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css" '
                 'integrity="sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc" '
                 'crossorigin="anonymous">',
            dom="swagger",
            tail='<script src="https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js" '
                 'integrity="sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+" '
                 'crossorigin="anonymous"></script>\n'
                 f'<script>SwaggerUIBundle({{url: {spec_url}, dom_id: "#swagger"}});</script>')
    return _DOCS.format(
        title="ReDoc",
        head="",
        dom="redoc",
        tail='<script src="https://unpkg.com/redoc@2.5.4/bundles/redoc.standalone.js" '
             'integrity="sha384-w447zOpYfw/1Tv/5AK9NfHTlQIqE3RVR6KY62jCyy9zNDgO64cMwGGP1Fj0zJVf5" '
             'crossorigin="anonymous"></script>\n'
             f'<script>Redoc.init({spec_url}, {{scrollingLimit: 600}}, document.getElementById("redoc"));</script>')
