# The API reference

The server answers its own API's OpenAPI 3.1 document at `/openapi.json`, and renders it at `/docs` (Swagger UI)
and `/redoc` (ReDoc). The pages ask a CDN for their UI and this process for the document, by a relative URL: a
server behind a proxy prefix serves all three, and an offline server still serves `/openapi.json` (the two pages
then have no UI to draw). The browser checks the scripts and stylesheet against the SHA-384 hashes in
`serve/api/openapi.py`. When updating a UI version, refresh its hashes from the matching npm package and
check that both pages still render.

- The document names the generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/completions/stream`,
  `/v1/messages` and `/v1/messages/count_tokens`, `/v1/responses`), the model list (`/v1/models`, `/v1/models/{model}`), the
  tokenizer (`/tokenize`, `/detokenize`), the server's own figures (`/health`, `/metrics`, `/props`, `/slots`,
  `/status`, `/v1/status`) and the controls (`/v1/load`, `/v1/unload`, `/sleep`, `/wake`, `/pause`, `/v1/vram`,
  `/v1/trace`, `/v1/cache/clear`, `/v1/answer_now`), with the llama.cpp and KoboldCpp compatibility routes
  (`/apply-template`, `/api/v1/generate`, `/api/extra/generate/stream`, `/api/extra/tokencount`).
- When the engine reports timings, `/v1/responses` includes `timings` next to `usage` in a plain reply.
  In a stream, `timings` sits next to `response` on the `response.completed` or `response.incomplete` event.
- On `/v1/responses`, replay a `custom_tool_call` with its text `input` and return a `custom_tool_call_output`
  with the same `call_id`. For client-side tool search, replay the `tool_search_call` and a `tool_search_output`
  listing the tools or namespaces found. Keep `tool_search` in `tools` to make discovered tools available
  to the model. Only initially available tools stay in the leading prompt prefix; discovered schemas (and
  `defer_loading: true` tools) expand at their `tool_search_output` result (up to 64 MiB per request) while
  remaining available to the grammar and reply parser. Replay advertises entries with `type: "function"`,
  `type: "custom"`, or no `type`, including namespace members. Direct declarations in `tools` still take
  precedence on name collisions. An `additional_tools` item supplies tool definitions only when the top-level
  `tools` field is absent.
- On `/v1/responses`, replayed `compaction` or `context_compaction` snapshots leave one
  `[Compacted context unavailable]` notice in the system prompt. Send readable conversation items too.
  A snapshot alone returns HTTP 400.
- A `system` or `developer` message after the first keeps its role and its place on Muse Glimmer and Mistral 5 Nano,
  whose prompt formats take a system turn anywhere. On the other models it is sent as a user message in its place, and so
  is one that holds a picture.
- On `/v1/messages`, set `"is_error": true` on a failed `tool_result`. The model sees `[tool error]`
  before the result, including any pictures. Omitting the flag or setting it to `false` leaves the result unchanged.
- On `/v1/messages` and `/v1/messages/count_tokens`, tools with `defer_loading: true` stay out of the prompt
  prefix. A client-side search returns `{"type": "tool_reference", "tool_name": "read_file"}` blocks inside
  `tool_result.content`. Keep the deferred definitions in `tools` on later turns so each search result can
  include the matching schemas. Expanded references together may take up to 64 MiB per request.
  The grammar and reply parser use the full tool list.
- A [video part](running.md#video) can set `timestamp_offset` to the clip's start time in seconds (finite,
  nonnegative, default 0). With `"timestamp_offset": 450`, a group at 3 seconds is labelled 453 seconds in the
  prompt. Sampling and cached video embeddings are unchanged.
- `/v1/messages/count_tokens` counts visual tokens using the same encoder and image access rules as
  `/v1/messages`. A count with images can load the model and reads the images. A text-only count needs
  no model load. Neither generates a reply.
- `POST /pause` refuses new inference and load requests with 503 and `Retry-After`. Existing requests continue, and health
  and status remain available. Send `{"unload": true}` to release loaded models too. If the response says `"unload": "busy"`,
  retry after requests drain. A successful server-wide `POST /wake` resumes admission.
- To serialize requests for one conversation on a batched engine, send `x-session-conversations: 1` alongside
  a stable session identifier such as `x-opencode-session-id`. This also applies to raw completions and Kobold
  generation. Give independent workers distinct identifiers to let them run concurrently.
- A session identifier also pins Muse Glimmer's `Current date:` line: the date of the session's first render is
  kept for the session, so the prompt prefix survives midnight. An explicit `chat_template_kwargs.current_date`
  wins and becomes the pin; a request with no session identity uses the current date each render.
- `GET /v1/status` has `placement`: where the loaded model lives, `null` with none loaded or asleep. `gpus` has one
  entry a card (`ordinal` as nvidia-smi numbers it), then `memory` (host RAM) and `disk` (the model file), each with
  `experts` (routed layer-expert pairs whose fastest home is there), `copies` (pairs held there that a faster tier
  holds too), `bytes` (the experts' bytes there, copies included) and `weights_bytes` (every other weight there, no KV
  cache). A dense model has only `weights_bytes`. A figure the engine's words do not settle is `null`, not 0.
  A card's `experts` are its open expert slots. Slots that are an expert's home are always full; a slot for a copy of a
  RAM expert can be empty for a moment after a long prompt borrowed it, so `experts` can briefly be more than the card
  holds (and `memory.experts` as many fewer). With more such slots than RAM has experts, some stay empty or hold an
  expert RAM has since given up for one read from the file: `memory.experts` and `memory.copies` are then `null`.
  `memory.weights_bytes` is a figure when RAM has no expert or, without a second card, every expert, and `null` when
  the experts are spread over the tiers: the load counts RAM's experts and other weights together.
  In `--gpu-mode pool` the replicas are added up: every loaded one's cards, and the sums of `memory` and `disk`, so
  what replicas share (the file, a shared RAM tier) counts once a replica.
  Weights the engine reads from the file as it runs (an n-gram table's rows) are not counted.
- Streaming is described per route: `stream: true` answers `text/event-stream`, each API in its own event shape.
- `POST /v1/completions/stream` is a streaming-input session: its NDJSON body's first line is the request
  object, and every line after is one input chunk (`{"prompt": text}` or `{"prompt_tokens": [ids]}`, optionally
  with `"sampling"` overrides or a `"max_tokens"` cap). The body is read as it arrives - chunked or by
  `Content-Length` - and each chunk continues the session's context while the session generates; the body's
  end ends the input. A chunk's sampling overrides apply to that chunk alone. The same sampler limits
  and `--more-samplers` setting as on `/v1/completions` apply. A bad override ends the session before
  that chunk generates, with HTTP 400 before the answer starts or an error event after it starts.
  Each chunk uses the first non-null cap in this order: the chunk's `max_tokens`,
  its `sampling.max_new`, then the request's cap. The cap must be an integer of at least -1. With no
  cap, or with a cap of 0 or -1, the reply can use the space left after all inputs and previous replies.
  The answer streams as SSE (`{"chunk": i, "text": ...}` per piece, `{"chunk": i, "done": ...}`
  at each chunk's end, `{"done": ...}` for the session); `"stream": false` answers the whole session as one
  JSON object. A session runs raw, as `/v1/completions` does: no chat template, no tool parsing. A token-id
  session (`prompt_tokens`) takes no string `stop`: a stop can cut a token, and the session continues with
  token ids, which cannot represent that prefix exactly - such a request is refused. The model's own end
  tokens still end each chunk, and text sessions take string stops as `/v1/completions` does.
  A token-id chunk may also carry one image: `"multi_modal_data": {"image": "data:image/webp;base64,..."}`.
  The caller's ids hold the model's vision wrapper with a single pad where the image belongs
  (`<|vision_start|>` `<|image_pad|>` `<|vision_end|>` on the Qwen family). For dialects with a closing
  image marker (Qwen), the complete wrapper is required: the closing marker must immediately follow
  the pad; text may precede or follow the wrapper, but not intervene between the pad and its close.
  Dialects without a closing image marker keep the start/pad rule. The server encodes the image and
  expands the pad to the encoder's token count, so `prompt_tokens` includes the image and the session's
  prefix continues exactly. Data URIs only on this route, one image per chunk, `--vision` required; a
  text chunk with an image, a non-data URI, or a wrapper that does not match the one image (including
  zero or multiple pads in its post-start run, or a missing or misplaced closing marker) is refused as
  other bad chunks are (400 before the answer starts, an error event after). Text and images together
  remain the chat route's shape.

  ```bash
  { printf '%s\n' '{"max_tokens": 64}'
    printf '%s\n' '{"prompt": "The capital of France is"}'
    printf '%s\n' '{"prompt": " and its largest city is"}'
  } | curl -N -X POST http://127.0.0.1:8080/v1/completions/stream \
        -H 'Content-Type: application/x-ndjson' -H "Authorization: Bearer $KEY" --data-binary @-
  # data: {"chunk": 0, "text": "..."} per piece, {"chunk": 0, "done": {...}} at the chunk's end,
  # {"done": {...}} for the session, data: [DONE] last. curl sends stdin whole (Content-Length);
  # the chunks continue the session either way. A client that streams the body (chunked) instead
  # feeds the session while it runs - the route reads both encodings alike.
  ```
- When `max_tokens` cuts off a tool call, the server leaves partial streamed arguments open. Check the finish reason
  before running a tool. The arguments may already be valid JSON when the stream ends before the call's closing marker.
  A truncated reply ends with `length` (`max_tokens` on `/v1/messages`, `incomplete` on `/v1/responses`).
  A non-streaming reply omits the unfinished call.
- On `/v1/chat/completions`, check `finish_reason` even when there are no `tool_calls`. A reply ending in
  `"length"` can describe the next step and run out of tokens before the call starts. Treat that step as incomplete.
  If `fit-max-tokens` shortened the output cap, compact the conversation before retrying. If the requested
  `max_tokens` was too small, raise it within the available context. Keep the results of tools already run.
- Authentication follows the server's `--api-key`: `Authorization: Bearer KEY` or `x-api-key`. The document and
  the two pages need no key; they carry none of the server's state.
- On `/v1/chat/completions`, `/v1/responses`, `/v1/messages` and `/v1/messages/count_tokens`, an image part may
  name a `uuid`. On Responses use `input_image` in a message or in a function or custom tool's output.
  Send its data or URL on the first request. Later requests may send `{"type":"image_url","image_url":null,"uuid":"frame-1"}`.
  This also works for an image in a tool result's content.
  With an API key the references belong to that key. Without a key, save the response's
  `X-Basalt-Image-Session` header and send it on later requests. Knowing an image UUID alone grants no access.
  The server retains up to 64 images and 64 MiB per loaded service in an LRU. A retained UUID always names its
  original pixels, including when a client resends different data; give a changed frame a new UUID.
  One request may resolve at most 64 MiB of UUID image bytes, counting each repeated reference.
  Eviction or a server restart makes a reference return HTTP 400 with `Cache miss for image at index N but data
  is not provided.` Resend the image data in that case. Image file and URL access checks apply on upload.
- Basalt's fields beyond OpenAI's (the reasoning effort tiers, `thinking`, `repetition_penalty`,
  `penalty_last_n`, `session_id`) are named in each request's schema and kept where the model takes them.
- The three routes answer on both listeners of `--web-port`, as `/health` does: the API's documentation belongs
  to the API's port.

`serve/tests/test_openapi.py` holds the routes the document must name, so a route added without a word in the
document fails a test.

## Output ceiling

Set `max-output-tokens` in `engine` or on a model entry. The entry overrides the engine setting.
Zero (the default) removes the ceiling. With a ceiling of 512, a request that omits the limit or sends
`0` or `-1` can use up to 512 tokens within the remaining context. A request for 64 still gets at most 64.
A request for 1,024 is capped at 512 before the context check. If an explicit limit still exceeds
the room left, the server returns 400 unless `fit-max-tokens` is on. The error reports the effective
limit after capping. Responses echoes the request's `max_output_tokens` field. Read the usage for the
actual output count.

Adapters inherit the engine setting independently of the base model. Set the ceiling under `engine`
to cover entries without an override. Reasoning and the tokens used to end it count towards the same
limit as the answer. A small ceiling can leave no room for an answer.

This applies to chat, Messages, Responses, raw completions and Kobold generation. With the ceiling
disabled, Responses still requires a positive limit if one is supplied. For
`/v1/completions/stream` it applies to each input chunk, including a chunk with its own sampling limit.
