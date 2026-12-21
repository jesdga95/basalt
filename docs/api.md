# The API reference

The server answers its own API's OpenAPI 3.1 document at `/openapi.json`, and renders it at `/docs` (Swagger UI)
and `/redoc` (ReDoc). The pages ask a CDN for their UI and this process for the document, by a relative URL: a
server behind a proxy prefix serves all three, and an offline server still serves `/openapi.json` (the two pages
then have no UI to draw). The browser checks the scripts and stylesheet against the SHA-384 hashes in
`serve/api/openapi.py`. When updating a UI version, refresh its hashes from the matching npm package and
check that both pages still render.

- The document names the generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/messages` and
  `/v1/messages/count_tokens`, `/v1/responses`), the model list (`/v1/models`, `/v1/models/{model}`), the
  tokenizer (`/tokenize`, `/detokenize`), the server's own figures (`/health`, `/metrics`, `/props`, `/slots`,
  `/status`, `/v1/status`) and the controls (`/v1/load`, `/v1/unload`, `/sleep`, `/wake`, `/pause`, `/v1/vram`,
  `/v1/trace`, `/v1/cache/clear`, `/v1/answer_now`), with the llama.cpp and KoboldCpp compatibility routes
  (`/apply-template`, `/api/v1/generate`, `/api/extra/generate/stream`, `/api/extra/tokencount`).
- On `/v1/responses`, replayed `compaction` or `context_compaction` snapshots leave one
  `[Compacted context unavailable]` notice in the system prompt. Send readable conversation items too.
  A snapshot alone returns HTTP 400.
- A `system` or `developer` message after the first keeps its role and its place on Muse Glimmer and Mistral 5 Nano,
  whose prompt formats take a system turn anywhere. On the other models it is sent as a user message in its place, and so
  is one that holds a picture.
- On `/v1/messages` and `/v1/messages/count_tokens`, tools with `defer_loading: true` stay out of the prompt
  prefix. A client-side search returns `{"type": "tool_reference", "tool_name": "read_file"}` blocks inside
  `tool_result.content`. Keep the deferred definitions in `tools` on later turns so each search result can
  include the matching schemas. Expanded references together may take up to 64 MiB per request.
  The grammar and reply parser use the full tool list.
- `/v1/messages/count_tokens` counts visual tokens using the same encoder and image access rules as
  `/v1/messages`. A count with images can load the model and reads the images. A text-only count needs
  no model load. Neither generates a reply.
- `POST /pause` refuses new inference and load requests with 503 and `Retry-After`. Existing requests continue, and health
  and status remain available. Send `{"unload": true}` to release loaded models too. If the response says `"unload": "busy"`,
  retry after requests drain. A successful server-wide `POST /wake` resumes admission.
- To serialize requests for one conversation on a batched engine, send `x-session-conversations: 1` alongside
  a stable session identifier such as `x-opencode-session-id`. This also applies to raw completions and Kobold
  generation. Give independent workers distinct identifiers to let them run concurrently.
- Streaming is described per route: `stream: true` answers `text/event-stream`, each API in its own event shape.
- Authentication follows the server's `--api-key`: `Authorization: Bearer KEY` or `x-api-key`. The document and
  the two pages need no key; they carry none of the server's state.
- Basalt's fields beyond OpenAI's (the reasoning effort tiers, `thinking`, `repetition_penalty`,
  `penalty_last_n`, `session_id`) are named in each request's schema and kept where the model takes them.
- The three routes answer on both listeners of `--web-port`, as `/health` does: the API's documentation belongs
  to the API's port.

`serve/tests/test_openapi.py` holds the routes the document must name, so a route added without a word in the
document fails a test.

Responses are stateless by default. `--responses-store-mib N` enables a bounded process-local JSON history
store (at most N MiB, 1024 entries, one hour retention; restart clears it). Responses default to `store: true`
in this mode; `store: false` leaves no retrievable response. Continue using `previous_response_id`, or create
an id with `POST /v1/conversations` and pass `conversation: {"id": "conv_..."}`. These parameters are mutually
exclusive. Instructions and tool declarations must be supplied anew; prior input, output and tool calls replay.
`GET /v1/responses/{id}` retrieves and `DELETE /v1/responses/{id}` deletes a retained response. Unknown,
evicted or expired ids return 404. Responses exceeding the budget are served without retention.

History is scoped to the API credential, Origin and session header identity. Use the same headers when
continuing or retrieving it. Without those headers, ids are bearer capabilities shared by the API's clients;
only enable storage for trusted clients. Concurrent turns on one conversation return 409; clients should serialize them.
