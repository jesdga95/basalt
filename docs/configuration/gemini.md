# The Gemini API

The server speaks the Google Gemini API beside OpenAI and Anthropic: `generateContent`, `streamGenerateContent`,
`countTokens`, `computeTokens`, the models, the Files API and cached contents. The shape is Google's whatever the loaded
model can do: capabilities the model lacks (tool calls on a model that cannot call tools, structured output, logprobs)
are answered by the request's own fields as far as the engine allows, and the ones this server has no head for at all
(embeddings, the Live websocket) are refused in Google's error shape rather than served differently. Clients of the
official SDKs work by pointing the SDK at the server; an `x-goog-api-key` header or a `?key=` query carries the key.
`/openapi.json` and `/docs` describe the OpenAI, Anthropic and raw routes; this page is the Gemini surface's reference.

## Paths

| Path | |
| --- | --- |
| `POST /v1beta/models/{model}:generateContent` | one `GenerateContentResponse` |
| `POST /v1beta/models/{model}:streamGenerateContent` | a JSON array of chunks; `?alt=sse` (or `:generateContent?alt=sse`) streams them as `data:` lines |
| `POST /v1beta/models/{model}:countTokens`, `:computeTokens` | the prompt's size; no generation |
| `GET /v1beta/models`, `GET /v1beta/models/{model}` | the models, Gemini's row shape; `pageSize` and `pageToken` page the list |
| `/upload/v1beta/files`, `/v1beta/files` | the [Files API](#the-files-api) |
| `/v1beta/cachedContents` | the [cached contents](#cached-contents) |

The same model actions and `cachedContents` live under `/v1` too, for clients configured without `v1beta`. `/v1/models`
and `/v1/models/{id}` stay OpenAI's on a request with an OpenAI or Anthropic credential, and answer Gemini's rows when
the request carries `x-goog-api-key` or `?key=`.

The model comes from the path (`models/NAME`, or the bare name); the body need not repeat it, and the path wins when the
body names another. One loaded model answers to any name, as on the other APIs; several configured models route by the
name. `tunedModels/...` is a 404: this server serves no tuned models. An unknown action is a 404 and a path that is not
served is a 404, both in Google's error shape.

## Requests

`contents` is the conversation: each content has a `role` of `user` or `model` (the legacy `function`/`tool` roles are
the tool results), and `parts`:

| Part | |
| --- | --- |
| `{"text": "..."}` | text; `"thought": true` marks the model's own thinking and is not re-sent |
| `{"inlineData": {"mimeType": "...", "data": "<base64>"}}` | an image, a video (the engine samples its frames), or a document by its mime type |
| `{"fileData": {"fileUri": "..."}}` | an uploaded file's name or URI, an `http(s)` URL, a `data:` URL or a path, under the [image source rules](image-sources.md) |
| `{"functionCall": {"name": "...", "args": {...}}}` | a call in history; a `functionResponse` pairs with it by `id`, or by name when the call has none |
| `{"functionResponse": {"name": "...", "response": {...}}}` | a function's result; the text parts of `parts` are joined after the response (a media-only entry is not forwarded: the tool message is text) |
| `{"executableCode": ...}`, `{"codeExecutionResult": ...}` | shown to the model as the code and its output, as text |

`systemInstruction` is a content of text parts. `videoMetadata.fps` sets a video's own frame rate, a number above 0 and
at most 24 as Google's schema says; the start and end offsets are accepted and not cut (the engine samples the whole
video).

`generationConfig` is read under Google's names and the SDK's snake_case aliases:

| Field | |
| --- | --- |
| `temperature`, `topP`, `topK`, `presencePenalty`, `frequencyPenalty`, `seed` | the samplers |
| `maxOutputTokens` | the answer's cap; unset or 0 is the rest of the context |
| `stopSequences` | the strings that end the answer; they are left out of it |
| `candidateCount` | one candidate per request; 0 (the default meaning) and 1 are accepted, above is a 400 |
| `responseMimeType` | `text/plain` is the default; `application/json` asks for JSON; `text/x.enum` needs an enum schema; an image or audio type is a 400 |
| `responseSchema` | a Gemini `Schema`; converted to the JSON Schema the engine's grammar takes (`propertyOrdering` decides the property order, `nullable` adds "null") |
| `responseJsonSchema` | a JSON Schema, used as sent |
| `responseLogprobs`, `logprobs` | `logprobsResult` and `avgLogprobs` on the reply, with 0 to 20 alternatives per token |
| `responseModalities` | `TEXT` only; anything else is a 400 |
| `thinkingConfig` | `thinkingBudget`: 0 is thinking off, a positive number caps it, -1 is dynamic; `thinkingLevel`: `MINIMAL`, `LOW`, `MEDIUM`, `HIGH` or `XHIGH`; both at once is a 400; `includeThoughts` sends the thinking as thought parts |
| `safetySettings`, `speechConfig`, `imageConfig`, the rest | accepted and checked for type; this server applies none of them |

A JSON response format needs the engine's grammar, as on the other APIs: start the server without `--no-grammar`, else
the request is a 400 saying so.

## Tools

`tools` takes `functionDeclarations` (`name`, `description`, `parameters` or `parametersJsonSchema`). Google's own tools
(`googleSearch`, `codeExecution`, `urlContext`, retrieval, ...) are named in a `[server] warning` once and left out: this
server runs none of them and nothing else pretends to. `toolConfig.functionCallingConfig.mode` is `AUTO`, `NONE` (no
tools offered), or `ANY`/`VALIDATED` (the reply must be a call); `allowedFunctionNames` narrows the tools offered.

A call comes back whole as a `functionCall` part (`args` is the object, `id` pairs it with the `functionResponse` the
client sends back).

## Replies

A reply is `{"candidates": [{"content": {"role": "model", "parts": [...]}, "index": 0, "finishReason": "STOP"}]}` with
`usageMetadata` (`promptTokenCount`, `candidatesTokenCount` (thinking included), `totalTokenCount`, `thoughtsTokenCount`,
`cachedContentTokenCount` when the conversation cache served part of the prompt, and the per-modality details),
`modelVersion` (the served model) and `responseId`. `finishReason` is `STOP`, or `MAX_TOKENS` when the token cap ended
it; a client that left and an engine error both read `STOP`.

A stream's first chunk carries the prompt's `usageMetadata` alone, each later chunk the new text (or whole call), and the
last `finishReason` with the whole usage. There is no end sentinel. With `?alt=sse` the chunks are `data:` lines; without
it, the reply is one JSON array, opened and closed by the server.

Thinking streams as `thought` parts only when `thinkingConfig.includeThoughts` is true; a client that does not know the
flag would show the thinking as the answer.

`logprobsResult` carries `chosenCandidates` (`token`, `logProbability`, `tokenBytes` (base64)) and, with `logprobs` above
0, `topCandidates` with `logProbabilitySum`; `avgLogprobs` is the mean over the reply's tokens on the last chunk.

Errors are Google's `{"error": {"code": 400, "message": "...", "status": "INVALID_ARGUMENT"}}` with the matching status
word (`UNAUTHENTICATED` for a missing key, `NOT_FOUND`, `ABORTED` for a busy model, `RESOURCE_EXHAUSTED` for an
oversized body, `INTERNAL`, `UNAVAILABLE`). The message names the Gemini field the request got wrong
(`generationConfig.topK`, `toolConfig.functionCallingConfig`, ...).

## The Files API

An upload follows Google's resumable protocol: `POST /upload/v1beta/files` with the file's metadata
(`{"file": {"display_name": ..., "mime_type": ...}}`) answers an `X-Goog-Upload-URL`; the bytes go there in chunks with
`X-Goog-Upload-Command: upload` and `X-Goog-Upload-Offset`, and `upload, finalize` returns the `File` object
(`name: files/<id>`, `uri`, `mimeType`, `sizeBytes`, `sha256`, `expireTime`, `state: ACTIVE`). The `File` row is
Basalt-shaped where Google's schema differs: it answers `expireTime`, `sha256` and a string `sizeBytes` where Google
names `expirationTime`, `sha256Hash` and a 64-bit `sizeBytes`, and it has no `downloadUri` (the bytes come from
`GET /v1beta/files/{id}?alt=media`). `uploadType=multipart` with a `multipart/related` body sends metadata and bytes at
once. `GET /v1beta/files` lists the files, `GET /v1beta/files/{id}`
reads one (`?alt=media` its bytes), `DELETE` deletes it. A `fileData` part naming the file hands the model its bytes.

The files live in the server's memory: they survive the model, not a restart, expire after 48 hours, and a server holds
at most 512 MiB of them. A reference to a file the server no longer holds is a 400 naming `fileData`: send the bytes as
`inlineData` instead, or use a URL or path.

## Cached contents

`POST /v1beta/cachedContents` stores a request prefix: its `model`, `systemInstruction`, `contents`, `tools`,
`toolConfig`, `displayName` and `ttl` (`"600s"`, an hour when unset). The reply is the `CachedContent`
(`name: cachedContents/<id>`, `expireTime`, `usageMetadata.totalTokenCount`). A later request naming it in
`cachedContent` gets the stored instruction, contents and tools before its own. `GET` lists and reads them, `PATCH`
changes the `ttl` or `displayName`, `DELETE` removes one. They live in memory too, at most 32, and expire with their
`ttl`.

The stored prefix is part of the prompt, so the conversation cache re-reads it only as far as the template's prefix stays
the same, as with any repeated conversation.
