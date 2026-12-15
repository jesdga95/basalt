"""The Google Gemini API under /v1beta: generateContent, its stream, countTokens, computeTokens, the model list,
the Files API, cached contents, and the refusals in Google's error form.

The routes are a mixin over make_handler's router, shared, files and caches, as the chat and console routes are. A
Gemini path is /v1beta/..., or under /v1 where it is Gemini's own (a model action, cachedContents) and the request
carries a Gemini credential; its errors and streams take Gemini's shape throughout."""
from __future__ import annotations

import json
import re
import uuid
from urllib.parse import parse_qs, unquote, urlsplit

from serve.api.gemini import (compute_tokens, error_body as gemini_error, field as gfield, function_calling,
                              gemini_chunks, gemini_collect, generation_config, model_row, renamed,
                              skipped_tools, token_counts, check_request)
from serve.api.gemini_files import CACHE_TTL_S, CACHES_MAX, Caches, Files, parse_ttl, split_multipart
from serve.config import checked_sampling
from serve.engine.errors import EngineDied, EngineError
from serve.frontend import gemini_to_messages
from serve.tool_calls import forced_call
from serve.handler_body import BadBody, _checked_max_tokens
from serve.prompt import primed
from serve.service import _debug_req
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.util.text import stop_strings


_GEMINI_ROOT_RE = re.compile(r"^/v1(?:beta)?/(.+)$")
# A model's actions; the model is named bare or under models/ or tunedModels/, and may be URL-encoded in the path
_GEMINI_ACTION_RE = re.compile(r"^(?:models/)?((?:tunedModels/)?[^/:]+):(generateContent|streamGenerateContent|countTokens|"
                               r"computeTokens|embedContent|batchEmbedContents|connect)$")
GEMINI_GENERATING = ("generateContent", "streamGenerateContent")


def gemini_rest(target: str) -> str | None:
    """The path under /v1beta, or under /v1 where it is Gemini's own (a model action, cachedContents), with no query
    and no trailing slash; None for any other target. /v1/models and /v1/models/{id} are OpenAI's unless the request
    carries a Gemini credential."""
    path = target.split("?")[0].rstrip("/")
    m = _GEMINI_ROOT_RE.match(path)
    if not m:
        return None
    rest = m.group(1)
    if path.startswith("/v1beta/"):
        return rest
    if rest == "cachedContents" or rest.startswith("cachedContents/") or gemini_action(rest)[0]:
        return rest
    return None


def gemini_action(rest: str) -> tuple:
    """(model, action) of "models/{model}:{action}" (the model may sit bare); (None, None) for any other path."""
    m = _GEMINI_ACTION_RE.match(rest)
    return (unquote(m.group(1)), m.group(2)) if m else (None, None)


def _g_mime(info) -> str:
    return gfield(info, "mimeType", "mime_type") or "application/octet-stream"


def _g_display(info):
    return gfield(info, "displayName", "display_name")


def gemini_routes(router, shared, files, caches):
    """The mixin over make_handler's router, shared and the Gemini stores."""
    class GeminiRoutes:
        """The Handler methods behind the Gemini API."""

        def _beat(self):
            """Keep a waiting client's connection alive without breaking the stream: an SSE comment, whitespace
            inside a JSON array, or a Gemini chunk with no candidates, since its SDK parses every `data:` line."""
            self._sse()
            if self.stream_json:
                self.wfile.write(b" ")
            elif self.gemini:
                self.wfile.write(self._gemini_heartbeat())
            else:
                self.wfile.write(b": keep-alive\n\n")
            self.wfile.flush()

        def _gemini_heartbeat(self) -> bytes:
            return b"data: " + json.dumps({"candidates": [], "responseId": self.live.id if self.live else ""},
                                           ensure_ascii=False).encode() + b"\n\n"

        def _array_element(self, obj) -> bytes:
            """`obj` as the next element of the open JSON array stream."""
            data = (b"," if self.streamed else b"") + json.dumps(obj, ensure_ascii=False).encode() + b"\n"
            self.streamed += 1
            return data

        def _goog(self) -> bool:
            """The request carries a Gemini credential (x-goog-api-key or ?key=): under /v1 its models are Gemini's then."""
            return bool(self.headers.get("x-goog-api-key")) or bool(parse_qs(urlsplit(self.path).query).get("key"))

        def _gemini_svc(self, name: str):
            """The service a Gemini path names, or None after its 404 went out. One loaded model answers to any name,
            as it does on the other APIs (#456)."""
            if name.startswith("tunedModels/"):
                self._json(404, gemini_error(404, f"Model {name} not found: this server serves no tuned models.",
                                             "NOT_FOUND"))
                return None
            svc = router.service_for(name)
            if svc is None and not router.multi:
                svc = router.shown()
            if svc is None:
                self._json(404, gemini_error(404, f"Model {name} not found.", "NOT_FOUND"))
            return svc

        def _gemini_fail(self, status: int, message: str, word: str | None = None) -> None:
            self._json(status, gemini_error(status, message, word))

        def _gemini_get(self, rest: str) -> None:
            """GET on a Gemini path: the models, a model, the uploaded files, the cached contents."""
            rest = unquote(rest)
            q = parse_qs(urlsplit(self.path).query)
            model, action = gemini_action(rest)
            if action:
                return self._json(405, gemini_error(405, f"{rest} answers a POST, not a GET", "INVALID_ARGUMENT"),
                                  headers={"Allow": "POST"})
            if rest == "models":
                return self._json(200, self._paged([model_row(m) for m in router.models()], q, "models"))
            if rest.startswith("models/"):
                svc = self._gemini_svc(rest.split("/", 1)[1])
                if svc is not None:
                    self._json(200, model_row(svc.model_entry()))
                return
            if rest.startswith("tunedModels/"):
                self._gemini_svc(rest)
                return
            if rest == "files":
                return self._json(200, {"files": files.list()})
            if rest.startswith("files/"):
                fid, row = files.get(rest)
                if row is None:
                    return self._gemini_fail(404, f"File not found: {rest}. It may have expired.", "NOT_FOUND")
                if (q.get("alt") or [""])[0] == "media":     # the bytes themselves
                    data = files.bytes(fid)
                    self.send_response(200)
                    self.send_header("Content-Type", row["mimeType"])
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "private")
                    self._cors()
                    self.end_headers()
                    self.wfile.write(data)
                    return
                return self._json(200, row)
            if rest == "cachedContents":
                return self._json(200, {"cachedContents": caches.list()})
            if rest.startswith("cachedContents/"):
                _, item = caches.get(rest)
                if item is not None:
                    return self._json(200, caches.row(rest))
                return self._gemini_fail(404, f"Cached content not found: {rest}", "NOT_FOUND")
            self._gemini_fail(404, f"Unknown request url `{urlsplit(self.path).path}`", "NOT_FOUND")

        def _paged(self, rows: list, q, key: str) -> dict:
            """A Gemini list page: pageSize (1..1000, default every row) and pageToken (the index of the first row)."""
            try:
                size = int((q.get("pageSize") or [len(rows)])[0])
                start = int((q.get("pageToken") or ["0"])[0])
            except (TypeError, ValueError):
                raise ValueError("pageSize and pageToken must be whole numbers") from None
            if not 1 <= size <= 1000 or not 0 <= start <= len(rows):
                raise ValueError(f"pageSize must be 1..1000 and pageToken 0..{len(rows)}, not {size} and {start}")
            out = {key: rows[start:start + size]}
            if start + size < len(rows):
                out["nextPageToken"] = str(start + size)
            return out

        def _gemini_post(self, req: dict, model: str, action: str) -> None:
            """POST /v1beta/models/{model}:{action} (serve/api/gemini.py). The model is the path's; the reply, the
            errors and the streams are Gemini's shapes."""
            if model.startswith("tunedModels/"):
                return self._gemini_fail(404, f"Model {model} not found: this server serves no tuned models.", "NOT_FOUND")
            if action in ("embedContent", "batchEmbedContents"):
                return self._gemini_fail(400, f"Model {self.svc.model} is not supported for {action}: the loaded model "
                                                 "has no embedding head.")
            if action == "connect":
                return self._gemini_fail(400, "The Live API is not served here: this server answers generateContent, "
                                                 "streamGenerateContent, countTokens and computeTokens over REST.")
            check_request(req)
            if action in ("countTokens", "computeTokens"):
                if not req.get("contents"):
                    raise ValueError("contents: a list of Content objects is required")
                messages, tools, kw = gemini_to_messages(req, files)
                if action == "countTokens":
                    return self._json(200, token_counts(self.svc.encode_prompt(messages, tools, kw)))
                return self._json(200, compute_tokens(self.svc, messages, tools, kw))
            self._gemini_generate(req, model, action)

        def _gemini_generate(self, req: dict, model: str, action: str) -> None:
            """generateContent and streamGenerateContent: generationConfig, the tools and toolConfig are lifted for the
            shared checks, the reply goes back in Gemini's shape (SSE with alt=sse, else a JSON array for a stream)."""
            alt = (parse_qs(urlsplit(self.path).query).get("alt") or [""])[0]
            stream = action == "streamGenerateContent" or alt == "sse"
            self.stream_json = stream and alt != "sse"
            req["stream"] = stream
            if not req.get("contents"):
                raise ValueError("contents: a list of Content objects is required")
            try:
                self._gemini_cached(req)
            except LookupError as e:
                return self._gemini_fail(404, str(e), "NOT_FOUND")
            fmt = generation_config(req)
            messages, tools, kw = gemini_to_messages(req, files)
            tools, choice = function_calling(req, tools)
            try:
                tools, force = forced_call(choice, tools, self.svc.dialect.forced_opening)
                checked_sampling(req)                             # a sampling value out of range is a 400 before streaming
                self.svc.require_more_samplers(req)              # likewise a sampler the server was not started for
                max_new = _checked_max_tokens(req, "max_tokens")  # 0/-1: the rest of the context
                stop_strings(req)
                self.svc.reasoning_budget(req)
            except ValueError as e:
                raise ValueError(str(renamed(e)).replace("tool_choice", "toolConfig.functionCallingConfig")) from None
            if fmt is not None:
                try:
                    self.svc.require_grammar(fmt)
                except ValueError:
                    raise ValueError("generationConfig.responseMimeType application/json (structured output) needs grammar "
                                     "enabled on this server; start it without --no-grammar") from None
            req[GRAMMAR_KEY] = self._explicit_grammar(req, self.svc.grammar_for(tools, choice, req.get("tools"), fmt))
            fresh = skipped_tools(req, self.svc.__dict__.setdefault("gemini_tools_noted", set()))
            if fresh:
                print(f"[server] warning: the Gemini API leaves out Google's hosted tools {', '.join(fresh)}: "
                      "this server runs none of them", flush=True)
            self._open_live("gen-" + uuid.uuid4().hex[:24], req)
            self._take_turn(stream, messages=messages)
            self.svc.load()
            ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force,
                                                 image_access=self._image_access())
            _debug_req("gemini", req, messages, tools, max_new, thinking, len(ids))
            cancel = self._client_cancel()
            chunks = primed(self.svc.monitor.capture(
                gemini_chunks(self.svc, req, ids, thinking, tools, max_new, cancel, force=force,
                              session=self._session_id(req), live=self.live, pin_session=self._pin_session(),
                              response_id=self.live.id), "gemini"), ids)
            if not stream:
                return self._json(200, gemini_collect(chunks))
            self._sse()
            try:
                for c in chunks:
                    if c is None:                               # a heartbeat while the model is busy
                        self.wfile.write(b" \n" if self.stream_json else self._gemini_heartbeat())
                    elif self.stream_json:
                        self.wfile.write(self._array_element(c))
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                if self.stream_json:
                    self.wfile.write(b"]")
                    self.wfile.flush()
                # Gemini has no end sentinel: the stream ends with the chunk carrying finishReason
            except OSError:
                cancel.set()                                 # client left: stop the engine
                chunks.close()
            except (EngineDied, EngineError) as e:          # mid-stream
                self._gemini_stream_error(self._died(e) if isinstance(e, EngineDied) else str(e))
            except ValueError as e:                          # engine ERR after the stream started
                self._gemini_stream_error(str(e))

        def _gemini_stream_error(self, message: str) -> None:
            """A failure after a Gemini stream's headers went out: an error object in the stream's own form."""
            body = gemini_error(500, message, "INTERNAL")
            try:
                if self.stream_json:
                    self.wfile.write(self._array_element(body) + b"]")
                else:
                    self.wfile.write(b"data: " + json.dumps(body, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()
            except OSError:
                pass

        def _gemini_cached(self, req: dict) -> None:
            """A request naming a cachedContent: the cache's system instruction, contents and tools go before its own."""
            name = gfield(req, "cachedContent", "cached_content")
            if name is None:
                return
            _, item = caches.get(name)
            if item is None:
                raise LookupError(f"Cached content not found: {name}")
            stored = item["body"]
            for key in ("contents", "tools"):
                if stored.get(key):
                    req[key] = stored[key] + (req.get(key) or [])
            mine = req.get("systemInstruction")
            mine_parts = [{"text": mine}] if isinstance(mine, str) else (mine or {}).get("parts") or []
            if stored.get("systemInstruction"):
                req["systemInstruction"] = {"parts": [*(stored["systemInstruction"].get("parts") or []), *mine_parts]}
            elif mine is None:
                req.pop("systemInstruction", None)
            if stored.get("toolConfig") and gfield(req, "toolConfig", "tool_config") is None:
                req["toolConfig"] = stored["toolConfig"]

        def _gemini_cache_create(self, req: dict) -> None:
            """POST /v1beta/cachedContents: the request's system instruction, contents and tools are kept as a prefix
            that later requests name in cachedContent; its token count is what countTokens would say."""
            model = req.get("model")
            if not isinstance(model, str) or not model:
                raise ValueError("model: the name of the model the cached content is for")
            self.svc = self._gemini_svc(model.replace("models/", "", 1))
            if self.svc is None:
                return
            check_request(req)
            if not req.get("contents"):
                raise ValueError("contents: a list of Content objects is required")
            parse_ttl(req.get("ttl"), CACHE_TTL_S)
            messages, tools, kw = gemini_to_messages(req, files)
            body = {k: req[k] for k in ("systemInstruction", "contents", "tools", "toolConfig", "displayName")
                    if req.get(k) is not None}
            body["model"] = f"models/{self.svc.model}"
            if req.get("ttl") is not None:
                body["ttl"] = req["ttl"]
            try:
                row = caches.create(body, len(self.svc.encode_prompt(messages, tools, kw)))
            except OverflowError:
                raise ValueError(f"cachedContents: this server keeps at most {CACHES_MAX} cached contents") from None
            self._json(200, row)

        def _gemini_upload(self, path: str) -> None:
            """POST /upload/v1beta/files: the Files API. A resumable upload starts with the file's metadata and goes on
            in chunks to the URL it returns (X-Goog-Upload-* headers); uploadType=multipart sends metadata and bytes at
            once. Uploaded bytes are kept in memory for the life of the server."""
            try:
                self._gemini_upload_body(path)
            except KeyError:
                self._gemini_fail(404, "Upload session not found or expired.", "NOT_FOUND")
            except OverflowError:
                self.close_connection = True
                self._gemini_fail(413, f"the uploaded files together may hold at most {files.bytes_max >> 20} MiB")
            except BadBody as e:
                self.close_connection = True
                self._json(e.status, gemini_error(e.status, str(e)))
            except ValueError as e:
                self._json(400, gemini_error(400, str(e)))

        def _gemini_upload_body(self, path: str) -> None:
            q = parse_qs(urlsplit(self.path).query)
            base = f"http://{self.headers.get('Host') or 'localhost'}"
            if path == "/upload/v1beta/files":
                if (q.get("uploadType") or ["resumable"])[0] == "multipart" or "boundary=" in (
                        self.headers.get("Content-Type") or ""):
                    parts = split_multipart(self._body(), self.headers.get("Content-Type") or "")
                    meta = json.loads(parts[0][1] or b"{}")
                    info = meta.get("file") if isinstance(meta, dict) else None
                    if not isinstance(info, dict) or len(parts) < 2:
                        raise ValueError("a multipart upload holds the file's metadata, then its bytes")
                    fid = files.start(_g_mime(info), _g_display(info))
                    files.append(fid, parts[1][1])
                    return self._json(200, {"file": files.finalize(fid)})
                body = self._body()
                meta = json.loads(body) if body.strip() else {}
                if not isinstance(meta, dict):
                    raise ValueError("the upload's metadata must be a JSON object")
                info = meta.get("file") if isinstance(meta.get("file"), dict) else meta
                mime = self.headers.get("X-Goog-Upload-Header-Content-Type") or _g_mime(info)
                fid = files.start(mime, _g_display(info))
                self.send_response(200)
                self.send_header("X-Goog-Upload-URL", f"{base}/upload/v1beta/files/{fid}")
                self.send_header("X-Goog-Upload-Status", "active")
                self.send_header("X-Goog-Upload-Chunk-Granularity", "262144")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            fid = path.rsplit("/", 1)[-1]
            command = (self.headers.get("X-Goog-Upload-Command") or "").strip().lower()
            data = self._body()
            if "cancel" in command:
                files.delete(fid)
                status = "cancelled"
            elif "query" in command:
                status = "final" if files.get(fid)[1] else "active"
            else:
                if data:
                    files.append(fid, data)             # KeyError: no such upload
                if "finalize" in command:
                    return self._json(200, {"file": files.finalize(fid)}, {"X-Goog-Upload-Status": "final"})
                status = "active"
            self.send_response(200)
            self.send_header("X-Goog-Upload-Status", status)
            self.send_header("Content-Length", "0")
            self.end_headers()


        def do_PATCH(self):
            """PATCH /v1beta/cachedContents/{id}: a new ttl (or displayName); other fields cannot change."""
            path = self.path.split("?")[0].rstrip("/")
            if not path.startswith(("/v1beta/cachedContents/", "/v1/cachedContents/")):
                return self._json(404, {"error": {"message": "not found"}})
            self.gemini = True
            if not self._authorized():
                return
            try:
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                cid, item = caches.get(path)
                if item is None:
                    return self._gemini_fail(404, f"Cached content not found: {path}", "NOT_FOUND")
                self._json(200, caches.update(cid, req))
            except BadBody as e:
                self.close_connection = True
                self._json(e.status, gemini_error(e.status, str(e)))
            except ValueError as e:
                self._json(400, gemini_error(400, str(e)))

        def do_DELETE(self):
            """DELETE /v1beta/files/{id} (or its upload URL) and /v1beta/cachedContents/{id}: gone, with an empty body."""
            path = self.path.split("?")[0].rstrip("/")
            store = files if path.startswith(("/v1beta/files/", "/upload/v1beta/files/")) else (
                caches if path.startswith(("/v1beta/cachedContents/", "/v1/cachedContents/")) else None)
            if store is None:
                return self._json(404, {"error": {"message": "not found"}})
            self.gemini = True
            if not self._authorized():
                return
            if not store.delete(path):
                return self._gemini_fail(404, f"{path} does not exist", "NOT_FOUND")
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self._cors()
            self.end_headers()

    return GeminiRoutes
