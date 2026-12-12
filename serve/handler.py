"""The HTTP server and its request handler: routes, authentication, CORS and streaming."""
from __future__ import annotations

import json
import math
import os
import re
import select
import socket
import sys
import threading
import time
import uuid
from contextlib import closing
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from serve.api import responses as responses_api
from serve.api.logs import stream_logs
from serve.api.responses import error_body as responses_error_body
from serve import ROOT
from serve.api.anthropic import anthropic_collect, anthropic_events
from serve.api.documents import sources as document_sources
from serve.engine.errors import (ClientGone, EngineDied, EngineError, EngineStarting, EngineStuck, GpuBusy, ModelBusy,
                                 ModelUnavailable, ServerStarting)
from serve.engine.process import WakeEvent
from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY, checked as checked_bias
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, checked as checked_logprobs
from serve.docs_api import INDEX as DOCS_INDEX, DocsError
from serve.config import PENALTY_WINDOW_MAX, _num, checked_sampling
from serve.frontend import anthropic_to_messages, forced_call, gemini_to_messages, openai_to_messages
from serve.api.gemini import (compute_tokens, error_body as gemini_error, field as gfield, function_calling,
                              gemini_chunks, gemini_collect, generation_config, model_row, renamed,
                              skipped_tools, token_counts, check_request)
from serve.api.gemini_files import CACHE_TTL_S, CACHES_MAX, Caches, Files, parse_ttl, split_multipart
from serve.api.openai import checked_n, checked_return_progress, checked_stream_options, finish_reason, openai_chunks, openai_collect
from serve.api.responses import ResponsesError
from serve.prompt import CTX_SLACK, PromptText, primed
from serve.security import host_allowed, host_names_for, key_matches, origin_allowed, peer_of, remote_reason
from serve.live import AnswerNowRefused
from serve.monitor import clear as clear_monitor, gather
from serve.router import POOL_PREFIX_CHARS, Router
from serve.startup import RETRY_AFTER_S
from serve.service import LOG_FIRST_LINES, LOG_MAX_LINES, QUEUE_BEAT_S, Service, _debug_req
from serve.api.structured import anthropic_format, check_format
from serve.util.text import stop_strings
from serve.util.ui_state import UIState, stream_state


CONTROL_BODY_MAX = 64 << 10                 # the body limit for control routes (/load, /unload, /api/pricing, ...)
HOSTED_TOOLS_NOTED_MAX = 64                 # cap tracked unknown hosted-tool names per service
# Routes that answer only a POST. A GET on one is a client that probed the address (a connectivity check from an
# editor or an HTTP tool) rather than a path that does not exist, so it is told the method, not "not found" (#1220).
POST_ONLY_PATHS = frozenset({
    "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses",
    "/tokenize", "/detokenize", "/api/v1/generate", "/api/extra/generate/stream", "/api/extra/tokencount",
})
# OpenAI families this server has no route of at all: any path in one - the family or anything under it - is refused
# as not implemented (501), the same way, rather than as an unknown URL. A family it partly serves is not here
# (/v1/chat/completions, /v1/completions, /v1/responses, /v1/messages, /v1/models); their unserved subpaths, like
# stored chat completions, stay unknown URLs.
NOT_IMPLEMENTED_FAMILIES = (
    "/v1/assistants", "/v1/audio", "/v1/batches", "/v1/chatkit", "/v1/containers", "/v1/conversations",
    "/v1/embeddings", "/v1/evals", "/v1/files", "/v1/fine-tunes", "/v1/fine_tuning", "/v1/images",
    "/v1/moderations", "/v1/organization", "/v1/realtime", "/v1/skills", "/v1/threads", "/v1/uploads",
    "/v1/vector_stores", "/v1/videos", "/v1/webhooks",
)


def unimplemented_family(path: str) -> str | None:
    """The OpenAI family `path` belongs to that this server does not implement, or None.  Segment-wise: `/v1/files`
    answers for `/v1/files/file-1/content` and not for `/v1/filestore`."""
    return next((f for f in NOT_IMPLEMENTED_FAMILIES if path == f or path.startswith(f + "/")), None)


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


# Routes that mutate server/model state: require JSON + same-origin (or trusted origin) before reading any body
OWN_PAGE_ROUTES = {
    "/api/monitor/clear": "the request monitor can be cleared",
    "/sleep": "the model can be put to sleep or woken",
    "/wake": "the model can be put to sleep or woken",
    "/unload": "the model can be loaded or unloaded",
    "/load": "the model can be loaded or unloaded",
    "/v1/load": "the model can be loaded or unloaded",
    "/v1/unload": "the model can be loaded or unloaded",
    "/models/load": "the model can be loaded or unloaded",
    "/models/unload": "the model can be loaded or unloaded",
    "/api/pricing": "pricing can be changed",
    "/api/totals-reset": "totals can be reset",
    "/v1/vram": "the VRAM reserve can be changed",
    "/v1/trace": "a trace dump can be written",
}
_CORS_HEADER_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z, ]+")
# What this server offers beyond the OpenAI, Anthropic and llama.cpp APIs, listed under /props "basalt"
CAPABILITIES = ["answer_now", "logprobs", "documents"]
TURN_POLL_S = 0.5                           # how soon a request waiting for its turn notices its client left
# The longest a connection may stay silent before its handler thread gives it up. Without one, a client whose
# connection died without a close (a laptop sleeping, a link dropping mid-body) left the thread blocked in
# rfile.read() for the life of the server: the request never reached the engine and the thread was lost. It is a
# per-read deadline, not a total one - a slow client that keeps sending bytes is never cut off. A header read that
# expires is ended by handle_one_request itself; a body that stops arriving is the 408 in _body.
HTTP_BODY_S = 60.0
# Anthropic clients add /v1/messages to their base URL themselves, so a base URL that already ends in /v1 makes them
# post /v1/v1/messages. These two paths mean the same as the real ones; nothing else is aliased.
V1_V1_ALIASES = {"/v1/v1/messages": "/v1/messages", "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens"}


class BadBody(Exception):
    """A request body that cannot be read (malformed or oversized): the status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def request_path(target: str) -> str:
    """The route of a request target: no query, no trailing slash, and a doubled /v1 of the two Anthropic paths undone."""
    path = target.split("?")[0].rstrip("/")
    return V1_V1_ALIASES.get(path, path)


def _size_text(n: int) -> str:
    return f"{n >> 20} MiB" if n >= 1 << 20 else f"{n >> 10} KiB"


def _g_mime(info) -> str:
    return gfield(info, "mimeType", "mime_type") or "application/octet-stream"


def _g_display(info):
    return gfield(info, "displayName", "display_name")


def _checked_max_tokens(req: dict, *keys: str) -> int:
    """Validate max_completion_tokens / max_tokens (int, not bool; None/0/-1 = rest of context)."""
    picked = 0
    for key in keys:
        v = req.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{key}: expected an integer, not {v!r}")
        if v < -1:
            raise ValueError(f"{key}: expected an integer >= -1, not {v!r}")
        if not picked and v:
            picked = v
    return picked


def _clean_log_token(text: str, limit: int = 64) -> str:
    """Strip ASCII control characters and bound length before printing an untrusted identifier."""
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", text).strip()
    return clean[:limit] + ("..." if len(clean) > limit else "")


def starting_guard(method):
    """A route that needs a model the server has not registered yet answers 503 with Retry-After."""
    def guarded(self):
        try:
            return method(self)
        except ServerStarting as e:
            self._starting(e)
    return guarded


def make_handler(target: Service | Router):
    router = target if isinstance(target, Router) else Router([target])
    shared = router.shared                                  # the settings every model shares
    files, caches = Files(), Caches()                       # the Gemini Files API and its cached contents

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        timeout = HTTP_BODY_S                               # StreamRequestHandler.setup puts it on the connection:
        # every header, body read and write carries the deadline, so no half-open client holds a thread forever
        disable_nagle_algorithm = True                      # streamed events go at once: no waiting for a coalesced segment

        watch_done = None                                   # stops this request's disconnect watcher
        cancel = None                                       # set when the client left
        turn = None                                         # this request's router turn
        sse_open = False                                    # the stream's headers went out
        live = None                                         # this request's entry in router.live (answer now)
        gemini = False                                      # a Gemini route: its errors and streams take Gemini's shape
        stream_json = False                                 # a streamGenerateContent sent as a JSON array, not SSE
        streamed = 0                                        # elements written to that array

        # a request's session identity, the headers a load balancer names its flows by (tinyllb's order), then the
        # request body's own field; the slot the engine runs a conversation in follows it.  The grok build CLI names
        # its conversations with x-grok-conv-id / x-grok-session-id on every request, to any base URL.  Deliberately
        # not here: x-client-request-id, which identifies one request and would give every turn a session of its own.
        SESSION_HEADERS = ("x-opencode-session-id", "x-opencode-session", "x-llm-flow-id", "x-claude-code-session-id",
                           "x-session-id", "x-session-affinity", "x-grok-conv-id", "x-grok-session-id")

        def _session_id(self, req) -> str | None:
            """The conversation this request belongs to, or None when it names no session (admission is prompt-only)."""
            extra = getattr(router.shared, "session_headers", ())
            headers = (*extra, *(h for h in self.SESSION_HEADERS if h not in extra)) if extra else self.SESSION_HEADERS
            for h in headers:
                v = (self.headers.get(h) or "").strip()
                if v:
                    return v
            v = req.get("session_id") if isinstance(req, dict) else None
            return v if isinstance(v, str) and v else None

        def _pin_session(self) -> bool:
            """Per-request opt-in (`x-session-conversations: 1`): keep this session pinned to a single slot."""
            return (self.headers.get("x-session-conversations") or "").strip() == "1"

        def log_message(self, fmt, *args):
            pass

        def end_headers(self):
            """A chat response names its request id."""
            if self.live is not None:
                self.send_header("X-Request-Id", self.live.id)
            super().end_headers()

        def _open_live(self, rid: str, req: dict) -> None:
            """Register this request under its response id (and the client's x-client-request-id) for answer now."""
            client = (self.headers.get("x-client-request-id") or "").strip()[:256] or None
            self.live = router.live.open(rid, self._session_id(req), client)

        def parse_request(self):
            """Without an API key, check the Host header (DNS-rebinding protection); a key makes the check moot."""
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if shared.api_key or host_allowed(host, shared.host_names, "*" in shared.allowed_hosts):
                return True
            print(f"[server] error: refused Host {host!r} from {self.client_address[0]} "
                  f"(--api-key KEY, or --allowed-host)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching the server under this "
                             f"name on purpose? Start the server with --allowed-host NAME, "
                             f"or with --api-key KEY, which turns this check off"}})
            return False

        def _chunked(self) -> bool:
            """The body is sent as Transfer-Encoding: chunked (it wins over a Content-Length, RFC 9112)."""
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        def _read(self, n: int) -> bytes:
            """rfile.read with the stalled client named: the handler's timeout (HTTP_BODY_S) turns a connection that
            stopped arriving into a 408 and gives the thread back, instead of holding it for the life of the server."""
            try:
                return self.rfile.read(n)
            except (TimeoutError, OSError) as e:
                self.close_connection = True
                raise BadBody(408, "the request body stopped arriving") from e

        def _readline(self, n: int) -> bytes:
            """rfile.readline under the same deadline."""
            try:
                return self.rfile.readline(n)
            except (TimeoutError, OSError) as e:
                self.close_connection = True
                raise BadBody(408, "the request body stopped arriving") from e

        def _read_chunked(self, limit: int, keep: bool = True) -> bytes:
            """Decode a chunked body: at most `limit` bytes (413 beyond it; the size is checked before a chunk is
            read, so a huge announced chunk is never allocated), 400 for a malformed one. keep=False drops it."""
            parts, total = [], 0
            while True:
                line = self._readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for i in range(65):                      # at most 64 trailer fields and the terminator
                        trailer = self._readline(8193)
                        if trailer == b"\r\n":
                            return b"".join(parts)
                        if i == 64 or len(trailer) > 8192 or not trailer.endswith(b"\r\n"):
                            break
                    raise BadBody(400, "incomplete or oversized chunk trailers")
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
                left = size
                while left > 0:
                    piece = self._read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self._read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self, limit: int | None = None) -> bytes:
            """The request body, chunked or by Content-Length, at most `limit` (default shared.max_payload) bytes."""
            limit = shared.max_payload if limit is None else min(limit, shared.max_payload)
            if self._chunked():
                return self._read_chunked(limit)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True
                raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
            body = self._read(length)
            if len(body) != length:
                raise BadBody(400, "the request body ended before Content-Length bytes arrived")
            return body

        def _is_json_content_type(self) -> bool:
            return (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() == "application/json"

        def _foreign_page(self) -> bool:
            """Without an API key, refuse a /v1 or tokenizer POST from another site's page: its Origin must be
            allowed (no Origin is fine) and, with one, the body must be JSON."""
            origin = self.headers.get("Origin")
            if shared.api_key or not origin:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), shared.host_names,
                                  [*shared.trusted_origins, *shared.cors_origins]):
                print(f"[server] error: refused a request from web page {origin!r} "
                      f"(--api-key KEY, --allowed-host, --cors-origin)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; start the server with --api-key KEY, "
                                 f"or add the page's host with --allowed-host (or its origin with --cors-origin)"}})
                return True
            if not self._is_json_content_type():
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def _image_access(self):
            """What this request may name as an image, from its own connection."""
            why = "remote-only" if shared.image_sources.remote_only else remote_reason(self.client_address, self.headers)
            return replace(shared.image_sources, local=not why, why=why, peer=peer_of(self.client_address))

        def _client_cancel(self) -> threading.Event:
            """The event set when this request's client hangs up, watched from the first call."""
            if self.cancel is None:
                self.cancel = WakeEvent()
                self._watch_client(self.cancel)
            return self.cancel

        def _take_turn(self, stream: bool = False, *, messages=None, prompt: str = "") -> None:
            """Wait for this request's model to be loaded and its turn to come, which may take a swap. A stream gets
            its headers and keep-alives while it waits; a client that leaves gives its place up (ClientGone)."""
            live = self.live
            prefix = ""
            if live is not None and not live.session and self.svc in router.pools:
                if messages is None:
                    prefix = "text\n" + prompt[:POOL_PREFIX_CHARS]
                else:
                    # Each message has its own boundary so adding turns preserves the earlier prefix.
                    chunks = ["chat\n"]
                    remaining = POOL_PREFIX_CHARS - len(chunks[0])
                    for message in messages:
                        chunk = json.dumps(message, sort_keys=True, ensure_ascii=False)[:remaining] + "\n"
                        chunks.append(chunk)
                        remaining -= len(chunk)
                        if remaining <= 0:
                            break
                    prefix = "".join(chunks)
            self.turn = router.join(self.svc, generation=live is not None, session=live.session if live else None,
                                    prefix=prefix)
            if not router.wait(self.turn, 0):
                cancel, beat = self._client_cancel(), time.monotonic()
                while not router.wait(self.turn, TURN_POLL_S):
                    if cancel.is_set():
                        raise ClientGone
                    if stream and time.monotonic() - beat >= QUEUE_BEAT_S:
                        beat = time.monotonic()
                        try:
                            self._beat()
                        except OSError:
                            raise ClientGone from None
            self.svc = self.turn.replica

        def _watch_client(self, cancel: threading.Event) -> None:
            """Cancel the request when its client hangs up: a readable socket with nothing to read is EOF (the
            request is fully read, so data is not a hang-up). Uses a socketpair to wake on done/cancel without polling."""
            done = self.watch_done = WakeEvent()
            sock = self.connection

            def watch():
                wake_r = wake_w = None
                detach_done = detach_cancel = None
                try:
                    wake_r, wake_w = socket.socketpair()
                    def wake():
                        try:
                            wake_w.send(b"\x00")
                        except OSError:
                            pass
                    done.add_callback(wake)
                    detach_done = lambda: done.remove_callback(wake)
                    if hasattr(cancel, "add_callback"):
                        cancel.add_callback(wake)
                        detach_cancel = lambda: cancel.remove_callback(wake)
                    while not done.is_set() and not cancel.is_set():
                        readable, _, _ = select.select([sock, wake_r], [], [])
                        if wake_r in readable:
                            return
                        if sock in readable and sock.recv(1, socket.MSG_PEEK) == b"":
                            cancel.set()
                            return
                except (ConnectionError, TimeoutError):
                    cancel.set()
                    return
                except (OSError, ValueError):
                    pass
                finally:
                    if detach_done is not None:
                        detach_done()
                    if detach_cancel is not None:
                        detach_cancel()
                    for s in (wake_r, wake_w):
                        if s is not None:
                            try:
                                s.close()
                            except OSError:
                                pass
                # Fallback if socketpair/select is unavailable (e.g. a mock connection without a socket fd)
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):
                        return
                    if gone:
                        cancel.set()
                        return

            threading.Thread(target=watch, daemon=True, name="client-watch").start()

        def _cors(self):
            """CORS headers, only for /v1/* and a listed origin."""
            if not shared.cors_origins or not self.path.split("?")[0].startswith(("/v1/", "/v1beta/")):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in shared.cors_origins:
                allow = "*"
            elif origin and origin in shared.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            # echo the requested headers: "*" does not cover Authorization
            asked = (self.headers.get("Access-Control-Request-Headers") or "").strip()
            if not asked or len(asked) > 4096 or not _CORS_HEADER_RE.fullmatch(asked):
                asked = "Authorization, Content-Type, x-api-key, x-goog-api-key, anthropic-version, anthropic-beta"
            self.send_header("Access-Control-Allow-Headers", asked)
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Access-Control-Expose-Headers", "X-Request-Id")    # readable by a page's script

        def do_OPTIONS(self):
            # preflights carry no credentials, so no API key check
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _stream_error(self, obj) -> None:
            """An error after the stream's headers went out (a request that waited for a swap), in the API's own form."""
            path = request_path(self.path)
            err = obj.get("error") if isinstance(obj.get("error"), dict) else {"message": str(obj)}
            if path == "/v1/messages":
                data = b"event: error\ndata: " + json.dumps({"type": "error", "error": err}, ensure_ascii=False).encode() + b"\n\n"
            elif path == "/v1/responses":
                data = b"event: error\ndata: " + json.dumps({"type": "error", "code": err.get("code"), "message": err.get("message")},
                                                            ensure_ascii=False).encode() + b"\n\n"
            elif path.startswith("/v1beta/") or getattr(self, "gemini", False):
                self._gemini_stream_error(err.get("message") if isinstance(err, dict) else str(err))
                return
            else:
                data = b"data: " + json.dumps({"error": err}, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n"
            self.wfile.write(data)

        def _starting(self, e) -> None:
            self._json(503, {"error": {"type": "server_error", "message": str(e)}}, {"Retry-After": str(RETRY_AFTER_S)})

        def _json(self, code, obj, headers=None):
            if getattr(self, "svc", None) is not None:
                self.svc.monitor.json(code, obj)
            if self.sse_open:
                return self._stream_error(obj)
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self._cors()
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _died(self, e) -> str:
            """An engine error's message; the restart hint applies while the server runs."""
            return str(e) if router.stopping else f"{e}; the next request restarts it"

        def _authorized(self) -> bool:
            if not shared.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else (
                self.headers.get("x-api-key") or self.headers.get("x-goog-api-key") or "")
            if not given:                                   # Gemini clients also pass the key as ?key=
                given = (parse_qs(urlsplit(self.path).query).get("key") or [""])[0]
            if key_matches(given, shared.api_key):
                return True
            if getattr(self, "gemini", False):
                self._json(401, gemini_error(401, "Missing or invalid API key.", "UNAUTHENTICATED"))
            else:
                self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        @starting_guard
        def do_GET(self):
            path = request_path(self.path)
            if path.startswith("/fonts/"):
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml", ".png": "image/png", ".webp": "image/webp"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path in ("", "/api-monitor"):                # one shell serves both views; it is inert without the data, so it needs no key
                body = (ROOT / "serve" / "web" / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            rest = gemini_rest(self.path)
            if rest is not None and (not path.startswith("/v1/") or self._goog()):
                self.gemini = True                         # Gemini's shapes, for its errors too
                if self._authorized():
                    try:
                        self._gemini_get(rest)
                    except ValueError as e:
                        self._json(400, gemini_error(400, str(e)))
                return
            if path == "/api/monitor":
                if not self._authorized():
                    return
                q = parse_qs(urlsplit(self.path).query)
                rid = (q.get("id") or [None])[0]
                data = gather(router.services, rid)
                if rid is not None and data is None:
                    return self._json(404, {"error": {"message": "request not found"}})
                return self._json(200, data)
            if path == "/metrics":
                if self._authorized():
                    qs = parse_qs(urlsplit(self.path).query)
                    name = qs.get("model", [None])[0]
                    fmt = qs.get("format", [None])[0]
                    from serve.prometheus import CONTENT_TYPE as PROM_CT, render_prometheus, wants_prometheus
                    if wants_prometheus(self.headers.get("Accept"), fmt):
                        if name is not None:
                            svcs = [router.service_for(name)]
                            if svcs[0] is None:
                                self._json(404, {"error": {"message": "model not found"}})
                                return
                        else:
                            svcs = list(router.services) if hasattr(router, "services") else [router.shown()]
                        snap_of = router.prom_snapshot if hasattr(router, "prom_snapshot") else lambda s: s.prom_snapshot()
                        entries = [(router.metrics(s, model_queue=True), snap_of(s)) for s in svcs]
                        body = render_prometheus(entries).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", PROM_CT)
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    shown = router.shown() if name is None else router.service_for(name)
                    if shown is None:
                        self._json(404, {"error": {"message": "model not found"}})
                    else:
                        self._json(200, router.metrics(shown))
            elif path in ("/api/docs/search", "/api/docs/read", "/api/salty/config"):
                if self._authorized():
                    self._salty(path)
            elif path == "/api/logs":
                if self._authorized():
                    self._logs()
            elif path == "/api/logs/stream":
                if self._authorized():
                    stream_logs(self, shared.logs)
            elif path == "/api/state/stream":
                if self._authorized():
                    stream_state(self, self.server.ui_state)
            elif path in ("/health", "/api/health"):
                if router.registering and not router.services:
                    return self._json(503, {"status": "starting", "service": "basalt", "api_key": bool(shared.api_key),
                                            "startup": router.registry.status()}, {"Retry-After": str(RETRY_AFTER_S)})
                shown = router.shown()
                load = shown.load_progress()
                body = {"status": "ok", "max_context": shown.engine.max_context, "model": shown.model,
                        "images": shown.vision is not None, "api_key": bool(shared.api_key),
                        "loaded": shown.loaded(), "loading": shown.loading, "service": "basalt",
                        "percent": load.get("percent") if load else None, "swap": router.swap_status()}
                if shown.loading and getattr(shared, "health_loading_503", False):
                    # --health-loading 503: a proxy in front takes any 200 as ready; this is the load, in the shape it reads
                    pct = body["percent"]
                    message = {"ngram": "loading the n-gram table", "wake": "waking the model"}.get(
                        (load or {}).get("kind"), "loading the model's weights")
                    return self._json(503, {**body, "status": "loading",
                                            "progress": pct / 100.0 if isinstance(pct, (int, float)) else None,
                                            "message": message},
                                      {"Retry-After": str(RETRY_AFTER_S)})
                self._json(200, body)
            elif path == "/status":
                if not self._authorized():                  # it shows the last answer's tail
                    return
                shown = router.shown()
                with shown.status_lock:
                    s = dict(shown.status)
                    live = list(shown.live_reqs.values())
                    if live:                          # batch mode: self.status is a start-time copy;
                        st = dict(live[-1][0])        # serve the newest request
                        st.setdefault("started", shown.status.get("started"))
                        s.update(st)
                    elif not s.get("busy"):           # no request running: a finished copy is stale
                        s.update(phase=None, generated=0)
                    # the rate belongs to the service, as in metrics(): any running request decoding,
                    # though the one shown may still be reading its prompt
                    decoding = any(st.get("first_token") is not None for st, _ in live) or \
                               (not live and s.get("first_token"))
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if decoding:
                        s["tokens_per_s"] = round(shown._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(shown._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                self._json(200, s)
            elif path == "/api/extra/version":
                self._json(200, {"result": "KoboldCpp", "version": "1.122.1-basalt-raw"})
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    models = router.models()
                    # "data" is the OpenAI list shape; "models" is what newer Codex builds decode
                    self._json(200, {"object": "list", "data": models, "models": models})
            elif path.startswith("/v1/models/") or path.startswith("/models/"):
                if self._authorized():
                    self._one_model(path.split("/models/", 1)[1])
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    self._json(200, router.slot_rows(router.shown()))
            elif path == "/v1/status":
                if self._authorized():
                    status = router.shown().v1_status() if router.services else {"service": "basalt"}
                    startup = {"startup": router.registry.status()} if router.registry is not None else {}
                    self._json(200, {**status, "models": router.models(), "swap": router.swap_status(), **startup})
            elif path in POST_ONLY_PATHS:
                self._json(405, {"error": {"type": "invalid_request_error",
                                           "message": f"{path} answers a POST, not a GET"}}, headers={"Allow": "POST"})
            else:
                family = unimplemented_family(path)           # a GET on an unserved family, like the POSTs beside it
                if family is None:
                    self._json(404, {"error": {"message": "not found"}})
                elif self._authorized():
                    self._unsupported(family)

        @starting_guard
        def do_POST(self):
            path = request_path(self.path)   # clients post /v1/messages?beta=true
            rest = gemini_rest(self.path)    # /v1beta/..., and Gemini's own paths under /v1
            self.gemini = rest is not None or path.startswith(("/v1beta/", "/upload/v1beta/"))
            if not self._authorized():
                return
            gem = gemini_action(rest or "")   # (model, action) of models/{model}:{action}; ?alt=sse / ?key= are read later
            if (path.startswith(("/v1/", "/v1beta/")) or path in ("/tokenize", "/detokenize")) and self._foreign_page():
                return
            # own page and JSON only before reading any body: a form POST from any site must not control the server
            own_what = OWN_PAGE_ROUTES.get(path)
            if own_what is not None and not self._own_page(own_what):
                return
            if path in ("/unload", "/load", "/api/monitor/clear") and not self._control_body():
                return
            if path == "/api/monitor/clear":
                return self._json(200, clear_monitor(router.services))
            if path == "/unload":                            # unload between requests
                try:
                    r = router.unload(router.shown())
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load ahead of a request
                self.svc = router.shown()
                try:
                    self._take_turn()
                    router.load(self.svc)
                    self._json(200, {"status": "loaded"})
                except (GpuBusy, EngineStuck, EngineDied) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                except ClientGone:
                    pass
                finally:
                    self._end_request()
                return
            if path.startswith("/upload/v1beta/"):         # the Files API: bytes, not a JSON request
                return self._gemini_upload(path)
            try:
                body_limit = CONTROL_BODY_MAX if own_what is not None else None
                req = json.loads(self._body(body_limit) or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if gem[0] is not None and not req.get("model"):
                    req["model"] = gem[0]            # Gemini names the model in the path, not the body
                if path in ("/sleep", "/wake"):
                    if req:
                        raise ValueError("send an empty JSON object")
                    result = router.sleep_control(wake=path == "/wake")
                    code = (200 if result in ("asleep", "awake") else 409 if result == "busy"
                            else 501 if result == "unsupported" else 503)
                    body = {"status": str(result)}
                    if getattr(result, "reason", None):                 # a refusal: its numbers, then why
                        body = {**result.fields, "status": str(result), "reason": result.reason}
                    self._json(code, body)
                    return
                if rest == "cachedContents":
                    return self._gemini_cache_create(req)
                if rest is not None and gem[0] is None:
                    return self._json(404, gemini_error(404, f"Unknown request url `{self.path.split('?')[0]}`",
                                                         "NOT_FOUND"))
                if path.startswith("/v1/responses/"):        # nothing is stored
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload", "/models/load", "/models/unload"):
                    if req.get("model") is not None:
                        router.await_model(req["model"])
                    target = router.shown() if req.get("model") is None else router.service_for(req["model"])
                    if target is None:
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    self.svc = target
                    if path in ("/v1/unload", "/models/unload"):
                        result = router.unload(target)
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    elif target in router.pools or target.loading:                 # a load in progress: wait for it like any request
                        self._take_turn()
                        router.load(target)
                        result = "loaded"
                    else:
                        self._take_turn()                # another model's turn: this load waits for it
                        if not target.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with target.status_lock:
                                if target.status.get("busy") or target.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            target.ensure_loaded()
                            target.last_request_at = time.time()
                        finally:
                            target.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **target.v1_status()})
                    return
                if path == "/api/pricing":
                    shown = router.shown()
                    updates: dict[str, float | None] = {}
                    for field in ("cost_input_per_million", "cost_output_per_million",
                                  "cost_cache_write_per_million", "cost_cache_hit_per_million"):
                        if field in req:
                            v = req[field]
                            if v is not None:
                                if isinstance(v, bool) or not isinstance(v, (int, float)):
                                    raise ValueError(f"{field}: a number or null")
                                if not math.isfinite(v):
                                    raise ValueError(f"{field}: a finite number or null")
                                if v < 0:
                                    raise ValueError(f"{field}: a non-negative number or null")
                            updates[field] = float(v) if v is not None else None
                    from serve.totals import totals_with_cost
                    with shown.status_lock:
                        for attr, val in updates.items():
                            setattr(shown, attr, val)
                        if shown.totals_path:
                            shown._save_totals()
                        totals = {"since": int(shown.started_at), "requests": shown.requests_done, **shown.totals}
                        totals_with_cost(totals, shown.cost_input_per_million, shown.cost_output_per_million,
                                         shown.cost_cache_write_per_million, shown.cost_cache_hit_per_million)
                    self._json(200, {"status": "ok", "changed": list(updates), "totals": totals})
                    return
                if path == "/api/totals-reset":
                    shown = router.shown()
                    if not shown.totals_path:
                        self._json(400, {"error": {"message": "no totals file configured"}})
                        return
                    from serve.totals import totals_reset_file
                    with shown.status_lock:
                        prev = totals_reset_file(shown.totals_path)
                        shown.totals = {"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0}
                        shown.requests_done = 0
                        shown.started_at = time.time()
                        shown._save_totals()
                    self._json(200, {"status": "reset", "previous": str(prev) if prev else None})
                    return
                if path == "/v1/answer_now":
                    rid = req.get("request_id")
                    if rid is not None and not isinstance(rid, str):
                        raise ValueError("request_id: a string")
                    try:
                        self._json(200, router.live.answer_now(rid, None if rid else self._session_id(req)))
                    except AnswerNowRefused as e:
                        self._json(e.status, e.body())
                    return
                if path == "/v1/vram":                       # resize the VRAM reserve
                    r = req.get("reserve_mib")
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    try:
                        out = router.vram(r)
                        self._json(202 if out.get("status") == "pending" else 200, out)
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/v1/trace":                      # a flight recorder dump (--trace-ring), also mid-decode
                    try:
                        self._json(200, router.trace())
                    except TimeoutError as e:
                        self._json(504, {"error": {"type": "server_error", "message": str(e)}})
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    except ValueError as e:
                        self._json(409, {"error": {"type": "server_error", "message": str(e)}})
                    return
                requested = req.get("model")
                # llama.cpp's tokenizer and template routes name no model: the shown one's tokenizer, as /props describes it
                raw_model_optional = requested is None and path in (
                    "/tokenize", "/detokenize", "/apply-template", "/v1/completions", "/api/v1/generate",
                    "/api/extra/generate/stream", "/api/extra/tokencount")
                router.await_model(requested)                # a model still being registered is waited for, bounded
                self.svc = router.shown() if raw_model_optional else router.service_for(requested)
                if self.svc is None and not router.multi and isinstance(requested, str) and requested.strip():
                    # One model loaded: the name cannot route anywhere else, so an unknown one is still served by it,
                    # as Strata and llama.cpp's single-model servers do (#456). The reply names the served model, never
                    # the requested one (below). A missing or blank name stays a 404: a conversation must name its model.
                    self.svc = router.shown()
                if self.svc is None:
                    self._unknown_model(path, requested)
                    return
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses") or (
                        gem[0] is not None and gem[1] in GEMINI_GENERATING):
                    self.svc.monitor.begin(path, req)
                self.svc.request_ctx.path = path
                self.svc.request_ctx.model = self.svc.model  # always the served name, never the requested one
                self.svc.request_ctx.arrived = time.time()   # arrival timestamp for end-to-end / TTFT histograms
                with document_sources(self._image_access()):   # a document by URL or path follows the image rules
                    if path == "/v1/responses":
                        self._responses(req)
                    elif path == "/v1/chat/completions":
                        self._openai(req)
                    elif path == "/v1/completions":
                        self._completions(req)
                    elif path == "/api/v1/generate" or path == "/api/extra/generate/stream":
                        self._kobold_generate(req)
                    elif path == "/api/extra/tokencount":
                        text = req.get("prompt")
                        if not isinstance(text, str):
                            raise ValueError("prompt: a string")
                        self._json(200, {"results": [{"value": len(self.svc.tok.encode(text, parse_special=True))}]})
                    elif path == "/v1/messages":
                        self._anthropic(req)
                    elif path == "/v1/messages/count_tokens":
                        self._count_tokens(req)
                    elif path == "/tokenize":
                        self._tokenize(req)
                    elif path == "/detokenize":
                        self._detokenize(req)
                    elif path == "/apply-template":
                        self._apply_template(req)
                    elif gem[0] is not None:
                        self._gemini_post(req, gem[0], gem[1])
                    else:
                        family = unimplemented_family(path)   # a family with no route here is not an unknown URL
                        if family is not None:
                            self._unsupported(family)
                        elif path.startswith("/v1/"):         # OpenAI's own shape, which clients parse
                            self._json(404, {"error": {"type": "invalid_request_error", "param": None,
                                                       "code": "unknown_url", "message": f"Invalid URL (POST {path})"}})
                        else:
                            self._json(404, {"error": {"message": "not found"}})
            except EngineError as e:                         # the engine failed: not the request's fault
                if path == "/v1/responses":
                    self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                elif self.gemini:
                    self._json(500, gemini_error(500, str(e)))
                else:
                    self._json(500, {"error": {"type": "server_error", "message": str(e)}})
            except BadBody as e:
                self.close_connection = True
                if path == "/v1/responses":
                    self._json(e.status, responses_error_body(str(e)))
                elif self.gemini:                          # Gemini's own error shape, which its clients parse
                    self._json(e.status, gemini_error(e.status, str(e)))
                else:
                    self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ValueError as e:
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                elif self.gemini:
                    self._json(400, gemini_error(400, str(e)))
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                if self.gemini:
                    self._json(409, gemini_error(409, str(e), "ABORTED"))
                else:
                    self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except ServerStarting as e:
                self._starting(e)
            except (GpuBusy, EngineStarting, ModelUnavailable) as e:
                self._json(503, gemini_error(503, str(e)) if self.gemini else
                           {"error": {"type": "server_error", "message": str(e)}})
            except EngineDied as e:                          # before the answer started
                self._json(503, gemini_error(503, self._died(e)) if self.gemini else
                           {"error": {"type": "server_error", "message": self._died(e)}})
            except EngineStuck as e:                         # the engine could not be ended
                self._json(503, gemini_error(503, str(e)) if self.gemini else
                           {"error": {"type": "server_error", "message": str(e)}})
            except ClientGone:                               # it left while queued
                pass
            finally:
                self._end_request()

        def do_PATCH(self):
            """PATCH /v1beta/cachedContents/{id}: a new ttl (or displayName); other fields cannot change."""
            path = request_path(self.path)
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
            path = request_path(self.path)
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

        def _end_request(self) -> None:
            if getattr(self, "svc", None) is not None:
                self.svc.monitor.finish()
            if self.turn is not None:
                router.leave(self.turn)
                self.turn = None
            if self.watch_done is not None:
                self.watch_done.set()
            if self.live is not None:
                router.live.close(self.live)

        def _props(self):
            name = parse_qs(urlsplit(self.path).query).get("model", [None])[0]
            svc = router.shown() if name is None else router.service_for(name)
            if svc is None:
                self._json(404, {"error": {"message": "model not found"}})
                return
            try:
                if not router.multi:
                    svc.wait_load()                          # a load in progress is waited for, not refused
            except (GpuBusy, EngineStuck, EngineDied) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in svc.sampling_defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = -1
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     "total_slots": sum(r.slot_stats()["total"] for r in router.replicas_for(svc)),
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.vision is not None, "video": svc.video_on()},
                     "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded(), "chat_template_caps": dict(svc.dialect.caps)}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "basalt " + str(version)
            # "video" only where a video can be read: image input on, a model that reads video, FFmpeg found
            props["basalt"] = {"version": str(version) if version else None,
                               "capabilities": list(CAPABILITIES) + (["video"] if svc.video_on() else [])}
            self._json(200, props)

        def _control_body(self) -> bool:
            """Read the unused body before replying so the client sees no TCP reset."""
            chunked = self._chunked()
            length = 0
            if not chunked:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._json(400, {"error": {"message": "invalid Content-Length"}})
                    return False
                if not 0 <= length <= CONTROL_BODY_MAX:
                    self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                    return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                if chunked:
                    self._read_chunked(CONTROL_BODY_MAX, keep=False)
                    complete = True
                else:
                    complete = len(self.rfile.read(length)) == length
            except BadBody as e:
                self.close_connection = True
                self._json(e.status, {"error": {"message": f"control request: {e}"}})
                return False
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
            if not complete:
                self.close_connection = True
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _own_page(self, what) -> bool:
            """Require a JSON body and no foreign Origin, so another site's page cannot control the model."""
            if not self._is_json_content_type():
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            # Origin must be this server's address (http/https) or a trusted origin; proxy-added headers prove nothing
            origin = (self.headers.get("Origin") or "").strip().rstrip("/")
            if origin:
                host = (self.headers.get("Host") or "").strip().lower()
                scheme, sep, rest = origin.lower().partition("://")
                same_host = bool(sep and host and scheme in ("http", "https") and rest == host)
                trusted = any(origin.lower() == t.strip().rstrip("/").lower() for t in shared.trusted_origins)
                if not same_host and not trusted:
                    self._json(403, {"error": {"message": f"{what} only from the server's own page"}})
                    return False
            return True

        def _logs(self):
            """GET /api/logs?after=<id>&limit=<n>: the newest lines after that id, and the newest id."""
            query = parse_qs(urlsplit(self.path).query)

            def number(name, default):
                try:
                    return max(0, int(query.get(name, [default])[0]))
                except ValueError:
                    return default
            after = number("after", None) if "after" in query else None
            limit = min(number("limit", LOG_FIRST_LINES), LOG_MAX_LINES) if after is None else \
                min(number("limit", LOG_MAX_LINES), LOG_MAX_LINES)
            lines, last = shared.logs.since(after or 0, limit)
            self._json(200, {"lines": lines, "last": last})

        def _sse(self):
            """Open the stream: SSE, or a JSON array for a streamGenerateContent sent without alt=sse."""
            if self.sse_open:
                return
            self.sse_open = True
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if self.stream_json else "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # proxies pass each event at once
            self._cors()
            self.end_headers()
            if self.stream_json:
                self.wfile.write(b"[\n")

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

        def _unknown_model(self, path, name):
            """404 for a name that serves nothing, or no name where several models are configured, in the shape of the
            API called. A request naming no model reaches here only through `Router.service_for`."""
            anthropic = path.startswith("/v1/messages")
            gemini = path.startswith("/v1beta/")
            if name is None:
                text = "model: required" if anthropic else "model is required"
            else:
                text = f"model: {name}" if anthropic else f"The model '{name}' does not exist"
            if gemini:
                self._json(404, {"error": {"code": 404, "message": text, "status": "NOT_FOUND"}})
            elif anthropic:
                self._json(404, {"type": "error", "error": {"type": "not_found_error", "message": text}})
            else:
                self._json(404, responses_error_body(text, "invalid_request_error", "model", "model_not_found"))

        def _one_model(self, name: str) -> None:
            """OpenAI's model retrieve (GET /v1/models/{id}): the row the list has for this id, else OpenAI's 404."""
            name = unquote(name).strip("/")
            row = next((m for m in router.models() if m.get("id") == name), None)
            if row is None:
                return self._json(404, {"error": {"type": "invalid_request_error", "param": None,
                                                  "message": f"The model '{name}' does not exist",
                                                  "code": "model_not_found"}})
            self._json(200, row)

        def _salty(self, path: str) -> None:
            """The read-only routes of the console chat's tools: the docs (search, read) and the loaded model's config entry."""
            q = parse_qs(urlsplit(self.path).query)
            one = lambda k: (q.get(k) or [None])[0]
            try:
                if path == "/api/docs/search":
                    return self._json(200, {"results": DOCS_INDEX.search(one("q") or "")})
                if path == "/api/docs/read":
                    return self._json(200, DOCS_INDEX.read(one("path") or "", one("section")))
            except DocsError as e:
                return self._json(e.status, {"error": {"message": e.message}})
            shown = router.shown()
            if shown is None or not shown.loaded():
                return self._json(409, {"error": {"message": "no model is loaded"}})
            entries = getattr(shared, "config_entries", None)
            if not entries:
                return self._json(409, {"error": {"message": "this server was not started from a config file"}})
            entry = next((e for e in entries if shown.model in (e.get("alias"), os.path.basename(str(e.get("model", ""))))), None)
            if entry is None:
                return self._json(409, {"error": {"message": f"no config entry for {shown.model}"}})
            self._json(200, {"model": shown.model, "entry": {k: v for k, v in entry.items()
                                                              if not re.search(r"key|token|secret|password", str(k), re.I)}})

        def _unsupported(self, family: str) -> None:
            """The 501 for an OpenAI family this server does not implement, naming what it does serve."""
            self._json(501, {"error": {"type": "unsupported", "param": None, "code": "unsupported_endpoint",
                                       "message": f"{family} is not implemented: this server serves "
                                                  "/v1/chat/completions, /v1/completions, /v1/responses "
                                                  "and /v1/messages"}})

        def _openai(self, req):
            messages, tools, kw = openai_to_messages(req)
            tools, force = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)   # a bad choice is a 400 before streaming
            check_format(req.get("response_format"))
            self.svc.require_grammar(req.get("response_format"))
            checked_sampling(req)                             # a sampling value out of range is a 400 likewise
            checked_n(req)                                   # and an n other than 1: one choice per request
            include_usage = checked_stream_options(req)       # and a stream_options that is not an object
            self.svc.require_more_samplers(req)              # likewise a sampler the server was not started for
            checked_return_progress(req)                      # and a return_progress that is not a boolean
            max_new = _checked_max_tokens(req, "max_completion_tokens", "max_tokens")   # 0/-1: the rest of the context
            req[GRAMMAR_KEY] = self._explicit_grammar(req, self.svc.grammar_for(
                tools, req.get("tool_choice"), req.get("tools"), req.get("response_format")))
            self.svc.reasoning_budget(req)                         # a bad value is a 400 before streaming
            stop_strings(req)                                 # likewise a bad stop
            self._open_live("chatcmpl-" + uuid.uuid4().hex[:24], req)
            req[LOGPROBS_KEY] = checked_logprobs(req)         # and a bad logprobs / top_logprobs
            self._take_turn(bool(req.get("stream")), messages=messages)
            self.svc.load()
            req[BIAS_KEY] = checked_bias(req, self.svc.engine)     # a bad logit_bias is a 400 before streaming
            ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force,
                                                 image_access=self._image_access())
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            cancel = self._client_cancel()
            chunks = primed(self.svc.monitor.capture(
                openai_chunks(self.svc, req, ids, thinking, tools, max_new, cancel, force=force,
                              session=self._session_id(req), live=self.live, include_usage=include_usage,
                              pin_session=self._pin_session()), "openai"), ids)
            if not req.get("stream"):
                return self._json(200, openai_collect(chunks))
            self._sse()
            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # SSE comment
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                cancel.set()                                 # client left: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream
                err = {"error": {"type": "server_error", "message": self._died(e)}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except ValueError as e:                          # engine ERR after the stream started: no 400 now
                err = {"error": {"type": "server_error", "message": str(e)}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")

        def _responses(self, req):
            """POST /v1/responses (serve/api/responses.py); after the stream starts, errors are response.failed."""
            try:
                ids, thinking, tools, max_new, asm, req, force = self._responses_prepare(req)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            except ModelBusy as e:
                return self._json(409, responses_error_body(str(e), "server_error", code="model_busy"))
            except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
                return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
            cancel = self._client_cancel()

            def events():
                yield from asm.start()
                done = None
                with closing(self.svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                          session=self._session_id(req), live=self.live,
                                          pin_session=self._pin_session())) as inference:
                    for kind, x in inference:
                        if kind == "ping":
                            yield None
                        elif kind == "event":
                            yield from asm.feed(x)
                        elif kind == "logprobs":
                            asm.logprob(*x)
                        elif kind == "done":
                            done = x
                if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                    yield from asm.finish(done)

            generation = events()
            try:
                items = primed(self.svc.monitor.capture(generation, "responses"), ids)
            except EngineError:
                raise
            except ValueError as e:                          # too long for the context: found when the engine counted
                err = ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None)
                return self._json(err.status, err.body())
            if not req.get("stream"):
                try:
                    result = responses_api.collect(items)
                except EngineDied as e:
                    return self._json(503, responses_error_body(self._died(e), "server_error",
                                                                code="server_error"))
                except EngineError as e:                     # the engine failed
                    return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                except ValueError as e:                      # the engine refused the request
                    err = ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None)
                    return self._json(err.status, err.body())
                finally:
                    try:
                        items.close()
                    finally:
                        generation.close()
                if result is None:
                    return
                try:
                    return self._json(200, result)
                except ConnectionError:
                    if not cancel.is_set():
                        raise
                    return
            last = time.monotonic()

            def send(e):
                self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                 json.dumps(e, ensure_ascii=False).encode() + b"\n\n")

            try:
                self._sse()
                for e in items:
                    if e is None:
                        # clients' idle timers count events, not SSE comments: send in_progress every 15 s
                        if time.monotonic() - last >= 15:
                            send(asm.in_progress())
                            last = time.monotonic()
                        else:
                            self.wfile.write(b": keep-alive\n\n")
                    else:
                        send(e)
                        last = time.monotonic()
                    self.wfile.flush()
            except OSError:
                cancel.set()                                 # client left: stop the engine
            except EngineDied as e:                          # mid-stream: response.failed
                self._responses_failed(asm, self._died(e), "server_error", send)
            except ValueError as e:                          # engine ERR after the stream started
                self._responses_failed(asm, str(e), "server_error", send)
            finally:
                try:
                    items.close()
                finally:
                    # A primed replay may never have started if writing the headers failed.
                    generation.close()

        def _responses_failed(self, asm, message, code, send):
            e = asm.failed(message, code)
            try:
                send(e)
                self.wfile.flush()
            except OSError:
                pass

        def _responses_prepare(self, req):
            responses_api.check_request(req)
            messages = responses_api.input_messages(req)
            items = req.get("input")
            if (not getattr(self.svc, "foreign_compaction_noted", False) and isinstance(items, list)
                    and any(item.get("type") in responses_api.COMPACTION_ITEMS for item in items)):
                self.svc.foreign_compaction_noted = True
                print("[server] warning: /v1/responses skipped compaction history it cannot decode", flush=True)
            tools, names, skipped = responses_api.request_tools(req)
            tools, choice = responses_api.allowed_tool_choice(req.get("tool_choice"), tools, names)
            try:
                tools, force = forced_call(choice, tools, self.svc.dialect.forced_opening)
            except ValueError as e:
                raise ResponsesError(str(e), "tool_choice") from None
            kw = responses_api.template_kwargs(req)
            try:
                check_format(responses_api.text_format(req))
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            try:
                self.svc.require_grammar(responses_api.text_format(req))
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            try:
                req[GRAMMAR_KEY] = self._explicit_grammar(req, self.svc.grammar_for(
                    tools, choice, req.get("tools"), responses_api.text_format(req)))
            except ValueError as e:
                raise ResponsesError(str(e), "grammar") from None
            noted = self.svc.__dict__.setdefault("hosted_tools_noted", set())   # once per tool (bounded)
            fresh = sorted(set(skipped) - noted)
            if fresh:
                to_log = []
                for name in fresh:
                    if name in responses_api.HOSTED_TOOLS:
                        noted.add(name)
                        to_log.append(name)
                    elif len(noted) < HOSTED_TOOLS_NOTED_MAX:
                        noted.add(name)
                        to_log.append(_clean_log_token(name))
                if to_log:
                    print(f"[server] warning: /v1/responses ignores hosted tools {', '.join(to_log)}", flush=True)
            try:
                self.svc.reasoning_budget(req)                    # a bad value is a 400 before streaming
            except ValueError as e:
                raise ResponsesError(str(e), "reasoning_budget_tokens") from None
            try:
                checked_sampling(req)
                self.svc.require_more_samplers(req)
            except ValueError as e:
                raise ResponsesError(str(e), str(e).split(":")[0]) from None
            req[LOGPROBS_KEY] = responses_api.requested_logprobs(req)
            try:
                stop_strings(req)
            except ValueError as e:
                raise ResponsesError(str(e), "stop") from None
            self._open_live(responses_api.new_id("resp"), req)
            self._take_turn(bool(req.get("stream")), messages=messages)
            self.svc.load()
            try:
                ids, thinking, max_new = self.svc.prepare(messages, tools, kw, req.get("max_output_tokens") or 0, force=force,
                                                     image_access=self._image_access())
            except ResponsesError:
                raise
            except ValueError as e:                          # too long for the context, or an image without vision
                raise ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                    from None
            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))
            include = req.get("include") if isinstance(req.get("include"), list) else []
            asm = responses_api.Assembler(req, self.svc.model, len(ids), names,
                                          "reasoning.encrypted_content" in include, rid=self.live.id)
            return ids, thinking, tools, max_new, asm, req, force

        def _request_grammar(self, req) -> dict | None:
            """The request's own `grammar` (GBNF text) or `grammar_schema` (a JSON schema) as the engine's grammar
            request, its `think` left to the caller; None when the request has neither. Every generation API takes
            the two fields, with --gbnf-grammar on."""
            text, schema = req.get("grammar"), req.get("grammar_schema")
            if text is None and schema is None:
                return None
            if not self.svc.gbnf_grammar:
                raise ValueError("grammar, grammar_schema: start the server with --gbnf-grammar on")
            if text is not None:
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("grammar: a GBNF string")
                return {"kind": "gbnf", "bnf": text}
            if isinstance(schema, str):
                try:
                    schema = json.loads(schema)
                except ValueError:
                    raise ValueError("grammar_schema: a JSON object, or a string holding one") from None
            if not isinstance(schema, dict):
                raise ValueError("grammar_schema: a JSON object, or a string holding one")
            return {"kind": "json_schema", "schema": schema}

        def _explicit_grammar(self, req, own: dict | None) -> dict | None:
            """A chat request's grammar for the engine: its own `grammar` / `grammar_schema` when it has one, in
            place of what its response format asks for; else `own`, the grammar its tools and response format
            ask for (Service.grammar_for). A request cannot hold tools and a grammar of its own."""
            explicit = self._request_grammar(req)
            if explicit is None:
                return own
            if isinstance(own, dict) and own.get("kind") == "tools":
                raise ValueError("grammar, grammar_schema: a request cannot hold both tools and a grammar")
            return explicit

        def _sampling_from_raw(self, req, kobold: bool) -> dict:
            """The raw APIs' sampling fields into the engine's sampling dict; checked_sampling validates it.
            `kobold` adds the KoboldCpp/Horde field names (rep_pen, max_length as max_tokens elsewhere...)."""
            s = {}
            g = req.get
            for k in ("temperature", "top_p", "min_p", "top_k", "presence_penalty", "frequency_penalty",
                      "repetition_penalty", "penalty_last_n", "seed", "tfs", "typical", "top_a",
                      "xtc_threshold", "xtc_probability", "dynatemp_min", "dynatemp_max", "dynatemp_exponent",
                      "smoothing_factor", "smoothing_curve", "thinking_temperature"):
                v = g(k)
                if v is not None:
                    s[k] = v
            if kobold:
                for k_src, k_dst in (("rep_pen", "repetition_penalty"), ("rep_pen_range", "penalty_last_n"),
                                     ("sampler_seed", "seed")):
                    v = g(k_src)
                    if v is not None:
                        s[k_dst] = v
                if g("rep_pen_range") == 0 and _num(g("rep_pen")) and float(g("rep_pen")) != 1.0:
                    # koboldcpp reads a range of 0 as the whole context; the engine's cap is the window max
                    s["penalty_last_n"] = PENALTY_WINDOW_MAX
                dr = g("dynatemp_range")
                if dr is not None and _num(dr) and float(dr) > 0 and "dynatemp_min" not in s:
                    temp = float(g("temperature") or 1.0)
                    s["dynatemp_min"] = max(0.0, temp - float(dr))
                    s["dynatemp_max"] = max(0.0, temp + float(dr))
            lo, hi = s.get("dynatemp_min"), s.get("dynatemp_max")
            if _num(lo) and _num(hi) and float(lo) > float(hi):
                raise ValueError("dynatemp_min must not exceed dynatemp_max")
            checked_sampling(s)
            self.svc.require_more_samplers(s)
            # koboldcpp's field is singular, the horde's plural; both name the same thing
            order = g("samplers_order")
            if order is None:
                order = g("sampler_order")
            checked_sampling({"mirostat": g("mirostat"), "samplers_order": order,
                              "rep_pen_slope": g("rep_pen_slope")})
            return s

        def _completions(self, req):
            """OpenAI's POST /v1/completions: the raw prompt continues as the model writes it - no chat
            template, no thinking, no tools.  The samplers are the chat path's plus the horde set (--more-samplers
            on); `grammar` or `grammar_schema` holds the text to a GBNF grammar (--gbnf-grammar on).
            `suffix` is the text that follows the completion: the model reads it after the prompt (an infill) and
            the reply holds the completion alone, or the prompt, the completion and the suffix with `echo`.
            `stop` strings end the completion and are left out of it."""
            prompt = req.get("prompt")
            if isinstance(prompt, list):
                if not all(isinstance(x, str) for x in prompt):
                    raise ValueError("prompt: a string or a list of strings (one completion; a list of one is taken)")
                if len(prompt) != 1:
                    raise ValueError("prompt: a list names exactly one prompt (n is not supported)")
                prompt = prompt[0]
            if not isinstance(prompt, str):
                raise ValueError("prompt: a string or a list of strings")
            checked_n(req)                                # and an n other than 1, as in _openai
            suffix = req.get("suffix")
            if suffix is not None and not isinstance(suffix, str):
                raise ValueError("suffix: a string")
            echo = bool(req.get("echo"))
            max_new = _checked_max_tokens(req, "max_tokens", "max_completion_tokens")   # 0/-1: the rest of the context
            stop = req.get("stop")
            stop_strings(req)                                 # a bad stop is a 400 before streaming, as in _openai
            sampling = self._sampling_from_raw(req, kobold=False)
            spec = self._request_grammar(req)
            if spec is not None:
                sampling[GRAMMAR_KEY] = dict(spec, think=False)      # held from the first generated token
            if stop is not None:
                sampling["stop"] = stop
            sampling[BIAS_KEY] = checked_bias(req, self.svc.engine)
            self._open_live("cmpl-" + uuid.uuid4().hex[:24], req)
            self._take_turn(bool(req.get("stream")), prompt=prompt)
            self.svc.load()
            ctx = self.svc.engine.max_context
            if ctx <= 0:
                ctx = getattr(self.svc.engine, "known_ctx", 0)
            unset = max_new <= 0
            if unset:
                max_new = max(0, ctx - CTX_SLACK) if ctx else 4096
            prompt_text = PromptText(self.svc.tok, prompt + suffix if suffix else prompt, (), tail=suffix or "",
                                     clip=unset or self.svc.fit_max_tokens)
            prompt_text.max_new = max_new
            cancel = self._client_cancel()
            stream = bool(req.get("stream"))

            def pieces():
                text = []
                for kind, x in self.svc.run_raw(prompt_text, max_new, sampling, cancel, session=self._session_id(req),
                                                live=self.live):
                    if kind == "piece":
                        text.append(x)
                        yield x, None
                    elif kind == "ping":
                        yield None, None
                    elif kind == "done":
                        yield None, (x, "".join(text))

            def chunk(text_piece, finish=None):
                return {"id": self.live.id, "object": "text_completion.chunk", "created": int(time.time()),
                        "model": self.svc.model,
                        "choices": [{"index": 0, "text": text_piece or "", "finish_reason": finish}]}

            if not stream:
                text, tail = [], None
                for piece, done in pieces():
                    if piece:
                        text.append(piece)
                    elif done is not None:
                        tail = done
                d, full = tail
                stop_hit = d.get("stop_sequence")
                body_text = prompt + full + suffix if echo and suffix else (prompt + full if echo else full)
                out = {"id": self.live.id, "object": "text_completion", "created": int(time.time()),
                       "model": self.svc.model,
                       "choices": [{"index": 0, "text": body_text, "finish_reason": finish_reason(d["finish"]),
                                    "stop_reason": stop_hit}],
                       "usage": {"prompt_tokens": d["prompt_tokens"], "completion_tokens": d["completion_tokens"],
                                 "total_tokens": d["prompt_tokens"] + d["completion_tokens"]}}
                return self._json(200, out)
            self._sse()
            head = prompt if echo else ""                  # with echo the prompt leads the stream and the suffix closes it
            tail = suffix if echo and suffix else ""
            try:
                for piece, done in pieces():
                    if piece:
                        self.wfile.write(b"data: " + json.dumps(chunk(head + piece)).encode() + b"\n\n")
                        head = ""
                    elif done is not None:
                        d, full = done
                        last = chunk(head + tail, finish=finish_reason(d["finish"]))
                        last["choices"][0]["stop_reason"] = d.get("stop_sequence")
                        last["usage"] = {"prompt_tokens": d["prompt_tokens"], "completion_tokens": d["completion_tokens"],
                                         "total_tokens": d["prompt_tokens"] + d["completion_tokens"]}
                        self.wfile.write(b"data: " + json.dumps(last).encode() + b"\n\n")
                        self.wfile.write(b"data: [DONE]\n\n")
                    else:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except ClientGone:
                pass

        def _kobold_generate(self, req):
            """KoboldCpp's POST /api/v1/generate (sync) and /api/extra/generate/stream (SSE): the horde worker's
            text API.  The prompt continues raw; the samplers are the horde set (rep_pen, top_a, tfs, typical,
            dynatemp, smoothing, xtc; mirostat is refused).  `stop_sequence` strings end the generation and are
            left out of the text, as koboldcpp's `trim_stop` (its default, true) has them; with `trim_stop`
            false the stop string that ended the generation is the text's end."""
            kobold_stream = self.path.split("?")[0].rstrip("/") == "/api/extra/generate/stream"
            prompt = req.get("prompt")
            if not isinstance(prompt, str):
                raise ValueError("prompt: a string")
            max_new = int(req.get("max_length") or 0)
            sampling = self._sampling_from_raw(req, kobold=True)
            spec = self._request_grammar(req)
            if spec is not None:
                sampling[GRAMMAR_KEY] = dict(spec, think=False)      # held from the first generated token
            stop = req.get("stop_sequence")
            if stop is not None and not isinstance(stop, list):
                raise ValueError("stop_sequence: a list of strings")
            if stop:
                sampling["stop"] = stop
            trim_stop = req.get("trim_stop")
            if trim_stop is not None and not isinstance(trim_stop, bool):
                raise ValueError("trim_stop: true or false")
            self._open_live("kcpp-" + uuid.uuid4().hex[:24], req)
            self._take_turn(kobold_stream, prompt=prompt)
            self.svc.load()
            ctx = self.svc.engine.max_context
            if ctx <= 0:
                ctx = getattr(self.svc.engine, "known_ctx", 0)
            unset = max_new <= 0
            if unset:
                max_new = max(0, ctx - CTX_SLACK) if ctx else 4096
            prompt_text = PromptText(self.svc.tok, prompt, (), clip=unset or self.svc.fit_max_tokens)
            prompt_text.max_new = max_new
            cancel = self._client_cancel()

            pieces = []

            def kept_stop(done):
                """The stop string the text keeps: koboldcpp leaves it in only with trim_stop false."""
                return (done.get("stop_sequence") or "") if trim_stop is False else ""

            def collect():
                text, done = [], None
                for kind, x in self.svc.run_raw(prompt_text, max_new, sampling, cancel,
                                                session=self._session_id(req), live=self.live):
                    if kind == "piece":
                        text.append(x)
                    elif kind == "done":
                        done = x
                return "".join(text), done

            if not kobold_stream:
                text, done = collect()
                return self._json(200, {"results": [{"text": text + kept_stop(done)}]})
            self._sse()
            try:
                for kind, x in self.svc.run_raw(prompt_text, max_new, sampling, cancel,
                                                session=self._session_id(req), live=self.live):
                    if kind == "piece":
                        pieces.append(x)
                        self.wfile.write(b"data: " + json.dumps({"token": x}).encode() + b"\n\n")
                    elif kind == "ping":
                        self.wfile.write(b": keep-alive\n\n")
                    elif kind == "done":
                        text = "".join(pieces) + kept_stop(x)
                        self.wfile.write(b"data: " + json.dumps({"text": text, "events": None,
                                                                 "finish_reason": x["finish"]}).encode() + b"\n\n")
                    self.wfile.flush()
            except ClientGone:
                pass

        def _tokenize(self, req):
            """llama.cpp's /tokenize: the model's token ids for `content`, special-token text read as its token unless
            `parse_special` is false."""
            content, parse = req.get("content"), req.get("parse_special", True)
            if not isinstance(content, str):
                raise ValueError("content: a string")
            if not isinstance(parse, bool):
                raise ValueError("parse_special: true or false")
            self._json(200, {"tokens": self.svc.tok.encode(content, parse_special=parse)})

        def _detokenize(self, req):
            """llama.cpp's /detokenize: the text of `tokens`, a list of the model's token ids."""
            ids = req.get("tokens")
            if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids):
                raise ValueError("tokens: a list of token ids")
            try:
                text = self.svc.tok.decode(ids)
            except (IndexError, KeyError):
                raise ValueError("tokens: an id outside the model's vocabulary") from None
            self._json(200, {"content": text})

        def _apply_template(self, req):
            """llama.cpp's /apply-template: render the chat template for `messages` (and optional `tools`,
            `reasoning_effort`, `chat_template_kwargs`, etc.) without generating or taking a slot."""
            messages, tools, kw = openai_to_messages(req)
            tools, _ = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)
            prompt = self.svc.render_text(messages, tools, self.svc.thinking_kwargs(kw))[0]
            self._json(200, {"prompt": prompt})

        def _count_tokens(self, req):
            """Anthropic's token count: the rendered, tokenized prompt, without running the model."""
            messages, tools, kw = anthropic_to_messages(req, self.svc.anthropic_think_unasked)
            tools, _ = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)   # same 400 as the request itself ("none": no tools)
            stop_strings(req)                                 # same 400 as the request itself
            self._json(200, {"input_tokens": len(self.svc.encode_prompt(messages, tools, kw))})

        def _anthropic(self, req):
            messages, tools, kw = anthropic_to_messages(req, self.svc.anthropic_think_unasked)
            tools, force = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)   # "any" / {"type": "tool", "name": N}
            max_new = _checked_max_tokens(req, "max_tokens")           # 0/-1: the rest of the context
            response_format = anthropic_format(req)            # structured outputs
            try:
                self.svc.require_grammar(response_format)
            except ValueError as e:
                raise ValueError(str(e).replace("response_format json_schema and json_object", "output_config.format json_schema")) from None
            req[GRAMMAR_KEY] = self._explicit_grammar(req, self.svc.grammar_for(
                tools, req.get("tool_choice"), req.get("tools"), response_format))
            self.svc.reasoning_budget(req)                         # a bad value is a 400 before streaming
            checked_sampling(req)                             # likewise a sampling value out of range
            self.svc.require_more_samplers(req)              # likewise a sampler the server was not started for
            req[LOGPROBS_KEY] = checked_logprobs(req)         # Basalt's logprobs, as Chat Completions takes them
            stop_strings(req)                                 # likewise a bad stop
            self._open_live("msg_" + uuid.uuid4().hex[:24], req)
            self._take_turn(bool(req.get("stream")), messages=messages)
            self.svc.load()
            ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force,
                                                 image_access=self._image_access())
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            cancel = self._client_cancel()
            events = primed(self.svc.monitor.capture(
                anthropic_events(self.svc, req, ids, thinking, tools, max_new, cancel, force=force,
                                  session=self._session_id(req), live=self.live,
                                  pin_session=self._pin_session()), "anthropic"), ids)
            if not req.get("stream"):
                return self._json(200, anthropic_collect(events))
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: an Anthropic error event
                err = {"type": "error", "error": {"type": "api_error", "message": self._died(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # engine ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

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

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second process hijack an already-bound port; use SO_EXCLUSIVEADDRUSE instead.
    allow_reuse_address = os.name != "nt"
    request_queue_size = 256      # socketserver's backlog of 5 resets some clients of a burst of simultaneous connections

    router: Router | None = None

    def __init__(self, server_address, request_handler_cls, *args, **kwargs):
        # socketserver only knows AF_INET; an IPv6 literal needs the other family, or the
        # bind fails with getaddrinfo and the port probe blames a port that is free
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        self.log_stop = threading.Event()
        super().__init__(server_address, request_handler_cls, *args, **kwargs)

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def shutdown(self):
        self.log_stop.set()
        if getattr(self, "ui_state", None) is not None:
            self.ui_state.close()
        super().shutdown()

    def server_close(self):
        self.log_stop.set()
        if getattr(self, "ui_state", None) is not None:
            self.ui_state.close()
        super().server_close()
        if self.router is not None:
            self.router.stop_telemetry()           # serve() started the sampler, so closing the server ends it

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a hang-up needs no stack trace
            super().handle_error(request, client_address)


def serve(target: Service | Router, host="127.0.0.1", port=8080) -> ThreadingHTTPServer:
    router = target if isinstance(target, Router) else Router([target])
    shared = router.shared
    shared.host_names = host_names_for(host, shared.allowed_hosts, shared.trusted_origins)
    if router.services:                                 # with models still to register, they start it
        router.start_telemetry()
    httpd = Server((host, port), make_handler(router))
    httpd.router = router
    httpd.ui_state = UIState(router)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
