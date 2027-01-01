"""The HTTP server and its request handler: routes, authentication, CORS and streaming."""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlsplit
from serve.adapted import AdaptedService, base_of, on_replica, route_chat
from serve.api.logs import stream_logs
from serve.api.responses import error_body as responses_error_body
from serve import web_files
from serve.api.documents import sources as document_sources
from serve.engine.errors import (ClientGone, EngineDied, EngineError, EngineStarting, EngineStuck, GpuBusy, ModelBusy,
                                 ModelUnavailable, QueueFull, QueueTimeout, ServerPaused, ServerStarting)
from serve.security import (frame_ancestors, host_allowed, key_matches, may_edit, origin_allowed, page_origin,
                            peer_of, remote_reason)
from serve.live import AnswerNowRefused
from serve.monitor import clear as clear_monitor, gather
from serve.prompt import ContextOverflow, replace_surrogates
from serve.router import POOL_PREFIX_CHARS, Router
from serve.session_dates import session_date_kw
from serve.startup import RETRY_AFTER_S
from serve.service_core import QUEUE_BEAT_S
from serve.service import Service
from serve.util.console import tagged
from serve.util.ui_state import stream_state
from serve.handler_body import HTTP_HEAD_S, BadBody, _json_object, body_reading, request_path
from serve.handler_chat import ChatRoutes, json_bytes
from serve.handler_pages import CONFIG_ROUTES, CONTROL_BODY_MAX, page_routes
from serve.handler_raw import RawRoutes, stream_request
from serve.handler_server import Server, _server, listen_socket, serve_http
from serve.api.openapi import docs_page, spec as openapi_spec
from serve.image_ids import owner as image_owner


# Routes that answer only a POST. A GET on one is a client that probed the address (a connectivity check from an
# editor or an HTTP tool) rather than a path that does not exist, so it is told the method, not "not found" (#1220).
POST_ONLY_PATHS = frozenset({
    "/v1/chat/completions", "/v1/completions", "/v1/completions/stream", "/v1/messages", "/v1/messages/count_tokens",
    "/v1/responses", "/tokenize", "/detokenize", "/api/v1/generate", "/api/extra/generate/stream",
    "/api/extra/tokencount",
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
# The model's routes outside /v1/: like /v1/*, a foreign page's POST to one is refused when the server has no API key
MODEL_PATHS = frozenset({
    "/tokenize", "/detokenize", "/apply-template", "/api/v1/generate", "/api/extra/generate/stream",
    "/api/extra/tokencount",
})
# Routes that mutate server/model state: require JSON + same-origin (or trusted origin) before reading any body
OWN_PAGE_ROUTES = {
    "/api/monitor/clear": "the request monitor can be cleared",
    "/sleep": "the model can be put to sleep or woken",
    "/wake": "the model can be put to sleep or woken",
    "/pause": "the server can be paused and resumed",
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
    "/v1/cache/clear": "the conversation cache can be emptied",
    "/api/salty/propose": "a config change can be proposed",
    "/api/salty/save": "the config can be changed",
    **CONFIG_ROUTES,
}
_CORS_HEADER_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z, ]+")
TURN_POLL_S = 0.5                           # how soon a request waiting for its turn notices its client left
# The longest a connection may stay silent before its handler thread gives it up. Without one, a client whose
# connection died without a close (a laptop sleeping, a link dropping mid-body) left the thread blocked in
# rfile.read() for the life of the server: the request never reached the engine and the thread was lost. It is a
# per-read deadline, not a total one - a slow client that keeps sending bytes is never cut off. A header read that
# expires is ended by handle_one_request itself; a body that stops arriving is the 408 in _body. The request line and
# headers, which come before any authentication, also have a total deadline (handler_body.HTTP_HEAD_S).
HTTP_BODY_S = 60.0
# A static answer (a page, a web file, a font) keeps its connection for the next request, which may come this long later.
KEEP_ALIVE_S = 5.0
# A refusal's drain holds the connection this long for a body that stops arriving, as _control_body does.
DRAIN_BODY_S = 2.0
# The page and its own data: with --web-port split from --port, these routes live on the web listener and the API
# listener answers 404 for them (a client with the key through a tunnel must not open the monitor), while the web
# listener answers 404 for the client APIs. The model controls (/load, /v1/load, /sleep, /wake, ...) belong to the
# page: they stay on the web listener, and the page reaches the client APIs on the API origin it is given. The health
# checks answer on both: a proxy in front of the API reads them as much as a watcher of the page does.
WEB_PATHS = frozenset({
    "", "/api-monitor", "/status",
    "/api/state/stream", "/api/logs", "/api/logs/stream", "/api/monitor", "/api/monitor/clear",
    "/api/pricing", "/api/totals-reset", "/api/docs/search", "/api/docs/read", "/api/salty/config",
    "/api/salty/propose", "/api/salty/save", *CONFIG_ROUTES,
    "/load", "/unload", "/sleep", "/wake", "/pause", "/models/load", "/models/unload",
    "/v1/load", "/v1/unload", "/v1/vram", "/v1/trace", "/v1/cache/clear",
})
WEB_PREFIXES = ("/web/", "/fonts/")
BOTH_PATHS = frozenset({"/health", "/api/health", "/openapi.json", "/docs", "/redoc"})


def _serves(path: str, surface) -> bool:
    """Whether this listener answers `path`: one socket (surface None) answers everything; split, the page's own
    routes answer on the web listener and the client APIs on the API listener, each 404ing the other's."""
    if (path == "/api/config" or path.startswith("/api/config/")) and path not in CONFIG_ROUTES:
        return False
    if surface is None or path in BOTH_PATHS:
        return True
    web = path in WEB_PATHS or path.startswith(WEB_PREFIXES)
    return web if surface == "web" else not web


def starting_guard(method):
    """A route that needs a model the server has not registered yet answers 503 with Retry-After."""
    def guarded(self):
        try:
            return method(self)
        except ServerStarting as e:
            self._starting(e)
    return guarded


def api_origin_script(api_host: str | None, api_port: int) -> bytes:
    """The script that tells a page on the web listener where the client APIs are: the host the browser used for the
    page (a LAN address, a host name, localhost), or `api_host` when the API listens on an address of its own."""
    host = json.dumps(api_host).replace("<", "\\u003c")
    return (f'<script>window.BT_API_ORIGIN = location.protocol + "//" + ({host} || location.hostname) + ":{api_port}/";'
            f'</script>\n').encode()


def make_handler(target: Service | Router, surface=None, web_port=None, api_script=b""):
    """`surface` None: one socket, every route. "api" or "web": one of the two listeners of split ports; the API one
    takes `web_port` (the page's, whose origin it lets in), the web one `api_script` (api_origin_script)."""
    router = target if isinstance(target, Router) else Router([target])
    shared = router.shared                                  # the settings every model shares

    class Handler(ChatRoutes, RawRoutes, page_routes(router, shared), body_reading(shared), BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        timeout = HTTP_BODY_S                               # StreamRequestHandler.setup puts it on the connection:
        # every header, body read and write carries the deadline, so no half-open client holds a thread forever
        disable_nagle_algorithm = True                      # streamed events go at once: no waiting for a coalesced segment

        watch_done = None                                   # stops this request's disconnect watcher
        cancel = None                                       # set when the client left
        turn = None                                         # this request's router turn
        sse_open = False                                    # the stream's headers went out
        live = None                                         # this request's entry in router.live (answer now)

        # a request's session identity, the headers a load balancer names its flows by (tinyllb's order), then the
        # request body's own field; the slot the engine runs a conversation in follows it.  The grok build CLI names
        # its conversations with x-grok-conv-id / x-grok-session-id on every request, to any base URL.  Deliberately
        # not here: x-client-request-id, which identifies one request and would give every turn a session of its own.
        SESSION_HEADERS = ("x-opencode-session-id", "x-opencode-session", "x-llm-flow-id", "x-claude-code-session-id",
                           "x-session-id", "x-session-affinity", "x-grok-conv-id", "x-grok-session-id")
        # Codex names its conversations with these; they are generic names, so anything above wins.  The thread is
        # one agent of a session, so it comes first
        CODEX_SESSION_HEADERS = ("thread-id", "session-id")

        def _session_id(self, req) -> str | None:
            """The conversation this request belongs to, or None when it names no session (admission is prompt-only)."""
            extra = getattr(router.shared, "session_headers", ())
            headers = (*extra, *(h for h in self.SESSION_HEADERS if h not in extra)) if extra else self.SESSION_HEADERS
            for h in headers:
                v = (self.headers.get(h) or "").strip()
                if v:
                    return v
            v = req.get("session_id") if isinstance(req, dict) else None
            if isinstance(v, str) and v:
                return v
            for h in self.CODEX_SESSION_HEADERS:
                v = (self.headers.get(h) or "").strip()
                if v:
                    return v
            return None

        def _response_store(self):
            return getattr(shared, "response_store", None)

        def do_DELETE(self):
            path = request_path(self.path)
            if not _serves(path, surface) or not self._stored_response(path, delete=True):
                self._json(404, responses_error_body("not found", code="not_found"))

        def _pin_session(self) -> bool:
            """Per-request opt-in (`x-session-conversations: 1`): keep this session pinned to a single slot."""
            return (self.headers.get("x-session-conversations") or "").strip() == "1"

        def _session_date_kw(self, kw, req, session, *, pin: bool = True):
            """Template kwargs with the session's pinned date, and the call that pins it once the prompt has rendered."""
            return session_date_kw(router.session_dates, self.svc.dialect, kw, req, session, pin=pin)

        def log_message(self, fmt, *args):
            pass

        def end_headers(self):
            """A chat response names its request id."""
            if self.live is not None:
                self.send_header("X-Request-Id", self.live.id)
                if isinstance(self.svc, AdaptedService) and self.svc.adapter:
                    self.send_header("X-Basalt-Adapter", self.svc.adapter)
            if getattr(self, "_image_session", None):
                self.send_header("X-Basalt-Image-Session", self._image_session)
            super().end_headers()

        def _open_live(self, rid: str, req: dict, session=None) -> None:
            """Register this request under its response id (and the client's x-client-request-id) for answer now."""
            self.live = router.live.open(rid, self._session_id(req) if session is None else session, (self.headers.get("x-client-request-id") or "").strip()[:256] or None)

        def parse_request(self):
            """Without an API key, check the Host header (DNS-rebinding protection); a key makes the check moot."""
            self._new_request()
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

        def _new_request(self) -> None:
            """A connection's next request starts as a first one: HTTP/1.0 that closes, unless a static answer keeps
            it open; the handler's own timeout per read (the class attribute, 60 s by default); no image session
            of the last request. Its request line is read before this runs, under the deadline that _static set
            (or setup's, for a first request)."""
            self.protocol_version = "HTTP/1.0"
            self.close_connection = True
            self.connection.settimeout(self.timeout)
            self._image_session = None

        def _static(self, asset, ctype: str, cache: str, headers=None) -> None:
            """A file or page of the console: 304 when the client has this version, else the body, gzip when the
            client takes it. Its connection stays open for the next request when the request was HTTP/1.1 with
            no body and no Connection: close; its next request line gets KEEP_ALIVE_S of idle time, and HTTP_HEAD_S
            in all."""
            gz = asset.gz is not None and web_files.accepts_gzip(self.headers.get("Accept-Encoding", ""))
            etag = f'"{asset.hash}-gz"' if gz else f'"{asset.hash}"'
            wants = [t.strip().lower() for t in (self.headers.get("Connection") or "").split(",")]
            # header text the parser left over (a stray CR, a colon-less line) may hold a length it did not read
            keep = (self.request_version == "HTTP/1.1" and "close" not in wants and not self.headers.defects
                    and not self.headers.get_payload()
                    and self.headers.get("Content-Length") is None and self.headers.get("Transfer-Encoding") is None)
            if keep:
                self.protocol_version = "HTTP/1.1"
            body = asset.gz if gz else asset.body
            not_mod = web_files.not_modified(self.headers.get("If-None-Match"), etag)
            self.send_response(304 if not_mod else 200)
            if not not_mod:                             # a 304 has no body, and no length or type of its own (RFC 9110)
                self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", cache)
            self.send_header("ETag", etag)
            self.send_header("Vary", "Accept-Encoding")
            if gz and not not_mod:
                self.send_header("Content-Encoding", "gzip")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            if not not_mod:
                self.send_header("Content-Length", str(len(body)))
            if keep:
                self.send_header("Connection", "keep-alive")
                self.send_header("Keep-Alive", f"timeout={KEEP_ALIVE_S - 1:g}")  # a second under the real idle wait
            self.end_headers()
            if not not_mod:
                self.wfile.write(body)
            self.close_connection = not keep
            if keep:
                self.connection.settimeout(KEEP_ALIVE_S)
                self.rfile.raw.deadline = time.monotonic() + HTTP_HEAD_S

        def _foreign_page(self) -> bool:
            """Without an API key, require an allowed Origin; browser POST bodies must also be JSON."""
            origin = self.headers.get("Origin")
            if shared.api_key or not origin:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), shared.host_names,
                                  [*shared.trusted_origins, *shared.cors_origins]) and not self._split_page(origin):
                print(f"[server] error: refused a request from web page {origin!r} "
                      f"(--api-key KEY, --allowed-host, --cors-origin)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; start the server with --api-key KEY, "
                                 f"or add the page's host with --allowed-host (or its origin with --cors-origin)"}})
                return True
            if self.command == "POST" and not self._is_json_content_type():
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def _foreign_stream(self) -> bool:
            """Refuse cross-site SSE reads before opening the stream."""
            get_all = getattr(self.headers, "get_all", None)
            raw_sfs = get_all("Sec-Fetch-Site") if get_all is not None else [self.headers.get("Sec-Fetch-Site")]
            for value in raw_sfs or ():
                if value and any(part.strip().lower() == "cross-site" for part in value.split(",")):
                    self._json(403, {"error": {"type": "forbidden", "message": "cross-site stream refused"}})
                    return True
            raw_origins = get_all("Origin") if get_all is not None else [self.headers.get("Origin")]
            for value in raw_origins or ():
                origin = (value or "").strip()
                if not origin:
                    continue
                if not origin_allowed(origin, self.headers.get("Host"), shared.host_names,
                                      shared.trusted_origins) and not self._split_page(origin):
                    self._json(403, {"error": {"type": "forbidden",
                                               "message": f"cross-origin stream refused for {origin}"}})
                    return True
            return False

        def _image_access(self):
            """What this request may name as an image, from its own connection."""
            why = "remote-only" if shared.image_sources.remote_only else remote_reason(self.client_address, self.headers)
            return replace(shared.image_sources, local=not why, why=why, peer=peer_of(self.client_address))

        def _route_chat(self, messages):
            if self.headers.get("X-Basalt-Auto-Adapter", "").lower() != "off":
                selected = route_chat(self.svc, messages)
                if selected is not self.svc:
                    if self.live is not None:
                        print(tagged("adapter", f"auto {selected.adapter or '[BASE]'}"), flush=True)
                    self.svc = selected

        def _take_turn(self, stream: bool = False, *, messages=None, prompt: str = "", forced: bool = False) -> None:
            """Wait for this request's model to be loaded and its turn to come, which may take a swap. A stream gets
            its headers and keep-alives while it waits; a client that leaves gives its place up (ClientGone)."""
            live = self.live
            if messages:
                self._route_chat(messages)
            prefix = ""
            if live is not None and not live.session and base_of(self.svc) in router.pools:
                if messages is None:
                    prefix = "text\n" + prompt[:POOL_PREFIX_CHARS]
                else:
                    # Each message has its own boundary so adding turns preserves the earlier prefix.
                    chunks, remaining = ["chat\n"], POOL_PREFIX_CHARS - len("chat\n")
                    for message in messages:
                        chunk = json.dumps(message, sort_keys=True, ensure_ascii=False)[:remaining] + "\n"
                        chunks.append(chunk)
                        remaining -= len(chunk)
                        if remaining <= 0:
                            break
                    prefix = "".join(chunks)
            self.turn = router.join(self.svc, generation=live is not None, session=live.session if live else None,
                                    prefix=prefix, forced=forced)
            if not router.wait(self.turn, 0):
                cancel, beat = self._client_cancel(), time.monotonic()
                while not router.wait(self.turn, router.poll_s(self.turn, TURN_POLL_S)):
                    if cancel.is_set():
                        raise ClientGone
                    router.check_timeout(self.turn)
                    if stream and time.monotonic() - beat >= QUEUE_BEAT_S:
                        beat = time.monotonic()
                        try:
                            self._sse()
                            self.wfile.write(b": keep-alive\n\n")
                            self.wfile.flush()
                        except OSError:
                            raise ClientGone from None
            self.svc = on_replica(self.svc, self.turn.replica)

        def _split_page(self, origin) -> bool:
            """On the API listener of split ports: `origin` is this server's own page, on the web port."""
            return surface == "api" and page_origin(origin, self.headers.get("Host"), shared.host_names, web_port)

        def _cors(self):
            """CORS headers, only for /v1/* and a listed origin or, with split ports, the server's own page."""
            if not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in shared.cors_origins:
                allow = "*"
            elif origin and (origin in shared.cors_origins or self._split_page(origin)):
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            # echo the requested headers: "*" does not cover Authorization
            asked = (self.headers.get("Access-Control-Request-Headers") or "").strip()
            if not asked or len(asked) > 4096 or not _CORS_HEADER_RE.fullmatch(asked):
                asked = "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta"
            self.send_header("Access-Control-Allow-Headers", asked)
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Access-Control-Expose-Headers", "X-Request-Id, X-Basalt-Image-Session")

        def do_OPTIONS(self):
            # preflights carry no credentials, so no API key check
            if not _serves(request_path(self.path), surface):
                return self._json(404, {"error": {"message": "not found"}})
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _stream_error(self, obj) -> None:
            """An error after the stream's headers went out, in the API's own form."""
            path = request_path(self.path)
            err = obj.get("error") if isinstance(obj.get("error"), dict) else {"message": str(obj)}
            if path == "/v1/messages":
                data = b"event: error\ndata: " + json_bytes({"type": "error", "error": err}) + b"\n\n"
            elif path == "/v1/responses":
                event = {"type": "error", "code": err.get("code"), "message": err.get("message")}
                data = b"event: error\ndata: " + json_bytes(event) + b"\n\n"
            else:
                data = b"data: " + json_bytes({"error": err}) + b"\n\ndata: [DONE]\n\n"
            self.wfile.write(data)
            self.wfile.flush()

        def _queue_refused(self, e) -> None:
            """A queue limit's answer, in the shape of the API called: 429 for a full queue, 503 for a wait that ran
            out; a stream that already sent its keep-alives gets it as its error event."""
            full = isinstance(e, QueueFull)
            if request_path(self.path) == "/v1/messages":
                body = {"type": "error", "error": {"type": "rate_limit_error" if full else "overloaded_error",
                                                   "message": str(e)}}
            else:
                body = responses_error_body(str(e), "rate_limit_error" if full else "server_error",
                                            code="rate_limit_exceeded" if full else "queue_timeout")
            self._json(429 if full else 503, body, {"Retry-After": str(RETRY_AFTER_S)})

        def _starting(self, e) -> None:
            self._drain_body()
            self._json(503, {"error": {"type": "server_error", "message": str(e)}}, {"Retry-After": str(RETRY_AFTER_S)})

        def _json(self, code, obj, headers=None):
            raw = body = None
            if not self.sse_open:
                try:
                    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False)
                except (TypeError, ValueError):
                    if getattr(self, "svc", None) is not None:
                        self.svc.monitor.json(code, obj)
                    raise
                body = raw.encode("utf-8", errors="backslashreplace")
            if getattr(self, "svc", None) is not None:
                self.svc.monitor.json(code, obj, encoded=raw)
            if self.sse_open:
                return self._stream_error(obj)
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

        def _drain_body(self) -> None:
            """Read and drop a body this route will not read, up to the control-body cap: a connection closed
            with unread bytes in its receive buffer is reset on Windows, and the client can lose the answer
            owed to it; a body above the cap is left unread rather than held. A body already read is not read
            again, and a body that stops arriving, or drips, holds the refusal for the control-body deadline in all,
            not the socket's."""
            if getattr(self, "_body_read", False) or self._awaits_continue():     # the refusal tells it to keep its body
                return
            timeout = self.connection.gettimeout()
            self.connection.settimeout(DRAIN_BODY_S)
            self.rfile.raw.deadline = time.monotonic() + DRAIN_BODY_S
            try:
                self._body(limit=CONTROL_BODY_MAX)
            except (BadBody, OSError, ValueError):
                self.close_connection = True
            finally:
                self.rfile.raw.deadline = None
                self.connection.settimeout(timeout)

        def _authorized(self) -> bool:
            if not shared.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if key_matches(given, shared.api_key):
                return True
            self._drain_body()
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _html(self, body: bytes) -> None:
            """A page of this server. Another site's page may not frame it: its buttons control the model."""
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Security-Policy", frame_ancestors(shared.trusted_origins))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @starting_guard
        def do_GET(self):
            path = request_path(self.path)
            if _serves(path, surface) and self._stored_response(path):
                return
            if not _serves(path, surface):
                self._drain_body()
                return self._json(404, {"error": {"message": "not found"}})
            if path.startswith("/fonts/"):
                name = path[len("/fonts/"):]
                asset = web_files.load(web_files.WEB / "fonts" / name) if "/" not in name and "\\" not in name and name.endswith(".woff2") else None
                if asset is None:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                return self._static(asset, "font/woff2", "max-age=86400")
            if path.startswith("/web/"):
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml", ".png": "image/png", ".webp": "image/webp"}
                ext = os.path.splitext(name)[1]
                asset = web_files.load(web_files.WEB / name) if "/" not in name and "\\" not in name and ext in types else None
                if asset is None:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                v = parse_qs(urlsplit(self.path).query).get("v", [""])[0]
                cache = "max-age=31536000, immutable" if v and v == asset.hash else "no-cache"
                return self._static(asset, types[ext], cache)
            if path == "/openapi.json":                          # the API's own document; inert without a client, like the page
                build = router.build()
                return self._json(200, openapi_spec(build["version"] if build else None))
            if path in ("/docs", "/redoc"):
                return self._html(docs_page(path).encode())
            if path in ("", "/api-monitor"):                # one shell serves both views; it is inert without the data, so it needs no key
                asset = web_files.page(api_script)          # api_script: split ports, before any script, where the client APIs are
                if asset is None:
                    return self._json(404, {"error": {"message": "not found"}})
                return self._static(asset, "text/html; charset=utf-8", "no-cache",
                                    {"Content-Security-Policy": frame_ancestors(shared.trusted_origins)})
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
                    from serve.prometheus import (CONTENT_TYPE as PROM_CT, prom_entries, render_prometheus,
                                                  wants_prometheus)
                    if wants_prometheus(self.headers.get("Accept"), fmt):
                        if name is not None:
                            svcs = [router.service_for(name)]
                            if svcs[0] is None:
                                self._json(404, {"error": {"message": "model not found"}})
                                return
                        else:
                            svcs = list(router.services) if getattr(router, "services", None) else [router.shown()]
                        body = render_prometheus(prom_entries(router, svcs)).encode("utf-8")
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
                        self._json(200, router.metrics(shown, combined=name is None))
            elif path in ("/api/docs/search", "/api/docs/read", "/api/salty/config"):
                if self._authorized():
                    self._salty(path)
            elif path == "/api/logs":
                if self._authorized():
                    self._logs()
            elif path == "/api/logs/stream":
                if self._authorized() and not self._foreign_stream():
                    stream_logs(self, shared.logs)
            elif path == "/api/state/stream":
                if self._authorized() and not self._foreign_stream():
                    stream_state(self, self.server.ui_state,
                                 may_edit(self.client_address, self.headers, shared.api_key, shared.host_names))
            elif path in ("/health", "/api/health"):
                return self._health()
            elif path == "/status":
                if not self._authorized():                  # it shows the last answer's tail
                    return
                self._status()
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
                    self._v1_status()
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
            if not _serves(path, surface):
                self._drain_body()
                return self._json(404, {"error": {"message": "not found"}})
            if not self._authorized():
                return
            if (path.startswith("/v1/") or path in MODEL_PATHS) and self._foreign_page():
                self._drain_body()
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
                except ServerPaused as e:
                    self._starting(e)
                except (QueueFull, QueueTimeout) as e:
                    self._queue_refused(e)
                except ClientGone:
                    pass
                finally:
                    self._end_request()
                return
            try:
                body_limit = CONTROL_BODY_MAX if own_what is not None else None
                if path == "/v1/completions/stream":
                    req, stream_lines = stream_request(self)     # the first NDJSON line; the rest streams in
                else:
                    req, stream_lines = _json_object(self._body(body_limit) or b"{}"), None
                if path == "/v1/conversations" and getattr(shared, "response_store", None) is not None:
                    if set(req) - {"model", "metadata", "items"} or req.get("metadata") not in (None, {}) or req.get("items") not in (None, []):
                        return self._json(400, responses_error_body("conversation creation accepts no initial items or metadata", code="unsupported_parameter"))
                    return self._json(200, shared.response_store.create_conversation(self._response_scope()))
                if path in ("/api/salty/propose", "/api/salty/save"):
                    return self._salty_change(path, req)
                if path in CONFIG_ROUTES:
                    return self._config_text(path.rpartition("/")[2], req)
                if path in ("/sleep", "/wake"):
                    if set(req) == {"model"}:                   # one model, as idle-sleep: its next request wakes it
                        router.await_model(req["model"])
                        target = router.service_for(req["model"])
                        if target is None:
                            self._json(404, {"error": {"message": "model not found"}})
                            return
                        result = router.sleep_model(target, wake=path == "/wake")
                    elif path == "/sleep" and set(req) == {"wait_s"}:
                        seconds = req["wait_s"]
                        if type(seconds) not in (int, float) or not 0 <= seconds <= 3600:
                            raise ValueError("wait_s must be a number of seconds from 0 to 3600")
                        result = router.sleep_control(wait_s=seconds)
                    elif not req:                               # every loaded model, held until POST /wake
                        result = router.sleep_control(wake=path == "/wake")
                    else:
                        extra = ', {"wait_s": SECONDS}' if path == "/sleep" else ""
                        raise ValueError('send an empty JSON object' + extra + ', or {"model": NAME}')
                    code = (200 if result in ("asleep", "awake") else 409 if result == "busy"
                            else 501 if result == "unsupported" else 503)
                    body = {"status": str(result)}
                    if getattr(result, "reason", None):                 # a refusal: its numbers, then why
                        body = {**result.fields, "status": str(result), "reason": result.reason}
                    self._json(code, body)
                    return
                if path == "/pause":                             # refuse new requests at once; unload if asked
                    if req and set(req) != {"unload"}:
                        raise ValueError('send an empty JSON object, or {"unload": true|false}')
                    unload = req.get("unload", False)
                    if not isinstance(unload, bool):
                        raise ValueError("unload: true or false")
                    result = router.pause(unload)
                    self._json(200, {"status": "paused"} if result == "paused"
                                else {"status": "paused", "unload": result})
                    return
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
                    self.svc = target = base_of(target)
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
                    build = router.build()
                    self._json(200, {"status": result, **target.v1_status(), "engine": build["version"] if build else None})
                    return
                if path in ("/api/pricing", "/api/totals-reset"):
                    # A model change since the dialog opened must not redirect an edit to another account.
                    if "model" in req:
                        name = req["model"]
                        if not isinstance(name, str) or not name.strip():
                            raise ValueError("model: a non-empty model name")
                        router.await_model(name)
                        shown = next((s for s in list(router.services) if s.model == name), None)
                        if shown is None:
                            self._json(404, {"error": {"message": "model not found"}})
                            return
                    else:
                        shown = router.shown()
                if path == "/api/pricing":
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
                        totals = {"since": int(shown.totals_since), "requests": shown.requests_done, **shown.totals}
                        totals_with_cost(totals, shown.cost_input_per_million, shown.cost_output_per_million,
                                         shown.cost_cache_write_per_million, shown.cost_cache_hit_per_million)
                    self._json(200, {"status": "ok", "changed": list(updates), "totals": totals})
                    return
                if path == "/api/totals-reset":
                    if not shown.totals_path:
                        self._json(400, {"error": {"message": "no totals file configured"}})
                        return
                    from serve.totals import totals_reset_file
                    with shown.status_lock:
                        prev = totals_reset_file(shown.totals_path)
                        shown.totals = {"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0}
                        shown.requests_done = 0
                        shown.totals_since = time.time()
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
                if path == "/v1/cache/clear":                # empty the conversation cache's RAM and disk tiers
                    try:
                        self._json(200, router.clear_cache())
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
                    "/tokenize", "/detokenize", "/apply-template", "/v1/completions", "/v1/completions/stream",
                    "/api/v1/generate", "/api/extra/generate/stream", "/api/extra/tokencount")
                router.await_model(requested)                # a model still being registered is waited for, bounded
                self.svc = router.shown() if raw_model_optional else router.service_for(requested)
                if self.svc is None and router.one_name and isinstance(requested, str) and requested.strip():
                    # One model loaded: the name cannot route anywhere else, so an unknown one is still served by it,
                    # as Strata and llama.cpp's single-model servers do (#456). The reply names the served model, never
                    # the requested one (below). A missing or blank name stays a 404: a conversation must name its model.
                    self.svc = router.shown()
                if self.svc is None:
                    self._unknown_model(path, requested)
                    return
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    self.svc.monitor.begin(path, req)
                self.svc.request_ctx.path = path
                self.svc.request_ctx.model = self.svc.model  # always the served name, never the requested one
                self.svc.request_ctx.arrived = time.time()   # arrival timestamp for end-to-end / TTFT histograms
                with document_sources(self._image_access()):   # a document by URL or path follows the image rules
                    responses = path == "/v1/responses"
                    if responses or path in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"):
                        cache = self.svc.image_ids
                        if cache.requested(req, responses=responses):
                            scope, self._image_session = image_owner(self.headers, shared.api_key)
                            req = cache.request(req, scope, self.svc.vision, self._image_access(), responses=responses)
                    if path == "/v1/responses":
                        self._responses(req)
                    elif path == "/v1/chat/completions":
                        self._openai(req)
                    elif path == "/v1/completions":
                        self._completions(req)
                    elif path == "/v1/completions/stream":
                        self._completions_stream(req, stream_lines)
                    elif path == "/api/v1/generate" or path == "/api/extra/generate/stream":
                        self._kobold_generate(req)
                    elif path == "/api/extra/tokencount":
                        text = req.get("prompt")
                        if not isinstance(text, str):
                            raise ValueError("prompt: a string")
                        ids = self.svc.tok.encode(replace_surrogates(text), parse_special=True)
                        self._json(200, {"results": [{"value": len(ids)}]})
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
                else:
                    self._json(500, {"error": {"type": "server_error", "message": str(e)}})
            except BadBody as e:
                self.close_connection = True
                if path == "/v1/responses":
                    self._json(e.status, responses_error_body(str(e)))
                else:
                    self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ValueError as e:
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                elif path == "/v1/messages" and isinstance(e, ContextOverflow):
                    self._json(400, {"error": {"type": "invalid_request_error", "message": e.anthropic_text()}})
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except ServerStarting as e:
                self._starting(e)
            except ServerPaused as e:                         # the pause's refusal carries Retry-After
                self._starting(e)
            except (QueueFull, QueueTimeout) as e:
                self._queue_refused(e)
            except (GpuBusy, EngineStarting, ModelUnavailable) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except EngineDied as e:                          # before the answer started
                self._json(503, {"error": {"type": "server_error", "message": self._died(e)}})
            except EngineStuck as e:                         # the engine could not be ended
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except ClientGone:                               # it left while queued
                pass
            finally:
                self._end_request()

        def _end_request(self) -> None:
            if getattr(self, "svc", None) is not None:
                self.svc.drop_embeddings()
                self.svc.monitor.finish()
            if self.turn is not None:
                router.leave(self.turn)
                self.turn = None
            if self.watch_done is not None:
                self.watch_done.set()
            if self.live is not None:
                router.live.close(self.live)

    return Handler


def serve(target: Service | Router, host="127.0.0.1", port=8080, web_host="127.0.0.1", web_port=None, sock=None):
    return serve_http(target, make_handler=make_handler, api_origin_script=api_origin_script,
                      host=host, port=port, web_host=web_host, web_port=web_port, sock=sock)
