"""Route tables, timeouts, and path helpers for the HTTP request handler."""
from __future__ import annotations

import json
import re

from serve.engine.errors import ServerStarting
from serve.handler_pages import CONFIG_ROUTES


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
    "/v1/experts/release": "expert VRAM can be released",
    "/v1/experts/reload": "released experts can be loaded again",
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
# Anthropic clients add /v1/messages to their base URL themselves, so a base URL that already ends in /v1 makes them
# post /v1/v1/messages. These two paths mean the same as the real ones; nothing else is aliased.
V1_V1_ALIASES = {"/v1/v1/messages": "/v1/messages", "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens"}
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
    "/v1/experts/release", "/v1/experts/reload",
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


def request_path(target: str) -> str:
    """The route of a request target: no query, no trailing slash, and a doubled /v1 of the two Anthropic paths undone."""
    path = target.split("?")[0].rstrip("/")
    return V1_V1_ALIASES.get(path, path)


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
