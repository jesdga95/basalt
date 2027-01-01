"""llama.cpp's router routes outside the OpenAI APIs, which its chat app calls: model load and unload, the status feed,
its name for answer now, and the tools, download and stream routes that answer as llama-server does with them off."""
from __future__ import annotations

from serve.engine.errors import EngineStuck, ServerPaused
from serve.live import AnswerNowRefused

# llama.cpp's paths outside /v1 that its web UI calls from its own site: CORS covers them too
CORS_PATHS = ("/props", "/models", "/models/load", "/models/unload", "/models/sse", "/slots", "/tools")
# llama-server's answer on /tools when it runs no tools itself: the app then stops asking. Basalt never runs a tool.
TOOLS_DISABLED = {"error": {"code": 403, "type": "feature_disabled", "message": "this feature is disabled"}}


def llama_routes(router, shared):
    """The mixin over make_handler's router and shared."""
    class LlamaRoutes:
        """The Handler methods behind llama.cpp's router routes."""

        def _model_feed(self) -> None:
            """GET /models/sse: the feed subscribes before the client sees the headers."""
            def write(data):
                self.wfile.write(data)
                self.wfile.flush()
            router.model_feed().stream(self._sse, write)

        def _llama_post(self, path, req) -> bool:
            """Answer a POST to one of llama.cpp's routes; False when `path` is not one of them. A bad body raises
            ValueError, which do_POST answers with a 400."""
            if path in ("/models/load", "/models/unload"):
                self._model_control(path, req)
            elif path == "/models":                          # llama-server downloads a model here
                self._json(501, {"error": {"code": 501, "type": "not_supported_error", "message":
                                 "basalt does not download models; list them in the configuration"}})
            elif path == "/v1/streams/lookup":               # no stream is kept for a client to resume
                self._json(200, [])
            elif path == "/v1/chat/completions/control":     # llama.cpp's name for answer now
                if req.get("action") != "reasoning_end":
                    raise ValueError("action: only reasoning_end is supported")
                rid = req.get("id")
                if not isinstance(rid, str) or not rid:
                    raise ValueError("id: the request's id")
                try:
                    self._json(200, {"success": True, **router.live.answer_now(rid, None)})
                except AnswerNowRefused as e:
                    self._json(e.status, {**e.body(), "success": False})
            else:
                return False
            return True

        def _llama_delete(self, path) -> None:
            """DELETE /v1/stream and DELETE /models, the only DELETE routes."""
            if path == "/v1/stream":                         # no stream is kept, so there is none to drop
                self._json(200, {"success": True})
            elif path == "/models":
                self._json(501, {"error": {"code": 501, "type": "not_supported_error",
                                           "message": "basalt does not delete model files"}})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def _control_origin(self) -> bool:
            """/models/load and /models/unload: _own_page's rules, and an origin given with --cors-origin passes too,
            where llama.cpp's web UI is served from its own site. "*" passes every origin, as it does for /v1: a chat
            request already swaps models, so a load or unload adds little."""
            origin = (self.headers.get("Origin") or "").strip().rstrip("/")
            if origin and (origin in shared.cors_origins or "*" in shared.cors_origins):
                if not self._is_json_content_type():
                    self._json(415, {"error": {"message": "send application/json"}})
                    return False
                return True
            return self._own_page("the model can be loaded or unloaded")

        def _model_control(self, path, req):
            """llama-server's POST /models/load and /models/unload. A load is queued and answered at once; GET
            /models/sse reports its progress. A model already in the asked state answers success too, and the feed
            sends its status again: the client's view was out of date. An unload while the model's load still waits
            for its turn cancels that load, as llama-server's does; once its swap has begun, the load runs to its end."""
            if req.get("model") is not None:
                router.await_model(req["model"])        # a model still being registered is waited for, bounded
            target = router.service_for(req.get("model"))
            if target is None:
                self._json(404, {"error": {"code": 404, "type": "not_found_error", "message": "model not found"}})
                return
            if path == "/models/load":
                if router.paused:                       # do_POST answers 503 with Retry-After, as for /load and /v1/load
                    raise ServerPaused("the server is paused; POST /wake before loading a model")
                if req.get("extra_args"):
                    raise ValueError("extra_args: basalt takes no per-load arguments")
                if router.entry(target)["status"]["value"] in ("loaded", "loading"):
                    self._repeat(target)
                else:
                    router.load_soon(target)
                self._json(200, {"success": True})
                return
            if router.cancel_load(target):              # the feed reports it unloaded again
                self._repeat(target)
                self._json(200, {"success": True})
                return
            try:
                result = router.unload(target)              # a parked model is ended without waking it
            except EngineStuck as e:
                self._json(503, {"error": {"code": 503, "type": "unavailable_error", "message": str(e)}})
                return
            if result == "busy":
                self._json(409, {"error": {"code": 409, "type": "model_busy", "message": "a request is running or queued"}})
            elif result == "unsupported":
                self._json(400, {"error": {"code": 400, "type": "invalid_request_error",
                                           "message": "this engine cannot be unloaded"}})
            else:
                self._repeat(target)
                self._json(200, {"success": True})

        def _repeat(self, target):
            if router.feed is not None:
                router.feed.repeat(target.model)

    return LlamaRoutes
