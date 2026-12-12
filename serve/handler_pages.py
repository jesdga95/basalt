"""The server's own routes: /props, the control bodies, the console's pages, logs and events, model lookups."""
from __future__ import annotations

import os
import re
from urllib.parse import parse_qs, unquote, urlsplit

from serve.api.responses import error_body as responses_error_body
from serve.engine.errors import EngineDied, EngineStuck, GpuBusy
from serve.docs_api import INDEX as DOCS_INDEX, DocsError
from serve.service import LOG_FIRST_LINES, LOG_MAX_LINES
from serve.handler_body import BadBody


CONTROL_BODY_MAX = 64 << 10                 # the body limit for control routes (/load, /unload, /api/pricing, ...)
# What this server offers beyond the OpenAI, Anthropic and llama.cpp APIs, listed under /props "basalt"
CAPABILITIES = ["answer_now", "logprobs", "documents"]


def page_routes(router, shared):
    """The mixin over make_handler's router and shared."""
    class PageRoutes:
        """The Handler methods behind the console's own routes and the model lookups."""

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
            if self.sse_open:
                return
            self.sse_open = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # proxies pass each event at once
            self._cors()
            self.end_headers()

        def _unknown_model(self, path, name):
            """404 for a name that serves nothing, or no name where several models are configured, in the shape of the
            API called. A request naming no model reaches here only through `Router.service_for`."""
            anthropic = path.startswith("/v1/messages")
            if name is None:
                text = "model: required" if anthropic else "model is required"
            else:
                text = f"model: {name}" if anthropic else f"The model '{name}' does not exist"
            if anthropic:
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

        def _catalog_body(self) -> dict:
            """The models page's catalog: every model the docs list, the packs found for it, and — for a pack the
            config names — whether the server has it loaded. The config's alias is the model's runtime name."""
            from serve.model_catalog import catalog
            out = catalog(getattr(shared, "config_entries", None) or [],
                          getattr(shared, "config_dir", "") or None,
                          model_dir=getattr(shared, "model_dir", None))
            rows = {row.get("id"): row for row in router.models() if isinstance(row, dict)}
            for model in out["models"]:
                for pack in model.get("packs") or []:
                    row = rows.get(pack.get("alias")) if pack.get("registered") else None
                    if row is None:
                        pack["serve"] = None
                        continue
                    state = (row.get("status") or {}).get("value")
                    pack["serve"] = {"loaded": state == "loaded", "loading": state == "loading",
                                     "asleep": row.get("asleep") is True}
            return out

        def _catalog(self) -> None:
            """The models page: every model the docs list, with the local packs found for it."""
            self._json(200, self._catalog_body())

        def _downloads(self) -> None:
            """GET /api/model-catalog/downloads: the pack downloads' state, polled once a second while one runs."""
            from serve.pack_download import manager_for
            self._json(200, {"downloads": manager_for(shared).snapshot()})

        def _catalog_dir(self, req) -> None:
            """POST /api/model-catalog/dir {"dir": path|null}: show or change the folder packs are found in."""
            from serve import model_catalog
            value = req.get("dir")
            if value is None or (isinstance(value, str) and not value.strip()):
                model_catalog.clear_dir(shared)
            else:
                model_catalog.save_dir(shared, model_catalog.checked_dir(value))
            out = self._catalog_body()
            self._json(200, {**out, "found": model_catalog.pack_count(out["dir"])})

        def _model_param(self, req) -> str:
            """The model id a download route acts on."""
            model_id = req.get("model")
            if not isinstance(model_id, str) or not model_id.strip():
                raise ValueError("model: a model id")
            return model_id.strip()

        def _catalog_download(self, req) -> None:
            """POST /api/model-catalog/download {"model": id}: find the model's pack on Hugging Face and stream it here."""
            from serve import model_catalog
            from serve.pack_download import DownloadError, manager_for, repo_path
            model_id = self._model_param(req)
            entries = getattr(shared, "config_entries", None) or []
            base = getattr(shared, "config_dir", "") or None
            model_dir = getattr(shared, "model_dir", None)
            row = next((m for m in model_catalog.catalog(entries, base, model_dir=model_dir)["models"]
                        if m.get("id") == model_id), None)
            if row is None:
                return self._json(404, {"error": {"message": f"unknown model {model_id}"}})
            if not row.get("pack"):
                return self._json(400, {"error": {"message": f"{model_id} has no published pack"}})
            if row.get("downloaded"):
                return self._json(409, {"error": {"message": f"{model_id} already has a pack here"}})
            repo = repo_path(row["pack"])
            if repo is None:
                return self._json(400, {"error": {"message": f"no Hugging Face repository in {row['pack']}"}})
            try:
                started = manager_for(shared).start(model_id, repo, model_catalog.pack_dir(entries, base, model_dir))
            except DownloadError as e:
                return self._json(e.status, {"error": {"message": str(e)}})
            self._json(202, started)

        def _catalog_pause(self, req) -> None:
            """POST /api/model-catalog/download/pause {"model": id}: stop reading and keep the .part for a resume."""
            from serve.pack_download import manager_for
            model_id = self._model_param(req)
            if not manager_for(shared).pause(model_id):
                return self._json(409, {"error": {"message": f"no download for {model_id} is running"}})
            self._json(202, {"status": "pausing", "model": model_id})

        def _catalog_resume(self, req) -> None:
            """POST /api/model-catalog/download/resume {"model": id}: continue a paused download from its .part file."""
            from serve.pack_download import DownloadError, manager_for
            model_id = self._model_param(req)
            try:
                resumed = manager_for(shared).resume(model_id)
            except DownloadError as e:
                return self._json(e.status, {"error": {"message": str(e)}})
            if not resumed:
                return self._json(409, {"error": {"message": f"no paused download for {model_id}"}})
            self._json(202, {"status": "resuming", "model": model_id})

        def _catalog_cancel(self, req) -> None:
            """POST /api/model-catalog/download/cancel {"model": id}: stop that download and drop its .part file."""
            from serve.pack_download import manager_for
            model_id = self._model_param(req)
            if not manager_for(shared).cancel(model_id):
                return self._json(409, {"error": {"message": f"no download for {model_id} is running"}})
            self._json(202, {"status": "cancelling", "model": model_id})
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

    return PageRoutes
