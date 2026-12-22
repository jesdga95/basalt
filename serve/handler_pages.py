"""The server's own routes: /props, the control bodies, the console's pages, logs and events, model lookups."""
from __future__ import annotations

import os
from pathlib import Path

from urllib.parse import parse_qs, unquote, urlsplit

from serve.api.responses import error_body as responses_error_body
from serve.engine.errors import EngineDied, EngineStuck, GpuBusy
from serve.config_edit import Conflict
from serve.docs_api import INDEX as DOCS_INDEX, DocsError
from serve import manage, manage_config
from serve.service_core import LOG_FIRST_LINES, LOG_MAX_LINES
from serve.handler_body import BadBody
from serve.security import may_save, on_this_machine, own_page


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
            build = router.build()
            version = build["version"] if build else None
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
                self._drain_body()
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
                    self._drain_body()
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

        def _salty(self, path: str) -> None:
            """The read-only routes of the console chat's tools: the docs (search, read) and what the server was started with
            (the --config file and the command line, secrets dropped)."""
            q = parse_qs(urlsplit(self.path).query)
            one = lambda k: (q.get(k) or [None])[0]
            try:
                if path == "/api/docs/search":
                    return self._json(200, {"results": DOCS_INDEX.search(one("q") or "")})
                if path == "/api/docs/read":
                    return self._json(200, DOCS_INDEX.read(one("path") or "", one("section")))
            except DocsError as e:
                return self._json(e.status, {"error": {"message": e.message}})
            view = getattr(shared, "settings_view", None)
            if not view:
                return self._json(409, {"error": {"message": "this server's settings are not known"}})
            editor = getattr(shared, "config_editor", None)
            self._json(200, editor.view(view) if editor else view)

        def _salty_change(self, path: str, req: dict) -> None:
            """POST /api/salty/propose {target, changes or remove}: what a change to the config file would do, with nothing written.
            POST /api/salty/save, the same and `revision`, makes it. 409 when the file is another one by now, with the change proposed again against it."""
            editor = getattr(shared, "config_editor", None)
            if editor is None:
                return self._json(409, {"error": {"message": "this server's settings are not known"}})
            save = path == "/api/salty/save"
            if set(req) - {"target", "changes", "remove", *(["revision"] if save else [])}:
                raise ValueError('send {"target": BLOCK, "changes": {KEY: VALUE}}, or {"target": BLOCK, "remove": true}')
            target, changes, remove = req.get("target"), req.get("changes"), req.get("remove") or False
            if not isinstance(remove, bool):
                raise ValueError("remove: true or false")
            if not own_page(self.headers):
                return self._json(403, {"error": {"message": "the config can be changed only from the server's own page"}})
            local = may_save(self.client_address, self.headers, shared.api_key, shared.host_names)
            if not save:
                return self._json(200, editor.propose(target, changes, local, remove))
            if not local:
                return self._json(403, {"error": {"message": "without an API key the config can be changed only from a "
                                                             "browser on the server's own machine or its private network"}})
            if router.registering:                       # the start still reads the file for its models
                return self._json(503, {"error": {"message": "the server is still starting: save again in a moment"}})
            try:
                done = editor.save(target, changes, req.get("revision"), remove)
            except Conflict as e:
                try:
                    again = {"proposal": editor.propose(target, changes, local, remove)}
                except ValueError:                       # the change no longer fits the file
                    again = {}
                return self._json(409, {"error": {"message": str(e)}, **again})
            except OSError as e:
                return self._json(500, {"error": {"message": f"the config file can't be written: {e.strerror or e}"}})
            keys = ", ".join(c["key"] for c in done["changes"])
            print(f"[server] {done['file']}: {keys} changed from the console, the file before is {done['backup']} "
                  "(used at the next start)", flush=True)
            self._json(200, done)

        def _config_text(self, what: str, req: dict) -> None:
            """The console's config editor, all POSTs of the server's own page: read {revision?} gives the file as text; check {text}
            its problems by line, or {target, changes or remove} the text a change of Salty's makes; merge {base, text, picks?} an
            edit put on the file as it is now, or with one of Salty's changes too; save {text, revision} writes it, 409 when the file is another one by now."""
            editor = getattr(shared, "config_text", None)
            if editor is None:
                return self._json(409, {"error": {"message": "this server's settings are not known"}})
            if not own_page(self.headers):
                return self._json(403, {"error": {"message": "the config is shown only to the server's own page"}})
            here = on_this_machine(self.client_address, self.headers)
            local = may_save(self.client_address, self.headers, shared.api_key, shared.host_names)
            if what == "read":
                return self._json(200, editor.read(req.get("revision"), local))
            if what == "check" and "target" in req:
                return self._json(200, editor.preview(req["target"], req.get("changes"), req.get("remove") is True, local))
            if what == "check":
                return self._json(200, editor.check(req.get("text"), local, here))
            if what == "merge":
                change = (req["target"], req.get("changes"), req.get("remove") is True) if "target" in req else None
                return self._json(200, editor.merge(req.get("base"), req.get("text"), req.get("picks"), local, change))
            if not local:
                return self._json(403, {"error": {"message": "without an API key the config can be changed only from a "
                                                             "browser on the server's own machine or its private network"}})
            if router.registering:                       # the start still reads the file for its models
                return self._json(503, {"error": {"message": "the server is still starting: save again in a moment"}})
            try:
                done = editor.save(req.get("text"), req.get("revision"), here)
            except Conflict as e:
                return self._json(409, {"error": {"message": str(e)}})
            except OSError as e:
                return self._json(500, {"error": {"message": f"the config file can't be written: {e.strerror or e}"}})
            print(f"[server] {done['file']}: edited in the console, the file before is {done['backup']} (used at the next start)",
                  flush=True)
            self._json(200, done)

        def _manage_get(self, path: str) -> None:
            """The Manage page's reads: the pack catalog, the download job's snapshot and the config as it stands."""
            m = getattr(shared, "manage", None)
            if m is None:
                return self._json(409, {"error": {"message": "the Manage page is not available on this server"}})
            try:
                if path == "/api/manage/catalog":
                    return self._json(200, m.catalog.rows())
                if path == "/api/manage/pull/status":
                    m.puller.resume_interrupted()              # a download a restart cut in half picks up here
                    return self._json(200, {"job": m.puller.snapshot()})
                if path == "/api/manage/config":
                    return self._json(200, {**manage_config.view(m.config_path),
                                            "models_dir": str(m.models_dir),
                                            "options": m.option_catalog(),
                                            "restart": "every setting here applies when the server restarts"})
                if path == "/api/manage/probe":
                    q = parse_qs(urlsplit(self.path).query)
                    alias = (q.get("alias") or [None])[0]
                    if not alias:
                        return self._json(400, {"error": {"message": "alias: the model to ask the engine about"}})
                    return self._json(200, m.capabilities(alias) or {"none": True})
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e)}})

        def _manage_post(self, path: str, req: dict) -> None:
            """The Manage page's writes: start or cancel a download, register a pack, save a settings edit. Each one
            is validated the way the server itself would read it; a refusal names what the server would say at start."""
            m = getattr(shared, "manage", None)
            if m is None:
                return self._json(409, {"error": {"message": "the Manage page is not available on this server"}})
            try:
                if path == "/api/manage/pull":
                    return self._json(200, m.puller.start(req.get("repo"), req.get("files")))
                if path == "/api/manage/pull/cancel":
                    return self._json(200, {"status": "cancelled" if m.puller.cancel() else "idle"})
                if path == "/api/manage/register":
                    return self._json(200, manage_config.register(
                        m.config_path, req.get("file"), str(m.models_dir), req.get("alias"), req.get("settings"),
                        m.engine_bin))
                if path == "/api/manage/config":
                    return self._json(200, manage_config.save(m.config_path, req.get("config"), m.engine_bin))
                if path == "/api/manage/delete":
                    name = str(req.get("file") or "")
                    if req.get("unregister"):                    # the config entry goes, the pack stays on disk
                        alias = str(req.get("alias") or "")
                        if not alias:
                            return self._json(400, {"error": {"message": "alias: the model to unregister"}})
                        if not req.get("confirm"):
                            return self._json(200, {"alias": alias, "unregister": True, "files": []})
                        return self._json(200, manage_config.remove_entry(m.config_path, alias, m.engine_bin))
                    if not req.get("confirm"):
                        return self._json(200, m.delete_plan(name))
                    stem = manage.pack_stem(name)
                    parked = () if router.cache is None else router.cache.keys()
                    for s in router.services:
                        eng = getattr(s, "engine", None)
                        model_path = getattr(eng, "model_path", None)
                        if not model_path or manage.pack_stem(Path(model_path).name) != stem:
                            continue
                        alive = getattr(eng, "alive", None)
                        if (alive and alive()) or getattr(eng, "asleep", False) is True \
                                or s in parked or router.primary.get(s, s) in parked:
                            why = "loaded" if alive and alive() else "asleep or parked"
                            return self._json(409, {"error": {"message":
                                f"{s.model} is {why}; unload it first, then delete"}})
                    return self._json(200, m.delete_pack(name))
                if path == "/api/manage/restart":
                    if os.name == "nt":
                        return self._json(409, {"error": {"message":
                            "a restart in place needs exec, which Windows does not have; restart the service instead"}})
                    if not getattr(m, "restart_argv", None):
                        return self._json(409, {"error": {"message":
                            "this server cannot restart itself: it was not started as python -m serve.server"}})
                    if any(router.in_flight.values()) or any(s.loading for s in router.services):
                        return self._json(409, {"error": {"message":
                            "a request is running or a model is loading; try again when it is done"}})
                    manage.restart(m.restart_argv, router)
                    return self._json(200, {"status": "restarting"})
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e)}})

        def _unsupported(self, family: str) -> None:
            """The 501 for an OpenAI family this server does not implement, naming what it does serve."""
            self._json(501, {"error": {"type": "unsupported", "param": None, "code": "unsupported_endpoint",
                                       "message": f"{family} is not implemented: this server serves "
                                                  "/v1/chat/completions, /v1/completions, /v1/responses "
                                                  "and /v1/messages"}})

    return PageRoutes
