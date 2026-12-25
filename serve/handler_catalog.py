"""The model catalog's request routes: the models page's list, the pack folder and the pack downloads.

The route table the handler's own-page checks read, and the mixin over make_handler's router and shared that answers
the routes. handler_pages mixes it into page_routes.
"""
from __future__ import annotations

from serve.security import may_save

CATALOG_ROUTES = {
    "/api/model-catalog/download": "a pack can be downloaded",
    "/api/model-catalog/download/pause": "a download can be paused",
    "/api/model-catalog/download/resume": "a paused download can be resumed",
    "/api/model-catalog/download/cancel": "a download can be cancelled",
    "/api/model-catalog/dir": "the model folder can be changed",
}


def catalog_routes(router, shared):
    """The mixin over make_handler's router and shared for the model catalog's routes."""
    class CatalogRoutes:
        """The Handler methods behind the models page: the catalog list, the pack folder and the downloads."""

        def _catalog_get(self, path: str) -> None:
            """GET routes of the console's own pages: the model catalog's two listings."""
            if not self._authorized():
                return
            if path == "/api/model-catalog/downloads":
                self._downloads()
            else:
                self._catalog()

        def _catalog_body(self) -> dict:
            """The models page's catalog: every model the docs list, the packs found for it, and — for a pack the
            config names — whether the server has it loaded. The config's alias is the model's runtime name."""
            from serve.model_catalog import catalog
            out = catalog(getattr(shared, "config_entries", None) or [],
                          getattr(shared, "config_dir", "") or None,
                          model_dir=getattr(shared, "model_dir", None))
            rows = {row.get("id"): row for row in router.models() if isinstance(row, dict)}

            def attach_serve(pack: dict) -> None:
                row = rows.get(pack.get("alias")) if pack.get("registered") else None
                if row is None:
                    pack["serve"] = None
                    return
                state = (row.get("status") or {}).get("value")
                pack["serve"] = {"loaded": state == "loaded", "loading": state == "loading",
                                 "asleep": row.get("asleep") is True}

            for model in out["models"]:
                for pack in model.get("packs") or []:
                    attach_serve(pack)
            for pack in out.get("local") or []:
                attach_serve(pack)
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
            from serve.pack_download import manager_for
            busy = manager_for(shared).busy()
            if busy:
                return self._json(409, {"error": {"message": "the model folder cannot change while a pack download is "
                                                             f"running or paused ({', '.join(busy)}): finish or cancel it first"}})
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

        def _catalog_post(self, path: str, req: dict) -> bool:
            """The models page's POST routes; False when no such route exists. Every one of them writes to disk, so
            they take the config's saving policy: the page's own Origin, and — without an API key — a browser on the
            server's own machine or its private network."""
            routes = {"/api/model-catalog/download": self._catalog_download, "/api/model-catalog/dir": self._catalog_dir,
                      "/api/model-catalog/download/cancel": self._catalog_cancel,
                      "/api/model-catalog/download/pause": self._catalog_pause,
                      "/api/model-catalog/download/resume": self._catalog_resume}
            action = routes.get(path)
            if action is None:
                return False
            if not may_save(self.client_address, self.headers, shared.api_key, shared.host_names):
                return self._json(403, {"error": {"message": "the model folder and its downloads can be changed only "
                                                             "from the server's own page, and without an API key only "
                                                             "from a browser on the server's own machine or its "
                                                             "private network"}})
            action(req)
            return True

    return CatalogRoutes
