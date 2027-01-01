"""The model catalog's request routes: the models page's list, the pack folder and the pack downloads.

The route table the handler's own-page checks read, and the mixin over make_handler's router and shared that answers
the routes. handler_pages mixes it into page_routes.
"""
from __future__ import annotations

import contextlib
import copy
import os
from pathlib import Path

from serve.adapted import base_of
from serve.config_edit import served_matches
from serve.security import may_save

CATALOG_ROUTES = {
    "/api/model-catalog/download": "a pack can be downloaded",
    "/api/model-catalog/download/pause": "a download can be paused",
    "/api/model-catalog/download/resume": "a paused download can be resumed",
    "/api/model-catalog/download/cancel": "a download can be cancelled",
    "/api/model-catalog/config": "a pack on disk can be added to the config file",
    "/api/model-catalog/delete": "a pack on disk can be deleted",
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

        def _leftover_dirs(self) -> list:
            """Folders holding a pack a failed deletion left with no config entry: scanned beside the configured
            folders, so the pack stays listed and a retry can address it."""
            dirs = list(getattr(shared, "pack_leftovers", None) or ())   # snapshot: a delete may add or drop a folder
            return [Path(d) for d in dirs]

        def _leftover(self, folder: Path, keep: bool) -> None:
            """Remember (or forget) a failed deletion's folder in the page's settings, so the pack stays listed and a
            retry can address it, also after a restart."""
            from serve import model_catalog
            dirs = getattr(shared, "pack_leftovers", None)
            if dirs is None:
                dirs = set()
                shared.pack_leftovers = dirs
            key, changed = str(folder), False
            if keep and key not in dirs:
                dirs.add(key)
                changed = True
            elif not keep and key in dirs and not model_catalog.pack_count(folder):
                dirs.discard(key)
                changed = True
            if changed:
                model_catalog.save_leftovers(shared, dirs)

        def _catalog_body(self) -> dict:
            """The models page's catalog: every model the docs list, the packs found for it, and — for a pack the
            config names — whether the server has it loaded. The config's alias is the model's runtime name."""
            from serve.model_catalog import catalog
            out = catalog(self._named_entries(getattr(shared, "config_entries", None) or []),
                          getattr(shared, "config_dir", "") or None,
                          model_dir=getattr(shared, "model_dir", None), extra=self._leftover_dirs())
            rows = {row.get("id"): row for row in router.models() if isinstance(row, dict)}
            deleted = router.deleted_names()

            def attach_serve(pack: dict) -> None:
                alias = pack.get("alias")
                if not pack.get("registered") or not alias:
                    pack["serve"] = None
                    return
                # a service answers to the model id and to the pack's file name: an unaliased entry's catalog alias is
                # the file name, while the runtime row is keyed by the id the pack names itself
                svc = router.service_for(alias)
                name = svc.model if svc is not None else alias
                row = rows.get(name)
                if row is None or name in deleted:
                    # a deleted model stays registered but shut until the next start: not one the server can load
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
            from serve.pack_download import lock_for, manager_for
            manager = manager_for(shared)
            value = req.get("dir")
            with lock_for(shared):         # a download's start holds the same lock: one sees the other's decision
                busy = manager.busy()
                if busy:
                    return self._json(409, {"error": {"message": "the model folder cannot change while a pack "
                                                                 "download is running or paused "
                                                                 f"({', '.join(busy)}): finish or cancel it first"}})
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
            from serve.pack_download import DownloadError, lock_for, manager_for, repo_path
            model_id = self._model_param(req)
            entries = self._named_entries(getattr(shared, "config_entries", None) or [])
            base = getattr(shared, "config_dir", "") or None
            model_dir = getattr(shared, "model_dir", None)
            row = next((m for m in model_catalog.catalog(entries, base, model_dir=model_dir,
                                                          extra=self._leftover_dirs())["models"]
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
            manager = manager_for(shared)
            try:
                # the folder is read and the download reserved together under the lock; the pack lookup that follows
                # does not hold it, so the other download routes answer while it runs
                started = manager.start(model_id, repo, lambda: model_catalog.pack_dir(
                    entries, base, getattr(shared, "model_dir", None)), lock_for(shared))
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

        def _pack_param(self, req) -> Path:
            """The pack file an add-to-config or delete route acts on, from the row's `path`: an absolute .basalt file
            path, so a row reaches the very file it drew — of two folders holding a pack of the same name, its own —
            and a file the page never listed (the config beside the packs, a note) is out of reach."""
            value = req.get("path")
            path = Path(value.strip()) if isinstance(value, str) and value.strip() else None
            if path is None or not path.is_absolute() or not path.name.endswith(".basalt"):
                raise ValueError("path: a pack's file path")
            return path

        def _named_entries(self, entries) -> list:
            """The config's model entries for the pack guards: the file on disk where the server has one, so an edit the
            console saved since the start counts too."""
            from serve.config import read_config
            editor = getattr(shared, "config_editor", None)
            if editor is not None and editor.path:
                try:
                    return read_config(editor.path)["models"]
                except (OSError, ValueError):
                    pass
            return entries or []

        def _catalog_config(self, req) -> None:
            """POST /api/model-catalog/config {"path": ABS}: add the pack on disk to the --config file as a model entry,
            aliased by its file name's stem. The file is read at start only, so the next start loads the pack: the page
            shows it configured from now on."""
            from serve import model_catalog
            from serve.config import read_config
            from serve.config_edit import NEW, Conflict
            pack = self._pack_param(req)
            editor = getattr(shared, "config_editor", None)
            if editor is None:
                return self._json(409, {"error": {"message": "this server's settings are not known"}})
            entries = self._named_entries(getattr(shared, "config_entries", None) or [])
            base = getattr(shared, "config_dir", "") or None
            path = model_catalog.pack_file(entries, base, getattr(shared, "model_dir", None), pack,
                                           extra=self._leftover_dirs())
            if path is None:
                return self._json(404, {"error": {"message": f"no pack {pack.name} is in the folders this page scans"}})
            if model_catalog.names_pack(self._named_entries(entries), base, path):
                return self._json(409, {"error": {"message": f"the config names {pack.name} already"}})
            if router.registering:
                return self._json(503, {"error": {"message": "the server is still starting: try again in a moment"}})
            changes = {"model": str(path), "alias": path.stem}
            try:
                proposal = editor.propose(NEW, changes, True)
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e)}})
            if "revision" not in proposal:
                return self._json(409, {"error": {"message": "the config file can't be written here: it is read-only"}})
            try:
                done = editor.save(NEW, changes, proposal["revision"])
            except Conflict as e:
                return self._json(409, {"error": {"message": str(e)}})
            except OSError as e:
                return self._json(500, {"error": {"message": f"the config file can't be written: {e.strerror or e}"}})
            try:
                shared.config_entries = copy.deepcopy(read_config(editor.path)["models"])
            except (OSError, ValueError):
                pass
            print(f"[server] {done['file']}: {pack.name} added to the config from the models page, the file before is "
                  f"{done['backup']} (used at the next start)", flush=True)
            self._json(200, self._catalog_body())

        def _unname_pack(self, path, entries, base):
            """Take every --config entry that names the pack out through the config editor in one save: None when
            none names it any more, else (status, message) of the refusal. The editor checks the whole removal
            before it writes, so a refused or failed save leaves the config file as it was."""
            from serve import model_catalog
            from serve.config_edit import Conflict
            editor = getattr(shared, "config_editor", None)
            hits = model_catalog.naming_entries(self._named_entries(entries), base, path)
            if not hits:
                return None
            if editor is None:
                return 409, "this server's settings are not known"
            if router.registering:
                return 503, "the server is still starting: try again in a moment"
            try:
                proposal = editor.propose_removal(hits, True)
            except ValueError as e:
                return 400, str(e)
            if "revision" not in proposal:
                return 409, "the config file can't be written here: it is read-only"
            try:
                editor.save_removal(hits, proposal["revision"])
            except Conflict as e:
                return 409, str(e)
            except OSError as e:
                return 500, f"the config file can't be written: {e.strerror or e}"

        def _hold_pack(self, path, entries, base):
            """Claim the router models the pack's file is registered under — the names the started models know it by,
            from the startup metadata — for the deletion: (claimed services, None) when none is loaded, loading or
            busy and none can start loading it while the claims are held, else ([], (409, message)). The live config's
            aliases are only a fallback when the startup metadata is unknown: a config entry retargeted to another
            pack keeps its alias, so the live entries would hold a running model serving a different file."""
            from serve import model_catalog
            editor = getattr(shared, "config_editor", None)
            if callable(getattr(editor, "served", None)):
                # the metadata records a pack's full startup path; only an entry without one (a bare name resolved
                # against the working directory) falls back to the file's own name — see config_edit.served_matches
                names = list(dict.fromkeys(entry[0] for entry in editor.served() or [] if served_matches(entry, path)))
            else:
                names = model_catalog.pack_aliases(self._named_entries(entries), base, path)
            why = {"loaded": "is loaded: unload it first", "loading": "is loading: try again in a moment",
                   "busy": "has a request running or queued: try again in a moment"}
            held: list = []
            for name in names:
                svc = router.service_for(name)
                if svc is None or base_of(svc) in held:
                    continue
                state, alias = router.hold_for_delete(svc)
                if state is not None:
                    for mine in held:
                        router.release_delete(mine)
                    return [], (409, f"{alias} {why[state]}")
                held.append(base_of(svc))
            return held, None

        def _catalog_delete(self, req) -> None:
            """POST /api/model-catalog/delete {"path": ABS}: delete a pack on disk, and the --config file's entries that
            name it (through the config editor, so its comments stay and the start's own checks run). A model the
            server holds is refused — hold_for_delete() claims every router model the pack is registered under, so
            none can be loaded or queued for while the file goes — and the editor proves the entries can go up front;
            the entries then leave while the pack's file is still there, so a config that drops one of two aliases
            still names existing files, and the files are unlinked last. A failed unlink leaves a pack with no entry
            whose folder is scanned as a leftover, so a retry deletes it; a completed deletion — and any failure after
            an entry or a part was removed — keeps the model shut in this process (finish_delete) until the next
            start, and only a deletion that changed nothing releases the claim for the model to be used again."""
            from serve import model_catalog
            from serve.config import read_config
            pack = self._pack_param(req)
            entries = self._named_entries(getattr(shared, "config_entries", None) or [])
            base = getattr(shared, "config_dir", "") or None
            path = model_catalog.pack_file(entries, base, getattr(shared, "model_dir", None), pack,
                                           extra=self._leftover_dirs())
            if path is None and model_catalog.naming_entries(entries, base, pack):
                path = pack                     # an earlier attempt's files are already gone: the entries' removal stays
            if path is None:
                return self._json(404, {"error": {"message": f"no pack {pack.name} is in the folders this page scans"}})
            held, refused = self._hold_pack(path, entries, base)
            if refused:
                status, message = refused
                return self._json(status, {"error": {"message": message}})
            done = False
            changed = False                   # something was removed: the model must stay shut, not freed
            editor = getattr(shared, "config_editor", None)
            answer = None                     # sent after the claims settle, so a reply never runs ahead of the router
            # one transaction: the entries leave and the files unlink while the config editor's lock is held, so a
            # save that lands in between cannot name the pack again while its file is still there to pass the checks
            with (editor.lock if editor is not None else contextlib.nullcontext()):
                try:
                    before = len(model_catalog.naming_entries(self._named_entries(entries), base, path))
                    had_entries = before > 0
                    refused = self._unname_pack(path, entries, base)
                    if len(model_catalog.naming_entries(self._named_entries(entries), base, path)) < before:
                        changed = True
                    if refused:
                        status, message = refused
                        answer = (status, {"error": {"message": message}})
                    else:
                        removed = 0
                        try:
                            # the later parts of a pack in parts go first and its root last, so a failed unlink leaves the
                            # root in place: the catalog still lists it and a retry finishes the job
                            for part in reversed(model_catalog.pack_files(path)):
                                part.unlink(missing_ok=True)
                                removed += 1
                        except OSError as e:
                            changed = changed or removed > 0
                            self._leftover(path.parent, True)       # its folder stays scanned, so a retry can address it
                            tail = " (its config entries are already removed)" if had_entries else ""
                            answer = (500, {"error": {"message": f"{pack.name} could not be deleted: "
                                                                         f"{e.strerror or e}{tail}"}})
                        else:
                            self._leftover(path.parent, False)
                            if editor is not None and editor.path:
                                try:
                                    shared.config_entries = copy.deepcopy(read_config(editor.path)["models"])
                                except (OSError, ValueError):
                                    pass
                            print(f"[server] {pack.name} deleted from the models page ({path.parent})", flush=True)
                            done = True
                            answer = (200, self._catalog_body())
                finally:
                    for svc in held:
                        if done or changed:
                            router.finish_delete(svc)       # its config entry is gone: shut until the next start
                        else:
                            router.release_delete(svc)
            if answer is not None:
                self._json(*answer)

        def _catalog_post(self, path: str, req: dict) -> bool:
            """The models page's POST routes; False when no such route exists. Every one of them writes to disk, so
            they take the config's saving policy: the page's own Origin, and — without an API key — a browser on the
            server's own machine or its private network."""
            routes = {"/api/model-catalog/download": self._catalog_download, "/api/model-catalog/dir": self._catalog_dir,
                      "/api/model-catalog/download/cancel": self._catalog_cancel,
                      "/api/model-catalog/download/pause": self._catalog_pause,
                      "/api/model-catalog/download/resume": self._catalog_resume,
                      "/api/model-catalog/config": self._catalog_config,
                      "/api/model-catalog/delete": self._catalog_delete}
            action = routes.get(path)
            if action is None:
                return False
            if not may_save(self.client_address, self.headers, shared.api_key, shared.host_names):
                return self._json(403, {"error": {"message": "the models page's folder, downloads and packs can be "
                                                             "changed only from the server's own page, and without an "
                                                             "API key only from a browser on the server's own machine "
                                                             "or its private network"}})
            action(req)
            return True

    return CatalogRoutes
