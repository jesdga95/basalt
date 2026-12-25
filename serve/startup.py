"""The start-up registration of the configured models: the server listens first, and each model's engine-based checks
run in the background, so the page and /v1/models are up at once.

A slot is one configured model: `starting` until its checks finish, then `ready` (its Service is on the router) or
`failed` (the reason is kept). A request for a model that is not registered yet waits for its slot, bounded."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from serve.engine.image_source import ImageSources
from serve.security import LOOPBACK_NAMES

REGISTER_WAIT_S = 60.0      # how long a request waits for its model's registration before a 503
RETRY_AFTER_S = 5           # the Retry-After of that 503
STARTING, READY, FAILED = "starting", "ready", "failed"


class Shared:
    """What the router and the handler need before any model exists: the settings every model shares, from the parsed
    command line and config file (a Service holds the same names when the router has no registration to wait for)."""

    def __init__(self, logs):
        self.logs = logs
        self.api_key = ""
        self.image_sources = ImageSources()
        self.cors_origins: list[str] = []
        self.session_headers: tuple[str, ...] = ()
        self.max_payload = 256 << 20
        self.trusted_origins: list[str] = []
        self.allowed_hosts: list[str] = []
        self.health_loading_503 = False               # --health-loading 503: /health answers 503 while a model loads
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.telemetry = None
        self.settings_view: dict = {}                 # the --config file and command line, secrets dropped, for /api/salty/config
        self.config_editor = None                     # the changes the console's Salty may propose to it (config_edit)
        self.config_text = None                       # the same file as text, for the console's config editor (config_text)
        self.build: dict | None = None                # the engine binary's {"version", "commit"} (--version); None: unknown
        self.config_entries: list[dict] = []          # the --config file's "models", as written, for the models page
        self.config_dir: str = ""                     # the --config file's directory: the models page resolves packs against it
        self.pack_downloads = None                    # the models page's pack downloads (serve.pack_download.Manager)
        self.pack_downloads_lock = threading.Lock()   # guards first use of pack_downloads across handler threads
        self.model_dir = None                         # the folder the models page chose for packs (serve.model_catalog)
        self.settings_file: str = ""                  # the models page's settings file (tests point it elsewhere)


@dataclass
class Slot:
    name: str                                   # the id /v1/models lists: the alias, else the model file's name
    file: str                                   # the model file's name, a request route too
    state: str = STARTING
    error: str | None = None
    svc: object | None = None
    names: list[str] = field(default_factory=list)
    max_context: int = 0
    adapted: list[str] = field(default_factory=list)    # the names of the adapter entries on this model
    views: list = field(default_factory=list)           # their services (serve/adapted.py), once this one is ready

    def answers_to(self, name: str) -> bool:
        return name == self.name or name == self.file or name in self.names or name in self.adapted


class Registry:
    def __init__(self, entries: list[tuple]):
        """`entries`: (name, model file name[, configured max_context[, names of its adapter entries]]) of each configured
        model, in order."""
        self.slots = [Slot(e[0], e[1], max_context=int(e[2]) if len(e) > 2 else 0, adapted=list(e[3]) if len(e) > 3 else [])
                      for e in entries]
        self.cv = threading.Condition()
        self.done = False                       # every slot has left `starting`
        self.fatal: str | None = None           # a failure of the whole start, not of one model: the server ends

    def slot_for(self, name) -> Slot | None:
        if isinstance(name, str):
            for slot in self.slots:
                if slot.answers_to(name):
                    return slot
        return None

    def ready(self, index: int, svc, views=()) -> None:
        with self.cv:
            slot = self.slots[index]
            slot.views = list(views)
            slot.state, slot.svc, slot.names, slot.name = READY, svc, svc.served_names(), svc.model
            self.cv.notify_all()

    def failed(self, index: int, why: str) -> None:
        with self.cv:
            self.slots[index].state, self.slots[index].error = FAILED, why
            self.cv.notify_all()

    def finish(self) -> None:
        with self.cv:
            self.done = True
            self.cv.notify_all()

    def abort(self, why: str) -> None:
        with self.cv:
            self.fatal = why
            self.done = True
            self.cv.notify_all()

    def wait(self, name, timeout: float = REGISTER_WAIT_S) -> tuple[str, Slot | None]:
        """Wait for the slot that answers to `name` to leave `starting`; a name no slot has yet, or none, waits for them
        all (the real name of a model without an alias is known only once its file is read). (outcome, slot): `ready`,
        `failed` or `starting` (the wait ran out); `unknown` for a name that no slot has once all are done."""
        end = time.monotonic() + timeout
        with self.cv:
            while True:
                slot = self.slot_for(name)
                if slot is not None and slot.state != STARTING:
                    return slot.state, slot
                if self.done:
                    return ("unknown", None) if slot is None else (slot.state, slot)
                left = end - time.monotonic()
                if left <= 0:
                    return STARTING, slot
                self.cv.wait(left)

    def status(self) -> dict:
        """Where the registration stands, for /v1/status and the page."""
        with self.cv:
            checked = sum(s.state != STARTING for s in self.slots)
            return {"state": "ready" if self.done else "starting", "total": len(self.slots), "checked": checked,
                    "failed": [{"model": s.name, "error": s.error} for s in self.slots if s.state == FAILED]}

    def placeholder(self, slot: Slot, created: float) -> dict:
        """A model row of /v1/models for a slot with no Service: straight from the config, with its state. The
        model's own facts (its effort tiers, read from its file) wait for its registration."""
        status = {"value": FAILED, "error": slot.error} if slot.state == FAILED else {"value": STARTING}
        row = {"id": slot.name, "object": "model", "created": int(created), "owned_by": "basalt",
               "status": status, "meta": {"n_ctx": slot.max_context}}
        if slot.max_context:
            row["context_length"] = slot.max_context
        return row

    def adapted_rows(self, slot: Slot, created: float) -> list[dict]:
        """placeholder() for the adapter entries on that model."""
        return [{**self.placeholder(slot, created), "id": name, "parent": slot.name} for name in slot.adapted]
