"""The start-up registration of the configured models: the server listens first, and each model's engine-based checks
run in the background, so the page and /v1/models are up at once.

A slot is one configured model: `starting` until its checks finish, then `ready` (its Service is on the router) or
`failed` (the reason is kept). A request for a model that is not registered yet waits for its slot, bounded."""
from __future__ import annotations

import hmac
import secrets
import threading
import time
from dataclasses import dataclass, field

from serve.engine.image_source import ImageSources
from serve.security import LOOPBACK_NAMES

REGISTER_WAIT_S = 60.0      # how long a request waits for its model's registration before a 503
RETRY_AFTER_S = 5           # the Retry-After of that 503
BOOTSTRAP_TTL_S = 600       # how long the --open page's one-time token lives
STARTING, READY, FAILED = "starting", "ready", "failed"


class Bootstrap:
    """The --open page's one-time exchange: the browser that the server opened gets a token in its address, and
    trades it once, from this machine, for the API key, so the lock screen never asks what the server already
    told the browser. Single-use and short-lived; a spent or expired token leaves the key form as it was."""

    def __init__(self):
        self.lock = threading.Lock()
        self.token = ""
        self.deadline = 0.0
        self.used = True

    def arm(self, token: str, ttl: float = BOOTSTRAP_TTL_S) -> None:
        with self.lock:
            self.token, self.used, self.deadline = token, False, time.monotonic() + ttl

    def arm_open(self, page: str) -> str:
        """Arm a fresh one-time token and join it to the page the browser is about to open."""
        self.arm(secrets.token_urlsafe(24))
        return page + "#bootstrap=" + self.token

    def take(self, token: str | None) -> bool:
        if not token:
            return False
        with self.lock:
            if not hmac.compare_digest(token.encode(), self.token.encode()) or self.used or \
                    time.monotonic() >= self.deadline:
                return False
            self.used = True
            return True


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
        self.bootstrap = Bootstrap()                  # the --open page's one-time token for the key
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.telemetry = None
        self.settings_view: dict = {}                 # the --config file and command line, secrets dropped, for /api/salty/config
        self.config_editor = None                     # the changes the console's Salty may propose to it (config_edit)
        self.config_text = None                       # the same file as text, for the console's config editor (config_text)
        self.build: dict | None = None                # the engine binary's {"version", "commit"} (--version); None: unknown


@dataclass
class Slot:
    model: str | None                           # the configured alias, else unknown until the pack is read
    file: str                                   # the model file's name, a request route too
    state: str = STARTING
    error: str | None = None
    svc: object | None = None
    names: list[str] = field(default_factory=list)
    max_context: int = 0
    adapted: list[str] = field(default_factory=list)    # the names of the adapter entries on this model
    views: list = field(default_factory=list)           # their services (serve/adapted.py), once this one is ready

    @property
    def name(self) -> str:
        """The id /v1/models lists. A file standing in for an unknown id is still only a file route."""
        return self.model or self.file


class Registry:
    def __init__(self, entries: list[tuple]):
        """`entries`: (alias or None, model file name[, configured max_context[, names of its adapter entries]]) of each configured
        model, in order."""
        self.slots = [Slot(e[0] or None, e[1], max_context=int(e[2]) if len(e) > 2 else 0, adapted=list(e[3]) if len(e) > 3 else [])
                      for e in entries]
        self.by_id: dict[str, Slot] = {}
        for slot in self.slots:
            for name in (slot.model, *slot.adapted):
                if name:
                    self.by_id.setdefault(name, slot)
        self.cv = threading.Condition()
        self.done = False                       # every slot has left `starting`
        self.fatal: str | None = None           # a failure of the whole start, not of one model: the server ends

    def check_name(self, index: int, model: str) -> None:
        """An id read from a pack must not claim another entry's configured alias."""
        slot = self.slots[index]
        if not slot.model and model in self.by_id:
            raise ValueError(f"{slot.file}: {model!r} names two entries: give this model its own alias")

    def listed(self) -> list[Slot]:
        """A placeholder filename is not a second row for an id already in the list."""
        with self.cv:
            return [s for s in self.slots if s.model or s.file not in self.by_id]

    def slot_for(self, name, *, ready_files=False) -> Slot | None:
        """An id always wins. A non-waiting lookup can use the first ready profile of a shared file."""
        if not isinstance(name, str):
            return None
        with self.cv:
            if name in self.by_id:
                return self.by_id[name]
            return next((s for s in self.slots if (not ready_files or s.state == READY)
                         and (name == s.file or name in s.names)), None)

    def service_for(self, name: str):
        slot = self.slot_for(name, ready_files=True)
        if slot is None or slot.state != READY:
            return None
        for view in slot.views:
            if view.model == name:
                return view
        return slot.svc

    def ready(self, index: int, svc, views=()) -> None:
        with self.cv:
            slot = self.slots[index]
            slot.views = list(views)
            slot.svc, slot.names, slot.model = svc, svc.served_names(), svc.model
            self.by_id.setdefault(svc.model, slot)
            slot.state = READY
            self.cv.notify_all()

    def failed(self, index: int, why: str) -> None:
        with self.cv:
            slot = self.slots[index]
            slot.error = why
            slot.state = FAILED                  # publish the reason before readers see a failed row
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
