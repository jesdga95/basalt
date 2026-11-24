"""GET /models/sse: llama-server's model status feed, read from the router's model list every half second.

Each record is one model's status_change: loading (with the weights' load percent when known), loaded, sleeping,
unloaded or failed. A feed gets changes only, from when it opened. Polling the list sees every way a status changes (a load, a swap, an unload by request or when idle,
a sleep, a crash) without the services or the engines reporting anything. A model still being checked at startup is
listed as unloaded, and failed if its checks fail.
"""
from __future__ import annotations

import json
import queue
import threading

from serve.startup import STARTING

POLL_S = 0.5                    # how often the model list is read while a feed is open
KEEP_ALIVE_S = 15.0             # the longest a feed stays silent: an SSE comment then, which also finds a closed client
STAGES = ["text_model"]         # llama-server's load stage names; a basalt model loads in one


def record(model: str, status: str, percent=None) -> bytes:
    """One status_change in llama-server's form; the progress only while loading weights with a known percent."""
    data: dict = {"status": status}
    if status == "loading" and isinstance(percent, (int, float)) and not isinstance(percent, bool):
        data["progress"] = {"stages": STAGES, "current": STAGES[0], "value": round(min(max(percent, 0), 100) / 100, 4)}
    body = {"model": model, "event": "status_change", "data": data}
    return b"data: " + json.dumps(body, ensure_ascii=False).encode() + b"\n\n"


class ModelFeed:
    """The open feeds' queues and one poller thread, which runs while a feed is open."""

    def __init__(self, router):
        self.router = router
        self.lock = threading.Lock()
        self.subscribers: list[queue.Queue] = []
        self.last: dict[str, tuple] = {}            # model -> (status, percent) at the last poll
        self.poller: threading.Thread | None = None
        self.closed = threading.Event()

    def state(self) -> dict[str, tuple]:
        """Every configured model's (status, percent): /v1/models' status, with sleeping for a loaded model that is
        asleep, and unloaded for one whose checks are still running (llama-server has no such status, and the model
        cannot be loaded yet)."""
        out = {}
        for svc, row in self.router.rows():
            status = row["status"]["value"]
            if status == STARTING:
                status = "unloaded"
            elif status == "loaded" and row.get("asleep"):
                status = "sleeping"
            load = svc.load_progress() if status == "loading" and svc is not None else None
            out[row["id"]] = (status, (load or {}).get("percent"))
        return out

    def subscribe(self) -> queue.Queue:
        """A new feed's queue. It gets the changes from now on and no snapshot, as llama-server's router: a client
        reads the current statuses from GET /models, and pi takes an `unloaded` record for the model it is loading as
        that load's failure, so a snapshot sent while the load is not yet queued would fail it."""
        q: queue.Queue = queue.Queue()
        with self.lock:
            if self.closed.is_set():
                q.put(None)
                return q
            if not self.subscribers:
                self.last = self.state()
            self.subscribers.append(q)
            if self.poller is None:
                self.poller = threading.Thread(target=self._poll, daemon=True, name="model-feed")
                self.poller.start()
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def repeat(self, model: str) -> None:
        """Send `model`'s current status to every feed: a load or unload that changed nothing still answers the client
        that asked, whose view was out of date."""
        with self.lock:
            status, percent = self.state().get(model, (None, None))
            if status is not None:
                self._send(record(model, status, percent))

    def stream(self, start, write) -> None:
        """Serve one feed: subscribe, then `start()` (the response's headers), then `write(bytes)` each record until the
        client leaves (an OSError) or the server stops. Subscribing first means a client that has the headers misses
        no change."""
        q = self.subscribe()
        try:
            start()
            while True:
                try:
                    item = q.get(timeout=KEEP_ALIVE_S)
                except queue.Empty:
                    item = b": keep-alive\n\n"
                if item is None:
                    return
                write(item)
        except OSError:
            return
        finally:
            self.unsubscribe(q)

    def close(self) -> None:
        """The server is stopping: every feed ends."""
        with self.lock:
            self.closed.set()
            for q in self.subscribers:
                q.put(None)
            self.subscribers.clear()

    def _send(self, data: bytes) -> None:
        """Caller holds the lock."""
        for q in self.subscribers:
            q.put(data)

    def _poll(self) -> None:
        while not self.closed.wait(POLL_S):
            with self.lock:
                if not self.subscribers:
                    self.poller = None
                    return
                now = self.state()
                for model, (status, percent) in now.items():
                    # a model first seen is taken as unloaded: one whose checks just passed, or whose name became the
                    # one its file gives, sends nothing until it changes; an unloaded record would fail a load pi waits on
                    was = self.last.get(model, ("unloaded", None))
                    if was[0] != status or (status == "loading" and was[1] != percent):
                        self._send(record(model, status, percent))
                self.last = now
        with self.lock:
            self.poller = None
