"""Router: one model loaded at a time, with one or more Services for that model.

A swap ends one model’s engine processes and starts the next model’s. A request holds a turn from before its model is used until its reply
ends. Turns follow one rule, so mixed traffic cannot starve or thrash:
  * A request for the loaded model goes at once while nothing waits. Once a request for another model waits, later
    arrivals queue behind it, whatever their model.
  * The queue's head decides the next model. Its swap starts when every running request has finished.
  * A loaded model takes all the requests queued for it at that moment, in one batch.
  * A failed load fails that batch with the load's error and the queue moves on; the next request for it tries again.

With a model cache (`model-cache-mib`) a model swapped away from is not ended but put to sleep, its state kept in RAM
(`park`), and waking it for its next turn takes the place of a load. The cache's budget, the least recently used going
first, and the RAM floor decide what stays parked; whatever cannot stay is ended and the console says so.
"""
from __future__ import annotations

import collections
import hashlib
import threading
import time

from serve.engine.errors import EngineDied, EngineStartError, EngineStuck, GpuBusy, ModelUnavailable, ServerStarting
from serve.live import LiveRequests
from serve.model_feed import ModelFeed
from serve.parking import ModelCache
from serve.service import Outcome, available_ram_mib
from serve.startup import FAILED, READY, REGISTER_WAIT_S, STARTING

WAITING, GRANTED, FAILED, LEFT = "waiting", "granted", "failed", "left"
PARK_BUSY_WAIT_S = 3.0      # a model's last request may still be closing its books when its turn ends
GUARD_BEAT_S = 2.0          # how often the RAM floor is checked while models are parked


POOL_SESSION_LIMIT = 1024
POOL_PREFIX_LIMIT = 16
POOL_PREFIX_CHARS = 4096


def prefix_length(prompt: str, previous: str) -> int:
    """Find the shared prefix, ignoring short incidental matches."""
    if prompt == previous:
        return len(prompt)
    low, high = 32, min(len(prompt), len(previous))
    if high < low or not previous.startswith(prompt[:low]):
        return 0
    while low < high:
        middle = (low + high + 1) // 2
        if previous.startswith(prompt[:middle]):
            low = middle
        else:
            high = middle - 1
    return low


def gib(mib: int) -> str:
    return f"{mib / 1024:.1f} GiB"
# llama-server's fields on every /v1/models row: no model here can be deleted, and each comes from the configuration
PRESET_FIELDS = {"can_remove": False, "source": "preset"}



class Turn:
    """A request's place: waiting in the queue, then granted until it leaves. A preload holds nothing once granted."""
    __slots__ = ("svc", "state", "error", "holds", "at", "replica", "generation", "session", "prefix")

    def __init__(self, svc, holds: bool = True, *, generation: bool = False, session: bytes | None = None, prefix: str = ""):
        self.svc, self.holds, self.state, self.error, self.at = svc, holds, WAITING, None, time.time()
        self.replica, self.generation, self.session = svc, generation, session
        self.prefix = prefix[:POOL_PREFIX_CHARS]


def load_failure(name: str, e: Exception) -> Exception:
    """The error a waiting request gets for a failed load: the kind the API maps to its status, naming the model."""
    text = f"{name} did not load: {e}"
    if isinstance(e, EngineStartError):
        return EngineStartError(text, e.log)
    return (type(e) if isinstance(e, (GpuBusy, EngineStuck)) else EngineDied)(text)


class Router:
    def __init__(self, services: list, cache_mib: int = 0, ram_floor_mib: int = 0, shared=None, registry=None, *, pools=None):
        """`cache_mib` is the model cache's budget (0: off); `ram_floor_mib` the available RAM under which the least
        recently used parked model is ended. With a `registry` the services come later, one `add_service` each, while
        `shared` (the settings every model shares) is all the router has; without one the first service holds them."""
        self.services = list(services)
        self.pools = pools or {}
        self.engines = [r for s in self.services for r in self.replicas_for(s)]
        self.primary = {r: s for s, replicas in self.pools.items() for r in replicas}
        self.in_flight = collections.Counter()
        self.pool_sessions = collections.defaultdict(collections.OrderedDict)
        self.pool_prefixes = collections.defaultdict(lambda: collections.deque(maxlen=POOL_PREFIX_LIMIT))
        self.cache = ModelCache(cache_mib) if cache_mib else None
        self.ram_floor_mib = ram_floor_mib
        self.park_lock = threading.RLock()              # the cache's books and the engines it ends
        self.registry = registry                        # the models still to register, or None when all are here
        self.shared = shared if shared is not None else self.services[0]   # key, hosts, image sources, logs
        self._front = self.services[0] if self.services else None   # stands in for the model shown while none is loaded
        self.current = self._front if len(self.services) == 1 and not self.pools else None
        self.created = time.time()
        self.cv = threading.Condition()
        self.queue: collections.deque[Turn] = collections.deque()
        self.running = 0                                # granted requests that have not left
        self.swap = None                                # the swap under way: {"from", "to", "phase", "since"}
        self._unloading = None                          # active service being unloaded; holds new turns and swaps
        self._sleep_control = False                     # reject arrivals during an external ownership transition
        self.external_sleep = None                      # the service externally parked; no automatic turns until wake
        self.swaps = 0                                  # swaps done since start
        self.errors: dict[int, str] = {}                # id(service) -> its last load's failure, until one succeeds
        self.stopping = False
        self.worker = None
        self.live = LiveRequests()                      # the running requests, for answer now
        self.pending: set[int] = set()                  # id(service) of each background load not yet finished
        self.feed: ModelFeed | None = None              # GET /models/sse, made with its first subscriber

    def replicas_for(self, svc):
        return self.pools.get(svc, (svc,))

    def load(self, svc) -> None:
        for replica in self.replicas_for(svc):
            replica.load()

    @property
    def front(self):
        """The first model, shown while none is loaded; ServerStarting before one is registered."""
        if self._front is None:
            raise ServerStarting(self.starting_text())
        return self._front

    @property
    def multi(self) -> bool:
        return max(len(self.services), len(self.registry.slots) if self.registry else 0) > 1

    @property
    def registering(self) -> bool:
        return self.registry is not None and not self.registry.done

    def starting_text(self) -> str:
        status = self.registry.status() if self.registry else {"checked": 0, "total": 0}
        return f"the server is starting: {status['checked']} of {status['total']} models checked; try again shortly"

    def add_service(self, svc, index: int, replicas=()) -> None:
        """Register the model of slot `index`: from now on requests are served by it."""
        with self.cv:
            if replicas:
                self.pools[svc] = replicas
                self.primary.update((r, svc) for r in replicas)
            self.engines.extend(self.replicas_for(svc))
            self.services.append(svc)
            if self._front is None:
                self._front = svc
            if not self.multi and svc not in self.pools:
                self.current = svc
        self.registry.ready(index, svc)

    def set_cache(self, cache_mib: int, ram_floor_mib: int) -> None:
        """The model cache of a router whose models came after its start."""
        self.cache = ModelCache(cache_mib) if cache_mib else None
        self.ram_floor_mib = ram_floor_mib

    def await_model(self, name) -> None:
        """Hold a request for `name` until that model is registered, at most REGISTER_WAIT_S: ServerStarting (a 503
        with Retry-After) when it is not by then, ModelUnavailable when its checks failed."""
        if self.registry is None or (self.registry.done and self.registry.slot_for(name) is None):
            return
        outcome, slot = self.registry.wait(name, REGISTER_WAIT_S)
        if outcome == FAILED:
            raise ModelUnavailable(f"{slot.name} did not start: {slot.error}")
        if outcome == STARTING:
            raise ServerStarting(self.starting_text())

    def service_for(self, name) -> object | None:
        """The service answering to `name`: a listed name or a model file's name. A request that names no model goes to
        the only one configured; with several configured it names nothing and the request is the caller's 404."""
        if name is None:
            return None if self.multi else self.front
        if isinstance(name, str):
            for svc in self.services:
                if name in svc.served_names():
                    return svc
        return None

    def shown(self):
        """The status routes show a swap target, an externally held model, the current model, or the first."""
        with self.cv:
            target = self.swap["svc"] if self.swap else self.external_sleep or self.current
        return target or self.front

    def entry(self, svc) -> dict:
        """`svc`'s row in /v1/models and GET /models/sse: a pool shows loading or loaded from its replicas, a background
        load not yet started shows as loading, a failed load as failed."""
        model = svc.model_entry()
        if svc in self.pools and any(r.loading for r in self.pools[svc]):
            model["status"] = {"value": "loading"}
        elif svc in self.pools and any(r.loaded() for r in self.pools[svc]):
            model["status"] = {"value": "loaded"}
        value = model["status"]["value"]
        if value == "loaded":
            self.errors.pop(id(svc), None)              # a load that worked, in place or by a swap, ends the failure
        elif value == "unloaded" and id(svc) in self.pending:
            model["status"] = {"value": "loading"}
        elif value == "unloaded" and self.errors.get(id(svc)):
            # llama-server's `failed` flag too: pi reads a failed load from it, llama.cpp's chat app from the value
            model["status"] = {"value": "failed", "failed": True, "error": self.errors[id(svc)]}
        return {**model, **PRESET_FIELDS}

    def models(self) -> list[dict]:
        """What /v1/models lists: every configured model, loaded or not; while the server registers them, the ones
        not registered yet (or refused) come from the config alone."""
        return [row if svc is None else self._parked(svc, row) for svc, row in self.rows()]

    def rows(self) -> list[tuple[object | None, dict]]:
        """Every configured model's (service, status row), in order; the service is None for a model whose checks are
        still running or failed, and its row comes from the config. /v1/models and GET /models/sse both read this."""
        if self.registry is not None:
            return [(slot.svc, self.entry(slot.svc)) if slot.state == READY
                    else (None, {**self.registry.placeholder(slot, self.created), **PRESET_FIELDS})
                    for slot in list(self.registry.slots)]
        return [(svc, self.entry(svc)) for svc in self.services]

    def _parked(self, svc, model: dict) -> dict:
        if self.cache is not None:
            with self.park_lock:
                held = [self.cache.held_mib(r) for r in self.replicas_for(svc) if r in self.cache]
                model["parked_mib"] = sum(held) if held else None
        return model

    def starting_frame(self) -> dict:
        """What the page shows before any model is registered: the configured models and how far their checks are."""
        return {"live": {"state": "starting"}, "engine": {}, "history": {}, "requests": [], "slots": [],
                "models": self.models(), "swap": None, "startup": self.registry.status()}

    def model_feed(self) -> ModelFeed:
        """The status feed of GET /models/sse, one per server."""
        with self.cv:
            if self.feed is None:
                self.feed = ModelFeed(self)
            return self.feed

    def swap_status(self) -> dict | None:
        """The swap under way, for /metrics and /health."""
        with self.cv:
            s = self.swap
            if not s:
                return None
            return {"from": s["from"], "to": s["svc"].model, "phase": s["phase"],
                    "elapsed_s": round(time.time() - s["since"], 1), "waiting": len(self.queue)}

    def _slot_offsets(self, svc):
        offsets = {}
        start = 0
        for replica in self.replicas_for(svc):
            offsets[replica] = start
            start += self._replica_slots(replica)
        return offsets

    @staticmethod
    def _rows_at(rows, offset):
        return [{**row, "id": offset + row["id"]} for row in rows]

    def slot_rows(self, svc):
        if svc not in self.pools:
            return svc.slot_table()[0] if svc.loaded() else []
        return [row for replica, offset in self._slot_offsets(svc).items() if replica.loaded()
                for row in self._rows_at(replica.slot_table()[0], offset)]

    def metrics(self, svc, include_slots: bool = False, *, model_queue: bool = False) -> dict:
        """Include the router queue for the console or only this model's turns for its Prometheus series."""
        m = svc.metrics(include_slots=True) if include_slots else svc.metrics()
        if svc in self.pools:
            replicas = [m, *(r.metrics(include_slots=True) if include_slots else r.metrics() for r in self.pools[svc][1:])]
            live = [r["live"] for r in replicas]
            m = {**m, "live": dict(m["live"])}
            m["replicas"] = [{"gpu": r.gpu_index, "state": state["state"], "queued": state["queued"],
                              "tok_s": state["tok_s"], "load": state["load"]}
                             for r, state in zip(self.pools[svc], live)]
            states = ("generating", "reading", "loading", "idle", "asleep", "unloaded")
            lead = min(live, key=lambda r: states.index(r["state"]))
            m["live"].update(lead)
            m["live"]["slots"] = {key: sum(r["slots"][key] for r in live) for key in ("total", "active", "queue_depth")}
            # Engines number their own slots from zero. Keep that identity in shared history, and
            # give rows and request cards one set of display numbers across the pool.
            offsets = self._slot_offsets(svc)
            if include_slots:
                m["slots"] = [row for replica, snapshot in zip(self.pools[svc], replicas)
                              for row in self._rows_at(snapshot["slots"], offsets[replica])]
            gpu_offset = {r.gpu_index: offset for r, offset in offsets.items()}
            m["requests"] = [{**req, "slot": gpu_offset[req["gpu"]] + req["slot"]}
                             if req.get("gpu") in gpu_offset and req.get("slot") is not None else req
                             for req in m["requests"]]
            m["live"]["queued"] = sum(r["queued"] for r in live)
            m["live"]["queue"] = [q for r in live for q in r["queue"]]
            rates = [r["tok_s"] for r in live if r["tok_s"] is not None]
            m["live"]["tok_s"] = round(sum(rates), 1) if rates else None
        now = time.time()
        with self.cv:
            waiting = [{"api": None, "model": t.svc.model, "prompt_tokens": None, "waited_s": round(now - t.at, 1)}
                       for t in self.queue if t.holds and (not model_queue or t.svc is svc)]
        m["live"]["queued"] += len(waiting)
        m["live"]["queue"] = m["live"]["queue"] + waiting
        startup = {"startup": self.registry.status()} if self.registry is not None else {}
        return {**m, "models": self.models(), "swap": self.swap_status(), **startup}

    def prom_snapshot(self, svc) -> dict:
        """Prometheus snapshot for `svc`, summing engine-scoped counters across pooled replicas."""
        snap = svc.prom_snapshot()
        if svc not in self.pools:
            return snap
        snaps = [snap, *(r.prom_snapshot() for r in self.pools[svc][1:])]
        lookups = [s["expert_lookups"] for s in snaps if isinstance(s.get("expert_lookups"), dict)]
        if lookups:
            snap["expert_lookups"] = {k: sum(x.get(k, 0) for x in lookups) for k in ("vram", "peer", "ram", "ssd")}
        acc = [s["accept_pos"] for s in snaps if s.get("accept_pos")]
        if acc:
            n = max(len(x) for x in acc)
            snap["accept_pos"] = [
                (sum(x[j][0] for x in acc if j < len(x)), sum(x[j][1] for x in acc if j < len(x)))
                for j in range(n)
            ]
        ct = [s["conversation_totals"] for s in snaps if isinstance(s.get("conversation_totals"), dict)]
        if ct:
            snap["conversation_totals"] = {
                "restores": sum(x.get("restores", 0) for x in ct),
                "restored_tokens": sum(x.get("restored_tokens", 0) for x in ct),
                "restored_ms": sum(x.get("restored_ms", 0.0) for x in ct),
            }
        return snap

    def join(self, svc, *, generation: bool = False, session: str | None = None, prefix: str = "") -> Turn:
        """Take a turn for a model. Select the generation replica when the turn is granted."""
        key = hashlib.blake2b(session.encode("utf-8", "surrogatepass"), digest_size=16).digest() if (
            session and svc in self.pools) else None
        turn = Turn(svc, generation=generation, session=key, prefix=prefix)
        with self.cv:
            if self.stopping:
                turn.state, turn.error = FAILED, EngineDied("the server is stopping")
            elif self.external_sleep is not None or self._sleep_control:
                turn.state, turn.error = FAILED, GpuBusy("GPU control is held; POST /wake before using the model")
            elif self.current is svc and not self.swap and not self._unloading and not self.queue:
                self._grant(turn)
            else:
                self.queue.append(turn)
                self._start_worker()
                self.cv.notify_all()
        return turn

    def preload(self, svc) -> None:
        """Load `svc` through the queue, with no request behind it."""
        with self.cv:
            if self.external_sleep is not None or self._sleep_control:
                raise GpuBusy("GPU control is held; POST /wake before loading a model")
            self.queue.append(Turn(svc, holds=False))
            self._start_worker()
            self.cv.notify_all()

    def load_soon(self, svc) -> None:
        """POST /models/load: load `svc` in the background the way a request would, taking a turn and then loading, so
        a swap waits for the running requests and no other swap ends the model mid-load. A model current but unloaded
        loads in place; a loaded one is left as it is. A second call while the first is pending does nothing."""
        with self.cv:
            if self.stopping or id(svc) in self.pending:
                return
            self.pending.add(id(svc))
        threading.Thread(target=self._load_soon, args=(svc,), daemon=True, name="load").start()

    def _load_soon(self, svc) -> None:
        turn = self.join(svc)
        try:
            self.wait(turn, None)
            self.load(svc)
        except Exception as e:  # noqa: BLE001 - the failure is kept for the model's row; the server stays up
            # a failed swap recorded its own error; this is a load in place, the model being current
            if turn.state == GRANTED and not self.stopping:
                print(f"[server] error: {svc.model} did not load: {e}", flush=True)
                with self.cv:
                    self.errors[id(svc)] = str(e)
        finally:
            self.leave(turn)
            with self.cv:
                self.pending.discard(id(svc))

    def wait(self, turn: Turn, timeout: float | None) -> bool:
        """Whether `turn` is granted after up to `timeout` seconds; raises the load's error when it failed."""
        with self.cv:
            self.cv.wait_for(lambda: turn.state != WAITING, timeout)
            if turn.state == FAILED:
                raise turn.error
            return turn.state == GRANTED

    def leave(self, turn: Turn) -> None:
        """The request ended, or left while queued."""
        with self.cv:
            if turn.state == GRANTED and turn.holds:
                self.running -= 1
                if turn.generation and turn.svc in self.pools:
                    self.in_flight[turn.replica] -= 1
            elif turn.state == WAITING:
                self.queue.remove(turn)
            turn.state = LEFT
            self.cv.notify_all()

    def stop(self) -> None:
        """Shutdown: the waiting requests get an error and no swap starts."""
        with self.cv:
            self.stopping = True
            current = self.current
            for turn in self.queue:
                turn.state, turn.error = FAILED, EngineDied("the server is stopping")
            self.queue.clear()
            self.cv.notify_all()
            feed = self.feed
        if feed is not None:
            feed.close()
        for svc in self.engines:
            svc.stop()
        with self.cv:
            self.cv.wait_for(lambda: not self._sleep_control)
        for svc in self.engines:
            if svc.external_sleep:
                with svc.fifo:
                    if getattr(svc.engine, "asleep", False) is True:
                        svc.engine.discard()
        if self.cache is not None:                      # the loaded model ends first: a parked one gets its VRAM back to exit
            with self.park_lock:
                parked = self.cache.keys()
            for svc in list(self.replicas_for(current) if current else ()) + parked:
                close = getattr(svc.engine, "close", None)
                if close is not None:
                    close()
        self.stop_telemetry()

    def sleep_control(self, wake: bool = False) -> str:
        """An external owner takes or returns the GPU between turns; no swap or request may overlap."""
        with self.cv:
            if self.stopping or self.swap or self._unloading or self.running or self.queue:
                return Outcome("busy", "another model is swapping, unloading or serving a request")
            if (self.multi or self.pools) and self.external_sleep is None and self.current is None:
                return "not loaded"
            svc = self.external_sleep or self.current or self.front
            self._sleep_control = True
            self._unloading = svc
        try:
            replicas = self.replicas_for(svc)
            result = "not loaded"
            if wake:
                for replica in replicas:
                    result = replica.wake()
                    if result != "awake":
                        break
            else:
                results = []
                try:
                    for replica in replicas:
                        results.append(replica.sleep(external=True))
                        if results[-1] not in ("asleep", "not loaded"):
                            break
                    result = results[-1] if results[-1] not in ("asleep", "not loaded") else (
                        "asleep" if "asleep" in results else "not loaded")
                finally:
                    if svc in self.pools and result != "asleep":
                        for replica in replicas:
                            replica.external_sleep = False
            with self.cv:
                if result == "asleep":
                    self.external_sleep = svc
                elif result == "awake":
                    self.external_sleep = None
                    self.current = svc
            return result
        finally:
            with self.cv:
                if any(r.external_sleep for r in self.replicas_for(svc)):
                    self.external_sleep = svc
                self._sleep_control = False
                self._unloading = None
                self.cv.notify_all()

    def unload(self, svc, idle_for: float | None = None) -> str:
        """Unload `svc`: evict a parked model without waking it; else stop its engine and clear `current`."""
        primary = self.primary.get(svc, svc)
        if primary in self.pools:
            return self._unload_pool(primary, svc, idle_for)
        if not self.multi:
            return svc.unload(idle_for=idle_for)
        if not hasattr(svc.engine, "unload"):
            return "unsupported"
        claimed = False
        with self.cv:
            if self.swap is not None and (self.swap["svc"] is svc or self.current is svc):
                return "busy"
            if self._unloading or any(t.svc is svc for t in self.queue):
                return "busy"
            if self.current is svc:
                if self.running > 0:
                    return "busy"
                self._unloading = svc
                claimed = True
        if claimed:
            result = None
            try:
                result = svc.unload(idle_for=idle_for)
                return result
            finally:
                with self.cv:
                    if result in ("unloaded", "not loaded") and self.current is svc:
                        self.current = None
                    self._unloading = None
                    self.cv.notify_all()
        if self.cache is not None:
            with self.park_lock:
                self.prune()
                if svc in self.cache:
                    with self.cv:
                        if (self.swap is not None and self.swap["svc"] is svc) or any(t.svc is svc for t in self.queue):
                            return "busy"
                    if idle_for is not None and time.time() - (svc.last_request_at or svc.started_at) < idle_for:
                        return "busy"
                    self._evict(svc, "unloaded" if idle_for is None else f"idle {idle_for:.0f} s")
                    return "unloaded"
        with self.cv:
            if (self.swap is not None and self.swap["svc"] is svc) or any(t.svc is svc for t in self.queue):
                return "busy"
        return "not loaded"

    def _unload_pool(self, primary, svc, idle_for) -> str:
        replicas = (svc,) if idle_for is not None else self.pools[primary]
        with self.cv:
            if self.swap or self._unloading or (self.current is primary and self.running) or any(
                    t.svc is primary for t in self.queue):
                return "busy"
            if idle_for is not None and self.current is not primary:
                return "not loaded"
            self._unloading = primary
        results = []
        try:
            if self.cache is not None and idle_for is None:
                with self.park_lock:
                    self.prune()
                    for replica in replicas:
                        if replica in self.cache:
                            self._evict(replica, "unloaded")
                            results.append("unloaded")
            results.extend(replica.unload(idle_for=idle_for) for replica in replicas)
            if "busy" in results:
                return "busy"
            return "unloaded" if "unloaded" in results else "not loaded"
        finally:
            with self.cv:
                if idle_for is None and self.current is primary and all(not r.loaded() for r in replicas):
                    self.current = None
                self._unloading = None
                self.cv.notify_all()

    def vram(self, reserve_mib):
        """POST /v1/vram: the reserve is the machine's, so a model loaded later applies it too."""
        active = self.shown()
        replicas = self.replicas_for(active)
        for svc in self.engines:
            if svc not in replicas:
                svc.vram_reserve = reserve_mib
        result = active.vram(reserve_mib)
        if active in self.pools:
            return {**result, "replicas": [{"gpu": r.gpu_index, **(result if r is active else r.vram(reserve_mib))}
                                          for r in replicas]}
        return result

    def trace(self):
        """POST /v1/trace: the shown model's flight recorder dump."""
        return self.shown().trace()

    def start_telemetry(self) -> None:
        """One hardware sampler over the cards of every model; the speeds are the shown model's."""
        current = getattr(self.shared, "telemetry", None)
        if current is None or current.stopped():
            from serve.util.telemetry import Telemetry
            cards = list(dict.fromkeys(i for svc in self.engines for i in (getattr(svc, "gpu_indices", None) or [0])))
            sampler = Telemetry(extra=self.telemetry_extra, gpu_indices=cards)
            for svc in [*self.engines, self.shared]:
                svc.telemetry = sampler

    def telemetry_extra(self) -> dict:
        shown = self.shown()
        sample = shown.telemetry_extra()
        if shown in self.pools:
            sample["slot_tok_s"] = [*sample["slot_tok_s"],
                                    *(r["tok_s"] for replica in self.pools[shown][1:] for r in replica.slot_table()[0])]
        return sample

    def stop_telemetry(self) -> None:
        sampler = getattr(self.shared, "telemetry", None)
        if sampler is not None:
            sampler.stop()

    def _start_worker(self) -> None:
        if self.worker is None:
            self.worker = threading.Thread(target=self._run, daemon=True, name="router")
            self.worker.start()

    def _grant(self, turn: Turn) -> None:
        replicas = self.pools.get(turn.svc)
        if replicas and turn.generation:
            least = min(replicas, key=self.in_flight.__getitem__)
            preferred = None
            if turn.session:
                sessions = self.pool_sessions[turn.svc]
                preferred = sessions.get(turn.session)
            elif turn.prefix:
                def affinity(replica):
                    length = max((prefix_length(turn.prefix, p) for p in self.pool_prefixes[replica]), default=0)
                    return length, -self.in_flight[replica]

                best, candidate = max(((affinity(r), r) for r in replicas), key=lambda item: item[0])
                if best[0]:
                    preferred = candidate
            turn.replica = least
            if preferred is not None and self._affinity_takes(preferred, least):
                turn.replica = preferred
            if turn.session:
                sessions[turn.session] = turn.replica
                sessions.move_to_end(turn.session)
                if len(sessions) > POOL_SESSION_LIMIT:
                    sessions.popitem(last=False)
            elif turn.prefix:
                recent = self.pool_prefixes[turn.replica]
                if turn.prefix in recent:
                    recent.remove(turn.prefix)
                recent.append(turn.prefix)
            self.in_flight[turn.replica] += 1
        turn.state = GRANTED
        self.running += bool(turn.holds)

    def _affinity_takes(self, preferred, least) -> bool:
        """Whether the replica a session or a prompt head prefers takes the turn from the least loaded one. It does
        while it has a free slot; once it is full the turn goes to a sibling with room, and only when every replica
        is full does the queue on the warm cache keep the turn."""
        if self.in_flight[preferred] < self._replica_slots(preferred):
            return True
        return self.in_flight[least] >= self._replica_slots(least)

    def _replica_slots(self, replica) -> int:
        """The slots a replica generates at once, as its engine reports them; one until it says otherwise."""
        batch = getattr(getattr(replica, "engine", None), "batch", 0)
        return batch if isinstance(batch, int) and batch > 0 else 1

    def _grant_batch(self, svc) -> None:
        """Every queued request for `svc` goes now. Caller holds the lock."""
        for turn in [t for t in self.queue if t.svc is svc]:
            self.queue.remove(turn)
            self._grant(turn)
        self.cv.notify_all()

    def _fail_batch(self, svc, error: Exception) -> None:
        for turn in [t for t in self.queue if t.svc is svc]:
            self.queue.remove(turn)
            turn.state, turn.error = FAILED, error
        self.cv.notify_all()

    def _run(self) -> None:
        while True:
            with self.cv:
                while True:
                    if self.stopping:
                        return
                    head = self.queue[0].svc if self.queue else None
                    if head is not None and head is self.current and not self._unloading:
                        self._grant_batch(head)
                    elif head is not None and self.running == 0 and not self._unloading:
                        break
                    else:
                        self.cv.wait()
                self.swap = {"svc": head, "from": self.current.model if self.current else None,
                             "phase": "unloading" if self.current else "loading", "since": time.time()}
                old, waiting = self.current, len(self.queue)
            failure = self._swap(old, head, waiting)
            with self.cv:
                if failure is None:
                    self.current = head
                    self.swaps += 1
                    self.errors.pop(id(head), None)
                    self._grant_batch(head)
                else:
                    self.errors[id(head)] = str(failure)
                    self._fail_batch(head, load_failure(head.model, failure))
                self.swap = None
                self.cv.notify_all()

    def _swap(self, old, new, waiting: int) -> Exception | None:
        """End `old` (park it, with a cache), start `new` (wake it, when parked); the failure, or None."""
        t = time.time()
        replicas = self.replicas_for(new)
        parked = {}
        if self.cache is not None:
            with self.park_lock:
                self.prune()
                parked = {r: self.cache.take(r) for r in replicas if r in self.cache}
        for replica in replicas:
            replica.load_kind, replica.loading = "wake" if replica in parked else "weights", True
            if hasattr(replica.engine, "load_status"):
                replica.engine.load_status = {}
        loaded = []
        try:
            print(f"[server] {f'swap {old.model} ->' if old else 'loading'} {new.model} ({waiting} waiting)", flush=True)
            if old is not None:
                for replica in self.replicas_for(old):
                    if self.cache is not None:
                        if replica.loaded():
                            self._park(replica)
                    else:
                        replica.swap_out()               # at QUIT the engine spills its conversations to disk
                with self.cv:
                    self.current = None
                    self.swap["phase"] = "loading"
            for replica in replicas:
                replica.load()
                loaded.append(replica)
                replica.loading = False
        except Exception as e:  # noqa: BLE001 - fail the waiting batch and leave the other models servable
            print(f"[server] error: {new.model} did not load: {e}", flush=True)
            if parked:
                with self.park_lock:
                    for replica, mib in parked.items():
                        if getattr(replica.engine, "asleep", False) is True:
                            self.cache.add(replica, replica.held_mib() or mib)
            for replica in loaded:
                try:
                    replica.swap_out()
                except Exception as cleanup:
                    print(f"[server] warning: ending {new.model} replica failed ({cleanup})", flush=True)
                    with self.cv:
                        self.current = new
            return e
        finally:
            for replica in replicas:
                replica.loading = False
        print(f"[server] swap: {new.model} {'woke' if len(parked) == len(replicas) else 'ready'} in {time.time() - t:.1f} s", flush=True)
        return None

    def _park(self, svc) -> None:
        """Leave `svc` asleep in RAM if its state fits the cache and the RAM; else end it, saying why."""
        why = []

        def fits():
            reason = svc.park_refusal(self.ram_floor_mib)
            if reason is None:
                need = svc.park_need_mib()
                if need is None:
                    reason = "its RAM use cannot be read"
                elif need > self.cache.budget_mib:
                    reason = f"it holds {gib(need)}, over the {gib(self.cache.budget_mib)} budget"
            if reason:
                why.append(reason)
            return reason

        deadline = time.time() + PARK_BUSY_WAIT_S
        while True:
            out = svc.park(fits)
            if out != "busy" or time.time() >= deadline:
                break
            time.sleep(0.1)
        with self.park_lock:
            held = svc.held_mib() if out == "asleep" else None
            if held is not None:
                over = self.cache.eviction_for(held)
                if over is None:
                    why.append(f"it holds {gib(held)}, over the {gib(self.cache.budget_mib)} budget")
                    held = None
                else:
                    for other in over:
                        self._evict(other, f"the budget needs {gib(held)} for {svc.model}")
            if held is None:
                print(f"[server] not parked: {svc.model}: {why[0] if why else out}, ended", flush=True)
                svc.swap_out()
                return
            self.cache.add(svc, held)
            print(f"[server] parked {svc.model}: {gib(held)} in RAM, {gib(self.cache.total_mib())} of "
                  f"{gib(self.cache.budget_mib)} parked", flush=True)
            for other in self.cache.over_budget():
                self._evict(other, "over the budget")

    def _evict(self, svc, why: str) -> None:
        """End a parked model: the books first, then its engine. Caller holds `park_lock`."""
        held = self.cache.take(svc)
        try:
            svc.evict()
        except Exception as e:  # noqa: BLE001 - one engine that will not end must not stop the others from being ended
            print(f"[server] warning: ending parked {svc.model} failed ({e})", flush=True)
        print(f"[server] unparked {svc.model}: {why}, {gib(held)} freed, {gib(self.cache.total_mib())} of "
              f"{gib(self.cache.budget_mib)} parked", flush=True)

    def prune(self) -> None:
        """Forget parked models whose engine ended by itself."""
        with self.park_lock:
            for svc in self.cache.keys():
                if not svc.engine.alive():
                    held = self.cache.take(svc)
                    print(f"[server] unparked {svc.model}: its engine ended, {gib(held)} freed", flush=True)

    def guard_once(self) -> None:
        """One look at the RAM: the least recently used parked model is ended when what is available is under the floor."""
        with self.park_lock:
            self.prune()
            avail = available_ram_mib()
            key = self.cache.short_of_ram(avail, self.ram_floor_mib)
            if key is not None:
                self._evict(key, f"RAM: {avail} MiB available, under the {self.ram_floor_mib} MiB floor")

    def start_guard(self) -> None:
        """Keep the machine's RAM above the floor while models are parked."""
        def loop():
            while not self.stopping:
                time.sleep(GUARD_BEAT_S)
                self.guard_once()
        threading.Thread(target=loop, daemon=True, name="park-guard").start()
