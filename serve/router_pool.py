"""Dynamic GPU pool: a logical primary Service over per-GPU replica Services, with detach, attach and promote.

The pool's key in `Router.pools` is the logical primary: it keeps the accounting, history, monitor and the status
routes' identity while its replicas come and go. A replica is replaced (a new pack loaded on its card) without the
primary changing; detached replicas keep their card free and their state out of every router operation that touches
the pool.
"""
from __future__ import annotations

import os
import secrets
import threading
import time
from pathlib import Path

from serve.engine.errors import GpuBusy, ModelBusy

REPLICA_ACTIVE = "active"
REPLICA_DRAINING = "draining"
REPLICA_DETACHED = "detached"
REPLICA_LOADING = "loading"
REPLICA_STAGED = "staged"
REPLICA_FAILED = "failed"


class RouterPool:
    """Pool lifecycle for Router: replica states, detach/attach/promote, and the reports' base replica."""

    def _init_pool_state(self, primary, replicas) -> None:
        """Take over a pool: its replicas become a list, all active, with per-replica meta and pool counters."""
        self.pools[primary] = list(replicas)
        for r in self.pools[primary]:
            self.replica_state[r] = REPLICA_ACTIVE
            self.replica_meta[r] = {"gpu": int(getattr(r, "gpu_index", 0) or 0),
                                    "pack": getattr(getattr(r, "engine", None), "model_path", None),
                                    "generation": 1, "ram_share": None, "error": None, "sleep_detached": False,
                                    "op": 0}
        self.pool_generation[primary] = 1
        first = self.pools[primary][0] if self.pools[primary] else None
        pack = getattr(getattr(first, "engine", None), "model_path", None) if first is not None else None
        self.pool_pack.setdefault(primary, pack if isinstance(pack, str) and pack else None)
        self.pool_origin_pack.setdefault(primary, self.pool_pack[primary])
        self.pool_ram_share.setdefault(primary, None)

    def active_replicas(self, svc) -> list:
        """The replicas a new request may run on: the active ones (the model itself when it is no pool)."""
        if svc not in self.pools:
            return [svc]
        return [r for r in self.pools[svc] if self.replica_state.get(r) == REPLICA_ACTIVE]

    def claimed_replicas(self, svc) -> list:
        """The replicas the router's operations touch: every one but the detached and the failed, except a failed one
        whose engine still holds its card (a teardown that failed leaves the engine loaded)."""
        if svc not in self.pools:
            return [svc]
        return [r for r in self.pools[svc]
                if self.replica_state.get(r) not in (REPLICA_DETACHED, REPLICA_FAILED)
                or (self.replica_state.get(r) == REPLICA_FAILED and r.loaded()
                    and not self.replica_meta.get(r, {}).get("sleep_detached"))]

    def _report_base(self, svc):
        """The replica a pool's reports read from: the first active and loaded one, else the first claimed and loaded
        one, else the first claimed; None when every replica is detached or failed; the model itself when no pool."""
        if svc not in self.pools:
            return svc
        for r in self.active_replicas(svc):
            if r.loaded():
                return r
        claimed = self.claimed_replicas(svc)
        for r in claimed:
            if r.loaded():
                return r
        return claimed[0] if claimed else None

    def _find_pool_replica(self, svc, gpu: int) -> tuple[int, object]:
        """(index, replica) of a pool's replica on `gpu`; KeyError when the model is no pool or has no such card."""
        if svc not in self.pools:
            raise KeyError(svc)
        for idx, r in enumerate(self.pools[svc]):
            if int(getattr(r, "gpu_index", 0) or 0) == gpu:
                return idx, r
        raise KeyError(gpu)

    def _replace_pool_replica(self, svc, old_r, new_r, *, state, meta) -> None:
        """Put `new_r` where `old_r` was in the pool, its books, its engine list and its state; drop `old_r`."""
        replicas = self.pools[svc]
        idx = next((i for i, r in enumerate(replicas) if r is old_r), None)
        if idx is None:
            raise KeyError(old_r)
        replicas[idx] = new_r
        self.primary[new_r] = svc
        self.primary.pop(old_r, None)
        self.engines = [new_r if r is old_r else r for r in self.engines]
        self.replica_state[new_r] = state
        self.replica_state.pop(old_r, None)
        self.replica_meta[new_r] = meta
        self.replica_meta.pop(old_r, None)
        self.in_flight.pop(old_r, None)

    def _validate_dynamic_pack(self, svc, pack: str) -> str:
        """The real path of a pack to load: the pool's current or original pack always, another one only when dynamic
        models are allowed or it sits under one of the configured directories."""
        self.pool_origin_pack.setdefault(svc, self.pool_pack.get(svc))
        resolved = os.path.realpath(pack)
        allowed = {os.path.realpath(p) for p in (self.pool_pack.get(svc), self.pool_origin_pack.get(svc)) if p}
        if resolved not in allowed:
            if not self.allow_dynamic_models and not any(
                    Path(resolved).is_relative_to(Path(os.path.realpath(d))) for d in self.dynamic_model_dirs):
                raise PermissionError(f"dynamic model pack not permitted: {pack}")
        return resolved

    def _purge_affinity(self, svc, r) -> None:
        """Drop a replica's session and prefix affinity. Caller holds the lock."""
        sessions = self.pool_sessions[svc]
        for key in [k for k, v in sessions.items() if v is r]:
            del sessions[key]
        self.pool_prefixes[r].clear()

    def _check_pool_busy(self, svc) -> None:
        """Refuse a pool operation while the router is mid-lifecycle: stopping, in a sleep-control pass, unloading
        this model, or swapping it. Caller holds the lock."""
        if self.stopping:
            raise ModelBusy("the router is stopping")
        if self._sleep_control:
            raise ModelBusy("the model is sleeping or waking")
        if self._unloading is svc:
            raise ModelBusy("the model is unloading")
        if self.swap is not None and svc in (self.swap["svc"], *self.swap.get("victims", ())):
            raise ModelBusy("the model is swapping")

    def _drain_replica(self, r, gpu: int, timeout_s: float) -> None:
        """Wait for the replica's in-flight requests to end; raise TimeoutError at the deadline with requests left.
        No state mutation: the caller reverts or fails the replica."""
        with self.cv:
            deadline = time.monotonic() + timeout_s
            while self.in_flight[r] > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.cv.wait(min(remaining, threading.TIMEOUT_MAX))
            if self.in_flight[r] > 0:
                raise TimeoutError(f"GPU {gpu} drain timed out with {self.in_flight[r]} in-flight request(s)")

    def _detach_engine(self, r, sleep: bool) -> None:
        """End a drained replica's engine: sleep it (external hold) or evict and unload it. A sleep refusal raises
        GpuBusy; the caller reverts or fails the replica. No state mutation here."""
        if sleep:
            out = r.sleep(external=True)
            if out != "asleep" and out != "not loaded":
                raise GpuBusy(getattr(out, "reason", None) or str(out))
        else:
            if self.cache is not None:
                with self.park_lock:
                    if r in self.cache:
                        self.cache.take(r)
            r.unload()

    def _finish_detach(self, svc, r, gpu: int, sleep: bool, timeout_s: float, prev, op_id: int) -> None:
        """A detach that did not wait: drain, end the engine, mark detached; a failure lands in the replica's meta,
        but only while this operation is still the replica's latest."""
        try:
            self._drain_replica(r, gpu, timeout_s)
            self._detach_engine(r, sleep)
            with self.cv:
                if self.replica_meta[r].get("op") == op_id:
                    self.replica_state[r] = REPLICA_DETACHED
                    self.replica_meta[r]["sleep_detached"] = sleep
                    self.replica_meta[r]["error"] = None
                    self.cv.notify_all()
        except Exception as e:  # noqa: BLE001 - the caller already has its 202; the failure is reported on the replica
            with self.cv:
                if self.replica_meta[r].get("op") == op_id:
                    self.replica_state[r] = prev if isinstance(e, (TimeoutError, GpuBusy)) else REPLICA_FAILED
                    self.replica_meta[r]["error"] = str(e)
                    self.cv.notify_all()
            print(f"[server] warning: GPU {gpu} detach failed: {e}", flush=True)

    def pool_status(self, svc=None) -> dict:
        """One pool's state, or every pool's: generation, pack and each replica's card, state and load."""
        if svc is not None:
            if svc not in self.pools:
                raise KeyError(svc)
            return {"model": svc.model,
                    "generation": self.pool_generation.get(svc, 1),
                    "pack": self.pool_pack.get(svc),
                    "replicas": [{"gpu": self.replica_meta[r]["gpu"],
                                  "state": self.replica_state.get(r),
                                  "in_flight": self.in_flight[r],
                                  "loaded": r.loaded(),
                                  "asleep": getattr(r.engine, "asleep", False) is True,
                                  "pack": self.replica_meta[r]["pack"],
                                  "generation": self.replica_meta[r]["generation"],
                                  "slots": self._replica_slots(r),
                                  "error": self.replica_meta[r]["error"]}
                                 for r in self.pools[svc]]}
        return {"pools": [self.pool_status(s) for s in self.pools]}

    def pool_detach(self, svc, gpu: int, *, sleep: bool = False, wait: bool = True, timeout_s: float = 60.0,
                    force: bool = False) -> dict:
        """Take a card out of the pool: drain its requests, then sleep or end its engine. `wait=False` answers 202
        and finishes in the background; `force` detaches the last active replica."""
        t0 = time.monotonic()
        _, r = self._find_pool_replica(svc, gpu)
        with self.cv:
            state = self.replica_state.get(r)
            if state == REPLICA_DETACHED:
                return {"status": "detached", "gpu": gpu, "elapsed_s": round(time.monotonic() - t0, 2),
                        "pool": self.pool_status(svc)}
            if state in (REPLICA_DRAINING, REPLICA_LOADING):
                raise ModelBusy(f"GPU {gpu} is already {state}")
            self._check_pool_busy(svc)
            if not force and not any(x is not r for x in self.active_replicas(svc)):
                raise ModelBusy(f"GPU {gpu} is the pool's last active replica; pass force to detach it")
            prev = state
            op_id = self.replica_meta[r].get("op", 0) + 1
            self.replica_meta[r]["op"] = op_id
            self.replica_state[r] = REPLICA_DRAINING
            self.replica_meta[r]["error"] = None
            self._purge_affinity(svc, r)
            self.cv.notify_all()
        if not wait:
            threading.Thread(target=self._finish_detach,
                             args=(svc, r, gpu, sleep, timeout_s, prev, op_id), daemon=True,
                             name=f"pool-detach-{gpu}").start()
            return {"status": "draining", "gpu": gpu, "in_flight": self.in_flight[r], "pool": self.pool_status(svc)}
        try:
            self._drain_replica(r, gpu, timeout_s)
            self._detach_engine(r, sleep)
        except Exception as e:  # noqa: BLE001 - revert or fail the replica, then let the route answer the error
            with self.cv:
                if self.replica_meta[r].get("op") == op_id:
                    self.replica_state[r] = prev if isinstance(e, (TimeoutError, GpuBusy)) else REPLICA_FAILED
                    self.replica_meta[r]["error"] = str(e)
                    self.cv.notify_all()
            raise
        with self.cv:
            if self.replica_meta[r].get("op") == op_id:
                self.replica_state[r] = REPLICA_DETACHED
                self.replica_meta[r]["sleep_detached"] = sleep
                self.replica_meta[r]["error"] = None
                self.cv.notify_all()
        return {"status": "detached", "gpu": gpu, "elapsed_s": round(time.monotonic() - t0, 2),
                "pool": self.pool_status(svc)}

    def pool_attach(self, svc, gpu: int, *, pack: str | None = None, stage: bool = False, promote: bool = False,
                    roll: bool = True, timeout_s: float = 60.0) -> dict:
        """Put a card back: wake or load the replica it holds, or build a new one from `pack` (staged unless it is
        the pool's current pack and not staged). `promote` makes a staged candidate the pool's active pack at once."""
        t0 = time.monotonic()
        _, r = self._find_pool_replica(svc, gpu)
        cur_pack = self.pool_pack.get(svc)
        cur = os.path.realpath(cur_pack) if cur_pack else None
        if pack is None and cur_pack is not None and self.pool_builder is not None:
            r_pack = self.replica_meta[r].get("pack")
            if r_pack is not None and os.path.realpath(r_pack) != cur:
                pack = cur_pack                    # a failed promote's old replica rolls onto the pool's new pack
        resolved = self._validate_dynamic_pack(svc, pack) if pack is not None else None
        with self.cv:
            state = self.replica_state.get(r)
            if state not in (REPLICA_DETACHED, REPLICA_FAILED):
                raise ModelBusy(f"GPU {gpu} is {state}; detach it before attaching")
            self._check_pool_busy(svc)
            if self.in_flight[r] > 0:
                raise ModelBusy(f"GPU {gpu} still has {self.in_flight[r]} in-flight request(s)")
            if pack is not None and self.pool_builder is None:
                raise ValueError("dynamic pack loading requires a configured pool_builder")
            op_id = self.replica_meta[r].get("op", 0) + 1
            self.replica_meta[r]["op"] = op_id
            self.replica_state[r] = REPLICA_LOADING
            self.replica_meta[r]["error"] = None
        needs_unload = r.loaded() and (pack is not None
                                       or (state == REPLICA_FAILED
                                           and not self.replica_meta[r].get("sleep_detached")))
        try:
            if needs_unload:
                try:
                    if self.cache is not None:         # the card's cached conversations go with the engine
                        with self.park_lock:
                            if r in self.cache:
                                self.cache.take(r)
                    r.unload()
                    with self.cv:
                        self.replica_meta[r]["sleep_detached"] = False
                except Exception as e:
                    raise GpuBusy(f"GPU {gpu} cleanup failed: {e}") from e
            if pack is None:
                target = REPLICA_STAGED if stage else REPLICA_ACTIVE
                if self.replica_meta[r]["sleep_detached"]:
                    out = r.wake()
                    if out != "awake":
                        raise GpuBusy(f"GPU {gpu} did not wake: {out}")
                    with self.cv:
                        self.replica_meta[r]["sleep_detached"] = False
                else:
                    r.load()
                with self.cv:
                    self.replica_state[r] = target
                    if target == REPLICA_ACTIVE:
                        self.active[svc] = None
            else:
                cand_gen = max([self.pool_generation.get(svc, 1),
                                *(self.replica_meta[x]["generation"] for x in self.pools[svc])]) + 1
                ram_share = f"pool-{os.getpid()}-g{cand_gen}-{secrets.token_hex(4)}"
                cand = self.pool_builder(svc, gpu, resolved, cand_gen, ram_share)
                try:
                    cand.load()
                except Exception as e:  # noqa: BLE001 - the candidate ends; the slot stays failed with the reason
                    try:
                        cand.unload()
                    except Exception:  # noqa: BLE001 - a candidate that will not end is only a log line
                        pass
                    with self.cv:
                        self.replica_state[r] = REPLICA_FAILED
                        self.replica_meta[r]["error"] = str(e)
                    raise
                cand.share_model_state(svc)
                meta = {"gpu": gpu, "pack": resolved, "generation": cand_gen, "ram_share": ram_share,
                        "error": None, "sleep_detached": False, "op": 0}
                target = REPLICA_ACTIVE if (cur is not None and resolved == cur and not stage) else REPLICA_STAGED
                with self.cv:
                    self._replace_pool_replica(svc, r, cand, state=target, meta=meta)
                    if target == REPLICA_ACTIVE:
                        self.active[svc] = None
        except Exception as e:  # noqa: BLE001 - a load or wake failure marks the slot failed and re-raises
            with self.cv:
                if self.replica_meta[r].get("op") == op_id:
                    self.replica_state[r] = REPLICA_FAILED
                    self.replica_meta[r]["error"] = str(e)
                    self.cv.notify_all()
            raise
        if promote and target == REPLICA_STAGED:        # outside the try: a promote failure (ModelBusy) is a 409, not a
            return self.pool_promote(svc, gpu, roll=roll, timeout_s=timeout_s)   # KeyError on the replaced slot's meta
        return {"status": target, "gpu": gpu, "elapsed_s": round(time.monotonic() - t0, 2),
                "pool": self.pool_status(svc)}

    def pool_promote(self, svc, gpu: int, *, roll: bool = True, timeout_s: float = 60.0) -> dict:
        """Make a staged candidate the pool's active pack: new requests go to it at once, the old active replicas
        drain and unload, and `roll` rebuilds each on the new pack."""
        t0 = time.monotonic()
        _, r = self._find_pool_replica(svc, gpu)
        with self.cv:
            if self.replica_state.get(r) != REPLICA_STAGED:
                raise ModelBusy(f"GPU {gpu} is not staged")
            self._check_pool_busy(svc)
            meta = self.replica_meta[r]
            cand_gen, cand_pack, cand_ram = meta["generation"], meta["pack"], meta["ram_share"]
            self.replica_state[r] = REPLICA_ACTIVE
            meta["error"] = None
            self.pool_generation[svc] = cand_gen
            self.pool_origin_pack.setdefault(svc, self.pool_pack.get(svc))
            self.pool_pack[svc] = cand_pack
            self.pool_ram_share[svc] = cand_ram
            self.active[svc] = None
            self.active.move_to_end(svc)
            if r is not svc:
                svc.tok, svc.dialect, svc.template = r.tok, r.dialect, r.template
                svc.card, svc.kv_formats = r.card, r.kv_formats
                svc.grammar_engine, svc.vision = r.grammar_engine, r.vision
            old_replicas = [x for x in self.pools[svc] if x is not r and self.replica_state.get(x) == REPLICA_ACTIVE]
            for x in old_replicas:
                self.replica_state[x] = REPLICA_DRAINING
                self._purge_affinity(svc, x)
            self.cv.notify_all()
        rolled, failed = [], {}
        for old_r in old_replicas:
            old_gpu = self.replica_meta[old_r]["gpu"]
            try:
                self._drain_replica(old_r, old_gpu, timeout_s)
            except TimeoutError as e:
                with self.cv:
                    self.replica_state[old_r] = REPLICA_FAILED
                    self.replica_meta[old_r]["error"] = str(e)
                    self.cv.notify_all()
                failed[old_gpu] = str(e)
                continue
            if self.cache is not None:
                with self.park_lock:
                    if old_r in self.cache:
                        self.cache.take(old_r)
            old_r.unload()
            if roll and self.pool_builder is not None:
                try:
                    repl = self.pool_builder(svc, old_gpu, cand_pack, cand_gen, cand_ram)
                    repl.load()
                except Exception as e:  # noqa: BLE001 - one card that will not roll stays failed; the rest serve
                    try:
                        repl.unload()
                    except Exception:  # noqa: BLE001 - a replacement that will not end is only a log line
                        pass
                    with self.cv:
                        self.replica_state[old_r] = REPLICA_FAILED
                        self.replica_meta[old_r]["error"] = str(e)
                    failed[old_gpu] = str(e)
                    continue
                repl.share_model_state(svc)
                with self.cv:
                    self._replace_pool_replica(svc, old_r, repl, state=REPLICA_ACTIVE,
                                               meta={"gpu": old_gpu, "pack": cand_pack, "generation": cand_gen,
                                                     "ram_share": cand_ram, "error": None, "sleep_detached": False,
                                                    "op": 0})
                rolled.append(old_gpu)
            else:
                with self.cv:
                    self.replica_state[old_r] = REPLICA_DETACHED
        return {"status": "promoted", "gpu": gpu, "generation": cand_gen, "rolled": rolled, "failed": failed,
                "elapsed_s": round(time.monotonic() - t0, 2), "pool": self.pool_status(svc)}