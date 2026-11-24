"""The Router's model list: each configured model's row in /v1/models, the console's model list and GET /models/sse,
and the background loads of POST /models/load."""
from __future__ import annotations

import threading

from serve.adapted import base_of
from serve.model_feed import ModelFeed
from serve.router_queue import GRANTED
from serve.startup import READY

# llama-server's fields on every /v1/models row: no model here can be deleted, and each comes from the configuration
PRESET_FIELDS = {"can_remove": False, "source": "preset"}


class RouterModels:
    """Router's model rows: status from the pools, background loads and failures, parking and per-model load."""

    def entry(self, svc) -> dict:
        """`svc`'s row in /v1/models and GET /models/sse: a pool shows loading or loaded from its replicas, a background
        load not yet started shows as loading, a failed load as failed. An adapter entry's status is its base model's:
        they share one engine."""
        model = svc.model_entry()
        svc = base_of(svc)
        ceiling = self.limited_context(svc)
        if ceiling is not None:
            model["elastic_kv_ceiling"] = ceiling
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
        """Every configured name's (service, status row), in order, each model followed by its adapter entries; the
        service is None for a model whose checks are still running or failed, and its rows come from the config.
        /v1/models and GET /models/sse both read this."""
        if self.registry is not None:
            return [pair for slot in self.registry.listed() for pair in (
                [(svc, self.entry(svc)) for svc in (slot.svc, *slot.views)] if slot.state == READY else
                [(None, {**row, **PRESET_FIELDS}) for row in (self.registry.placeholder(slot, self.created),
                                                             *self.registry.adapted_rows(slot, self.created))])]
        return [(svc, self.entry(svc)) for svc in [*self.services, *self.adapted]]

    def _parked(self, svc, model: dict) -> dict:
        svc = base_of(svc)                              # parking and load are the engine's, shared by its adapters
        if self.cache is not None:
            with self.park_lock:
                held = [self.cache.held_mib(r) for r in self.replicas_for(svc) if r in self.cache]
                model["parked_mib"] = sum(held) if held else None
        if self.max_loaded > 1:                         # each loaded model's own load: its requests granted and waiting
            with self.cv:
                model["running"] = self.busy[svc]
                model["queued"] = sum(t.holds for t in self.queue if t.svc is svc)
        return model

    def model_feed(self) -> ModelFeed:
        """The status feed of GET /models/sse, one per server."""
        with self.cv:
            if self.feed is None:
                self.feed = ModelFeed(self)
            return self.feed

    def load_soon(self, svc) -> None:
        """POST /models/load: load `svc` in the background the way a request would, taking a turn and then loading, so
        a swap waits for the running requests and no other swap ends the model mid-load. A model current but unloaded
        loads in place; a loaded one is left as it is. A second call while the first is pending does nothing. An adapter
        entry loads its base model."""
        svc = base_of(svc)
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
