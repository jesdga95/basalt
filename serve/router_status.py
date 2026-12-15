"""What the router reports: slot rows, /metrics and the Prometheus snapshot, a pool's replicas folded into one model."""
from __future__ import annotations

import time

from serve.router_pool import REPLICA_DETACHED, REPLICA_FAILED, REPLICA_LOADING
from serve.service_core import REQUESTS_SHOWN
from serve.service_status import pool_kv

LIVE_ORDER = ("generating", "reading", "loading", "idle", "asleep", "unloaded")   # a pool shows its busiest replica


class RouterStatus:
    """Router's reports: slot rows, metrics and the Prometheus snapshot; Router supplies the queue, pools and services."""

    def _slot_offsets(self, svc):
        offsets = {}
        start = 0
        for replica in self.claimed_replicas(svc):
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

    def metrics(self, svc, include_slots: bool = False, *, model_queue: bool = False, combined: bool = False) -> dict:
        """Include the router queue for the console or only this model's turns for its Prometheus series. `combined`
        (the console, /metrics without a model): with several models loaded, the generation rate is all of theirs, and
        `live.models` and `loaded_requests` give each loaded model's own run and recent requests."""
        base = self._report_base(svc)
        if base is None:                      # a pool with no claimed replica: the logical model's shell, unloaded
            m = self._unloaded_metrics(svc, include_slots)
        else:
            m = base.metrics(include_slots=True) if include_slots else base.metrics()
        if base is not None and svc in self.pools:
            others = [r for r in self.claimed_replicas(svc) if r is not base]
            replicas = [m, *(r.metrics(include_slots=True) if include_slots else r.metrics() for r in others)]
            live = [r["live"] for r in replicas]
            m = {**m, "live": dict(m["live"])}
            m["replicas"] = [{"gpu": r.gpu_index, "state": state["state"], "queued": state["queued"],
                              "tok_s": state["tok_s"], "load": state["load"],
                              "pool_state": self.replica_state.get(r), "in_flight": self.in_flight[r],
                              "generation": self.replica_meta[r]["generation"]}
                             for r, state in zip([base, *others], live)]
            lead = min(live, key=lambda r: LIVE_ORDER.index(r["state"]))
            m["live"].update(lead)
            m["live"]["slots"] = {key: sum(r["slots"][key] for r in live) for key in ("total", "active", "queue_depth")}
            m["live"]["kv"] = pool_kv([r["kv"] for r in live])
            said = [r["preempted"] for r in live if r["preempted"] is not None]
            m["live"]["preempted"] = sum(said) if said else None
            # Keep each engine's slot identity in history and use pool-wide slot numbers for display.
            offsets = self._slot_offsets(svc)
            if include_slots:
                m["slots"] = [row for replica, snapshot in zip([base, *others], replicas)
                              for row in self._rows_at(snapshot["slots"], offsets[replica])]
            m["requests"] = self._pool_slots(svc, m["requests"])
            m["live"]["queued"] = sum(r["queued"] for r in live)
            m["live"]["queue"] = [q for r in live for q in r["queue"]]
            rates = [r["tok_s"] for r in live if r["tok_s"] is not None]
            m["live"]["tok_s"] = round(sum(rates), 1) if rates else None
            if model_queue:
                m["engine"] = dict(m["engine"])
                for key in ("ram_experts_mib", "resident_budget_requested_bytes"):
                    values = [replica["engine"].get(key) for replica in replicas]
                    reported = [value for value in values if type(value) is int and value >= 0]
                    if reported:
                        m["engine"][key] = sum(reported)
        if combined and self.max_loaded > 1:
            with self.cv:
                others = [r for s in self.active if s is not svc for r in self.claimed_replicas(s)]
            rate = sum(r.telemetry_extra()["tok_s"] or 0.0 for r in others)
            if rate > 0:                                # another model generates: the figure is the sum, like a pool's
                live = m["live"] = dict(m["live"])
                live["tok_s"] = round((live["tok_s"] or 0.0) + rate, 1)
                if live["state"] in ("idle", "asleep", "unloaded"):
                    live["state"] = "generating"
            with self.cv:
                loaded = list(self.active)
            if len(loaded) > 1:                         # the Requests table: each loaded model's own run and requests
                m["live"] = {**m["live"], "models": [{"model": s.model, **self._run_state(s)} for s in loaded]}
                m["loaded_requests"] = sorted((dict(r, model=s.model) for s in loaded for r in self._requests_of(s)),
                                              key=lambda r: r["time"], reverse=True)[:REQUESTS_SHOWN]
        now = time.time()
        with self.cv:
            waiting = [{"api": None, "model": t.svc.model, "prompt_tokens": None, "waited_s": round(now - t.at, 1)}
                       for t in self.queue if t.holds and (not model_queue or t.svc is svc)]
        m["live"]["queued"] += len(waiting)
        m["live"]["queue"] = m["live"]["queue"] + waiting
        startup = {"startup": self.registry.status()} if self.registry is not None else {}
        return {**m, "models": self.models(), "swap": self.swap_status(), **startup, **self.extra_fields()}

    def _unloaded_metrics(self, svc, include_slots: bool) -> dict:
        """A pool with no claimed replica: the logical model's shell, assembled from its own books and telemetry,
        never from an engine's live state."""
        from serve.engine.console import engine_facts, hardware_view
        from serve.service_core import spill_of
        from serve.totals import totals_with_cost
        account = svc.accounting
        with svc.status_lock:
            hist = list(svc.history)
            totals = {"since": int(account.totals_since), "requests": account.requests_done, **account.totals}
            totals_with_cost(totals, account.cost_input_per_million, account.cost_output_per_million,
                             account.cost_cache_write_per_million, account.cost_cache_hit_per_million)
            svc._drop_stale_best()
            best = {k: dict(v) for k, v in svc.best.items()}
        info = dict(getattr(svc.engine, "info", {}) or {})
        spill_total = info.get("spill_total")
        cards, l3 = engine_facts(info)
        engine = {"model": svc.model, "max_context": svc.engine.max_context or getattr(svc.engine, "known_ctx", 0),
                  **info, "spill": spill_of(info),
                  "expert_total": spill_total if isinstance(spill_total, int) else None}
        tel = svc.telemetry.snapshot() if getattr(svc, "telemetry", None) else \
            {"now": {"gpus": []}, "history": {}, "static": {"gpus": []}}
        return {**({"slots": []} if include_slots else {}),
                "engine": engine,
                "live": {"state": "unloaded", "load": None, "queued": 0,
                         "slots": {"total": 0, "active": 0, "queue_depth": 0},
                         "queue": [], "kv": {"used_tokens": 0, "capacity_tokens": None},
                         "preempted": None, "prompt_tokens": None, "generated": None, "elapsed_s": None,
                         "tok_s": None, "phase": None, "prefill_tok_s_mean": None},
                "replicas": [],
                "requests": hist[::-1][:REQUESTS_SHOWN], "best": best,
                "experts_map": None, "gaps": None,
                "started": int(svc.started_at), "totals": totals,
                "conversation": {},
                "hardware": hardware_view(tel["now"], tel["static"], info, cards, l3),
                "hardware_static": tel["static"], "history": tel["history"]}

    def _pool_slots(self, svc, reqs) -> list:
        """A pool's requests with their slots numbered across the pool, as its slot rows are."""
        if svc not in self.pools:
            return reqs
        gpu_offset = {r.gpu_index: offset for r, offset in self._slot_offsets(svc).items()}
        return [{**req, "slot": gpu_offset[req["gpu"]] + req["slot"]}
                if req.get("gpu") in gpu_offset and req.get("slot") is not None else req for req in reqs]

    def _requests_of(self, svc) -> list:
        """A model's recent finished requests, newest first (a pool's replicas share them)."""
        with svc.status_lock:
            hist = list(svc.history)[::-1][:REQUESTS_SHOWN]
        return self._pool_slots(svc, hist)

    def _run_state(self, svc) -> dict:
        """What a model does now; a pool's busiest replica, with the rate of every replica."""
        claimed = self.claimed_replicas(svc)
        if not claimed:
            return {"state": "unloaded", "prompt_tokens": None, "generated": None, "elapsed_s": None,
                    "tok_s": None, "phase": None, "prefill_tok_s_mean": None}
        runs = [r.run_state() for r in claimed]
        rates = [r["tok_s"] for r in runs if r["tok_s"] is not None]
        return {**min(runs, key=lambda r: LIVE_ORDER.index(r["state"])), "tok_s": round(sum(rates), 1) if rates else None}

    def prom_snapshot(self, svc) -> dict:
        """Prometheus snapshot for `svc`, summing engine-scoped counters across pooled replicas."""
        base = self._report_base(svc)
        if base is None:                      # accounting/prom counters live on the logical model
            return svc.prom_snapshot()
        snap = base.prom_snapshot()
        if svc not in self.pools:
            return snap
        snaps = [snap, *(r.prom_snapshot() for r in self.claimed_replicas(svc) if r is not base)]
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
        pre = [s["preemptions"] for s in snaps if isinstance(s.get("preemptions"), dict)]
        if pre:
            snap["preemptions"] = {"count": sum(x["count"] for x in pre), "seconds": sum(x["seconds"] for x in pre)}
        ct = [s["conversation_totals"] for s in snaps if isinstance(s.get("conversation_totals"), dict)]
        if ct:
            snap["conversation_totals"] = {
                "restores": sum(x.get("restores", 0) for x in ct),
                "restored_tokens": sum(x.get("restored_tokens", 0) for x in ct),
                "restored_ms": sum(x.get("restored_ms", 0.0) for x in ct),
            }
        return snap

    def v1_status(self, svc) -> dict:
        """GET /v1/status for a pool: the base replica's body, the pool's loaded/loading/asleep truth, the summed
        concurrency of its loaded claimed replicas, and the pool's own state."""
        base = self._report_base(svc)
        status = svc.v1_status() if base is None else base.v1_status()
        if svc in self.pools:
            replicas = self.pools[svc]
            if base is None:                  # no claimed replica: the pool reports unloaded, with its own state
                status["loaded"], status["loading"], status["asleep"] = False, False, False
                status["concurrency"] = {"serving": 0, "requested": 0, "running": 0, "queued": 0, "preempted": 0}
                status["pool"] = self.pool_status(svc)
                return status
            loaded = any(r.loaded() for r in replicas)
            loading = any(r.loading or self.replica_state.get(r) == REPLICA_LOADING for r in replicas)
            asleep = bool(loaded) and all(getattr(r.engine, "asleep", False) is True for r in replicas if r.loaded())
            status["loaded"], status["loading"], status["asleep"] = loaded, loading, asleep
            serving_on = [r for r in replicas
                          if self.replica_state.get(r) not in (REPLICA_DETACHED, REPLICA_FAILED) and r.loaded()]
            if serving_on:
                sched = [r.scheduler() for r in serving_on]
                serving = sum(max(1, int(getattr(r.engine, "batch", 0) or 0)) for r in serving_on)
                asked = sum(int((getattr(r.engine, "info", {}) or {}).get("batch_slots_asked") or 0)
                            for r in serving_on)
                conc = dict(status.get("concurrency") or {})
                conc.update(serving=serving, requested=asked if asked > 0 else serving,
                            running=sum(s["running"] for s in sched), queued=sum(s["queued"] for s in sched),
                            preempted=sum(s["preempted"] for s in sched))
                status["concurrency"] = conc
            status["pool"] = self.pool_status(svc)
        return status
