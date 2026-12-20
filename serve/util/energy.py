"""The GPU energy of the work the server does, attributed to the requests that did it.

The hardware sampler integrates each card's measured draw once a second (`serve/util/telemetry.py`); this takes each
sample's joules and hands them to the requests the engine was working on while they were spent, split evenly because
one card answers several requests at once when the batch is full. A request's share rides its own status dict and
settles into the totals, the request's row and `/metrics` with it; seconds with nothing running belong to no request,
so an idle server attributes nothing. What a card drew in total, idle included, is its own figure: `energy_j` on each
hardware reading, independent of what anyone requested.

Only the GPU's energy is attributed. The CPU, RAM, drives and the power supply's losses ride along with the
work but are treated as a constant overhead and charged to no request: naming them per request needs per-component
sensors most hosts do not expose, so that is future work. The console's Energy column and `/metrics` carry the same
caveat (`requests.energyGpuOnlyTitle`).
"""
from __future__ import annotations


class EnergyMeter:
    """Splits each hardware sample's GPU joules across the requests running when they were spent."""

    def __init__(self, router):
        self.router = router
        self.seen: dict[int, float] = {}        # each card's cumulative joules at the previous sample

    def joules(self, gpus: list[dict]) -> float:
        """What every card drew since the previous call, in joules. A card that says nothing about its draw (an
        integrated GPU) adds nothing; the first sample of a card has nothing to compare with."""
        total = 0.0
        for g in gpus:
            index, now = g.get("index"), g.get("energy_j")
            if index is None or now is None:
                continue
            prev, self.seen[index] = self.seen.get(index), now
            if prev is not None:
                total += max(0.0, now - prev)
        return total

    def tick(self) -> None:
        """Attribute one sample's worth of GPU energy. The sampler's tick, once a second.

        Each model's running requests come from its own status, taken one lock at a time and never the sampler's and a
        model's at once: `/metrics` takes a model's lock and then the sampler's, and the meter must not cross them."""
        sampler = getattr(self.router.shared, "telemetry", None)
        if sampler is None:
            return
        with sampler.lock:
            drawn = self.joules(sampler.now.get("gpus") or [])
        if drawn <= 0.0:
            return
        running = []                            # (its model, its status) for every request the engines are working on
        for svc in self.router.services:
            for replica in self.router.replicas_for(svc):
                with replica.status_lock:
                    running += [(replica, st) for st in replica.running_states()]
        if not running:
            return
        share = drawn / len(running)
        for _, st in running:
            st["energy_j"] = (st.get("energy_j") or 0.0) + share
