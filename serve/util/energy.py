"""The GPU energy of the work the server does, attributed to the requests that did it.

The hardware sampler integrates each card's measured draw once a second (`serve/util/telemetry.py`); this takes each
sample's joules and hands them to the requests the engine was working on while they were spent, split evenly because
one card answers several requests at once when the batch is full. A request's share rides its own status dict and
settles into the totals, the request's row and `/metrics` with it; seconds with nothing running belong to no request,
so an idle server attributes nothing. What a card drew in total, idle included, is its own figure: `energy_j` on each
hardware reading, independent of what anyone requested.

Attribution is a snapshot estimate, one sample at a time: the meter splits each sample's joules across the requests
running when it sampled, so a request that finished entirely between two samples is charged nothing, and a share
whose request settled or whose status dict the service reused for the next request between the sample and the
credit is dropped - those joules go unattributed rather than onto the wrong request. Each request's status carries
the generation it started under (`energy_gen`); a credit lands only on the generation the sample was drawn for.

Only the GPU's energy is attributed. The CPU, RAM, drives and the power supply's losses ride along with the
work but are treated as a constant overhead and charged to no request: naming them per request needs per-component
sensors most hosts do not expose, so that is future work. The console's Energy column and `/metrics` carry the same
caveat (`requests.energyGpuOnlyTitle`).
"""
from __future__ import annotations

import itertools

_generations = itertools.count(1)


def request_generation() -> int:
    """The stamp one request's status carries until the service hands that status to the next request."""
    return next(_generations)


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
        model's at once: `/metrics` takes a model's lock and then the sampler's, and the meter must not cross them.
        A request can settle, or its status dict be reused for the next one, between the snapshot here and the credit
        below; each carries its start's generation and the credit waits for the service's lock and checks it, so a
        share never lands on a request that did not run in the interval it pays for."""
        sampler = getattr(self.router.shared, "telemetry", None)
        if sampler is None:
            return
        with sampler.lock:
            drawn = self.joules(sampler.now.get("gpus") or [])
        if drawn <= 0.0:
            return
        running = []        # (its model, its status, its generation) for every request the engines are working on
        for svc in self.router.services:
            for replica in self.router.replicas_for(svc):
                with replica.status_lock:
                    running += [(replica, st, st.get("energy_gen")) for st in replica.running_states()]
        if not running:
            return
        share = drawn / len(running)
        for replica, st, gen in running:
            with replica.status_lock:           # the same lock the turnover re-stamps under
                if st.get("busy") and st.get("energy_gen") == gen:
                    st["energy_j"] = (st.get("energy_j") or 0.0) + share
