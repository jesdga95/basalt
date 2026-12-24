"""The GPU energy of the work the server does, attributed to the requests that did it.

The hardware sampler integrates each card's measured draw once a second (`serve/util/telemetry.py`); this takes each
card's joules of that sample and hands them to the requests running on the replica that holds that card, split evenly
because one card answers several requests at once when the batch is full. Joules never cross cards: a busy replica of
a pooled model does not pay for an idle sibling's card, two loaded models do not pay for each other, and a single
replica spanning cards (a peer expert tier, a numbered vision sidecar) pays for every card it holds. A request's share
rides its own status dict and settles into the totals, the request's row and `/metrics` with it; seconds with nothing
running belong to no request, so an idle server attributes nothing. What a card drew in total, idle included, is its
own figure: `energy_j` on each hardware reading, independent of what anyone requested.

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
    """Splits each card's joules of one hardware sample across the requests that ran on that card."""

    def __init__(self, router):
        self.router = router
        self.seen: dict[int, float] = {}        # each card's cumulative joules at the previous sample

    def joules(self, gpus: list[dict]) -> dict[int, float]:
        """What each card drew since the previous call, in joules, by card index. A card that says nothing about its
        draw (an integrated GPU) is left out; the first sample of a card only learns where it started - the sampler's
        own first reading states zero, so nothing the sampler measured is spent on that baseline - and one whose total
        moved back (its sampler restarted) only relearns where the card stands."""
        drawn = {}
        for g in gpus:
            index, now = g.get("index"), g.get("energy_j")
            if index is None or now is None:
                continue
            prev, self.seen[index] = self.seen.get(index), now
            if prev is not None and (joules := now - prev) > 0.0:
                drawn[index] = joules
        return drawn

    def tick(self) -> None:
        """Attribute one sample's worth of GPU energy, card by card. The sampler's tick, once a second.

        Each model's running requests come from its own status, taken one lock at a time and never the sampler's and a
        model's at once: `/metrics` takes a model's lock and then the sampler's, and the meter must not cross them.
        A request can settle, or its status dict be reused for the next one, between the snapshot here and the credit
        below; each carries its start's generation and the credit waits for the service's lock and checks it, so a
        share never lands on a request that did not run in the interval it pays for.

        A card's joules go only to the requests running on a replica that holds that card (`card_indices`): in a
        replica pool each replica draws from its own cards, so a busy replica is not charged for an idle sibling's,
        and a card nothing ran on spends its joules for nobody."""
        sampler = getattr(self.router.shared, "telemetry", None)
        if sampler is None:
            return
        with sampler.lock:
            drawn = self.joules(sampler.now.get("gpus") or [])
        running = []        # (its replica's cards, its replica, its status, its generation) for every request at work
        for svc in self.router.services:
            for replica in self.router.replicas_for(svc):
                cards = replica.card_indices()
                with replica.status_lock:
                    running += [(cards, replica, st, st.get("energy_gen")) for st in replica.running_states()]
        for index, joules in drawn.items():
            takers = [t for t in running if index in t[0]]
            if not takers:
                continue                        # nothing ran on this card: its seconds belong to no request
            share = joules / len(takers)
            for _, replica, st, gen in takers:
                with replica.status_lock:       # the same lock the turnover re-stamps under
                    if st.get("busy") and st.get("energy_gen") == gen:
                        st["energy_j"] = (st.get("energy_j") or 0.0) + share
