"""A request's wait for its turn: the VRAM resize queue and the single-stream FIFO, with keep-alives."""
from __future__ import annotations

import time

from serve.service_core import QUEUE_BEAT_S


class ServiceTurn:
    """Service's queue: where a request waits until the engine is its own."""

    def _vram_gate(self, cancel):
        """A request waits here while a resize is queued, with keep-alives; False when it was cancelled."""
        while True:
            with self.vram_cv:
                if self.vram_queued is None:
                    return True
                self.vram_cv.wait(timeout=QUEUE_BEAT_S)
                if self.vram_queued is None:
                    return True
            if cancel.is_set():
                return False
            yield "ping", None

    def _unqueue(self, wait_key) -> None:
        """The request is no longer waiting."""
        with self.status_lock:
            self.status["queued"] -= 1
            self.waiting.pop(id(wait_key), None)

    def _take_fifo(self, ticket, timeout: float) -> bool:
        """The FIFO, for the first request in line only; False when it did not come within `timeout` seconds. One that
        got the lock as a more urgent request joined gives it back."""
        end = time.monotonic() + timeout
        while True:
            with self.turn_cv:
                if not self.turn_cv.wait_for(lambda: self.turns.may_go(ticket), max(0.0, end - time.monotonic())):
                    return False
            if not self.fifo.acquire(timeout=max(0.0, end - time.monotonic())):
                return False
            with self.turn_cv:
                if self.turns.may_go(ticket):
                    return True
            self.fifo.release()

    def _wait_turn(self, cancel, wait_key, turn, priority: int = 0):
        """Wait for the request's turn, by `priority`, then arrival, yielding ("ping", None) keep-alives; the FIFO's
        release is registered on `turn`.
        False when it was cancelled while queued (already unqueued, `turn` closed)."""
        try:
            open_gate = yield from self._vram_gate(cancel)   # a queued VRAM resize goes first
        except BaseException:                        # the consumer closed us at a ping: no longer queued
            self._unqueue(wait_key)
            raise
        if not open_gate:                            # cancelled while queued
            self._unqueue(wait_key)
            return False
        if getattr(self.engine, "batch", 0):         # batch slots run requests concurrently, so no fifo
            return True
        # A request waiting for the single turn sends a keep-alive now and then, so a client with a stream idle
        # timeout does not abort a healthy queued request; one that left while queued gives its place up.
        got = False
        with self.turn_cv:
            ticket = self.turns.join(priority=priority)
        try:
            while not got and not cancel.is_set():
                got = self._take_fifo(ticket, QUEUE_BEAT_S)
                if got:
                    turn.callback(self.fifo.release)
                elif cancel.is_set():
                    break
                else:
                    yield "ping", None
        except BaseException:                        # the consumer closed us at a ping: no longer queued
            self._unqueue(wait_key)
            raise
        finally:
            with self.turn_cv:
                self.turns.leave(ticket)
                self.turn_cv.notify_all()
        if not got or cancel.is_set():
            turn.close()                             # cancellation may win while the FIFO is acquired
            self._unqueue(wait_key)
            return False
        return True
