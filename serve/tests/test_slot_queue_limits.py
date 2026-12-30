"""The queue limits (max-queue, queue-timeout) for requests that wait for a slot of a loaded model, not only for a swap.

The router's clock is a fake one here: a request times out when the test moves the clock, never by the wall clock."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import socket
import threading
import unittest
from unittest import mock

from serve import handler
from serve.router import Router
from serve.tests.test_router import ROUTES, Base, SwapEngine


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def tick(self, seconds):
        self.now += seconds


def say(text):
    return {"messages": [{"role": "user", "content": text}]}


class SlotLimits(Base):
    NAMES = ("A",)
    MAX_QUEUE, TIMEOUT = 0, 0

    def make_router(self):
        router = Router(list(self.svcs.values()), max_queue=self.MAX_QUEUE, queue_timeout=self.TIMEOUT)
        router.clock = self.clock
        return router

    def setUp(self):
        self.clock = FakeClock()
        self.out = io.StringIO()
        patches = [mock.patch("builtins.print", lambda *a, **k: self.out.write(" ".join(map(str, a)) + "\n")),
                   mock.patch.object(handler, "TURN_POLL_S", 0.02),
                   mock.patch.object(SwapEngine, "reply_place", lambda *_a: contextlib.nullcontext())]     # it has no slots
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        super().setUp()

    def hold(self, name="A", n=1):
        """`n` requests for `name` run and hold their replies until the test releases them."""
        self.engines[name].release.clear()
        replies = {}
        threads = [self.chat_later(name, replies, f"run{i}") for i in range(n)]
        self.wait_until(lambda: self.engines[name].generating == n)
        return threads, replies

    def queue_up(self, name, replies, keys):
        """One request per key, each queued before the next is sent."""
        threads = []
        for key in keys:
            ahead = len(self.queued())
            threads.append(self.chat_later(name, replies, key, **say(key)))
            self.wait_until(lambda: len(self.queued()) == ahead + 1)
        return threads

    def raw(self, path, body, conn=None):
        c = conn or self.conn()
        try:
            c.request("POST", path, body=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            r = c.getresponse()
            return r.status, r.read().decode(), dict(r.getheaders())
        finally:
            c.close()

    def prometheus(self):
        c = self.conn()
        try:
            c.request("GET", "/metrics?format=prometheus")
            return c.getresponse().read().decode()
        finally:
            c.close()

    def prompts(self, name="A"):
        """The user text of each request the model generated for, in the order it started them."""
        out = []
        for ids, _ in self.engines[name].reply.requests:
            text = bytes(x & 255 for x in ids).decode(errors="replace")
            out.append(next((k for k in ("q1", "q2", "q3", "q4") if k in text), None))
        return out

    def finish(self, threads, name="A"):
        self.engines[name].release.set()
        for t in threads:
            t.join(10)
        self.assertFalse([t for t in threads if t.is_alive()], "a request hung")


class NoLimit(SlotLimits):
    def test_batch_capacity_belongs_to_the_whole_reply_between_passes(self):
        # A forced tool call stops generating after thinking, then starts another pass on the same HTTP turn.
        svc = self.svcs["A"]
        for slots in (1, 2):
            with self.subTest(slots=slots):
                self.engines["A"].batch = slots
                running = [self.router.join(svc, generation=True, forced=True) for _ in range(slots)]
                waiting = self.router.join(svc, generation=True)
                try:
                    for turn in running:
                        self.assertTrue(self.router.wait(turn, 5))
                    self.assertFalse(self.router.wait(waiting, 0))
                    self.assertEqual(self.queued(), ["A"])
                    self.router.leave(running.pop())
                    self.assertTrue(self.router.wait(waiting, 5))
                finally:
                    self.router.leave(waiting)
                    for turn in running:
                        self.router.leave(turn)

    def test_cancel_waiting_forced_call_restores_engine_admission(self):
        svc = self.svcs["A"]
        self.engines["A"].batch = 1
        first = self.router.join(svc, generation=True)
        forced = self.router.join(svc, generation=True, forced=True)
        last = self.router.join(svc, generation=True)
        try:
            self.assertTrue(self.router.wait(first, 5))
            self.assertFalse(self.router.wait(forced, 0))
            self.assertFalse(self.router.wait(last, 0))
            self.router.leave(forced)
            self.assertTrue(self.router.wait(last, 5))
        finally:
            self.router.leave(last)
            self.router.leave(forced)
            self.router.leave(first)

    def test_by_default_slot_waits_have_no_limit_and_stay_in_the_model(self):
        running, replies = self.hold()
        waiting = [self.chat_later("A", replies, f"w{i}") for i in range(4)]
        self.wait_until(lambda: self.svcs["A"].status["queued"] == 4)
        self.assertEqual(self.queued(), [])                    # no router place: the model's own single-stream FIFO
        self.finish(running + waiting)
        self.assertEqual({k: v[0] for k, v in replies.items()}, {"run0": 200, **{f"w{i}": 200 for i in range(4)}})
        self.assertEqual(self.router.refused, {"full": 0, "timeout": 0})
        self.assertNotIn("queue_limits", self.get("/v1/status")[1])
        self.assertNotIn("basalt_queue_refused_total", self.prometheus())


class SlotQueueFull(SlotLimits):
    MAX_QUEUE = 2

    def test_a_request_past_max_queue_waiting_for_a_slot_gets_429(self):
        running, replies = self.hold()
        waiting = self.queue_up("A", replies, ["q1", "q2"])
        status, text, headers = self.raw("/v1/chat/completions", {**ROUTES["/v1/chat/completions"], "model": "A"})
        self.assertEqual((status, headers.get("Retry-After")), (429, "5"))
        self.assertEqual(json.loads(text)["error"]["code"], "rate_limit_exceeded")
        status, text, headers = self.raw("/v1/messages", {**ROUTES["/v1/messages"], "model": "A", "stream": True})
        body = json.loads(text)
        self.assertEqual((status, headers.get("Retry-After"), body["error"]["type"]), (429, "5", "rate_limit_error"))
        self.assertEqual(self.router.refused, {"full": 2, "timeout": 0})
        self.assertIn("[server] queue    full: A refused, 2 waiting (max-queue)", self.out.getvalue())
        self.assertEqual(self.get("/v1/status")[1]["queue_limits"],
                         {"max": 2, "timeout_s": None, "waiting": 2, "refused": {"full": 2, "timeout": 0}})
        self.finish(running + waiting)
        self.assertEqual({k: v[0] for k, v in replies.items()}, {"run0": 200, "q1": 200, "q2": 200})
        self.assertEqual(self.prompts(), [None, "q1", "q2"])
        self.assertIn('basalt_queue_refused_total{reason="full"} 2', self.prometheus())
        self.assertEqual(self.get("/v1/status")[1]["queue_limits"]["waiting"], 0)

    def test_a_client_that_leaves_while_waiting_for_a_slot_gives_its_place_up(self):
        running, replies = self.hold()
        waiting = self.queue_up("A", replies, ["q1"])
        gone = socket.create_connection(("127.0.0.1", self.port))
        body = json.dumps({**ROUTES["/v1/chat/completions"], "model": "A", **say("q2")}).encode()
        gone.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        self.wait_until(lambda: len(self.queued()) == 2)
        gone.close()
        self.wait_until(lambda: len(self.queued()) == 1)       # q2 left; q1 keeps its place
        waiting += self.queue_up("A", replies, ["q3"])
        self.finish(running + waiting)
        self.assertEqual(self.prompts(), [None, "q1", "q3"])
        self.assertEqual(self.router.refused, {"full": 0, "timeout": 0})


class SlotOrder(SlotLimits):
    MAX_QUEUE = 10

    def test_the_slot_line_is_first_come_first_served(self):
        running, replies = self.hold()
        waiting = self.queue_up("A", replies, ["q1", "q2", "q3"])
        self.finish(running + waiting)
        self.assertEqual(self.prompts(), [None, "q1", "q2", "q3"])
        self.assertEqual({k: v[0] for k, v in replies.items()}, {"run0": 200, "q1": 200, "q2": 200, "q3": 200})
        self.assertEqual(self.router.refused, {"full": 0, "timeout": 0})


class SlotQueueTimeout(SlotLimits):
    TIMEOUT = 30

    def test_a_wait_for_a_slot_past_the_timeout_gets_503(self):
        running, replies = self.hold()
        result = {}
        waiter = threading.Thread(target=lambda: result.update(
            r=self.raw("/v1/chat/completions", {**ROUTES["/v1/chat/completions"], "model": "A"})), daemon=True)
        waiter.start()
        self.wait_until(lambda: self.queued() == ["A"])
        self.clock.tick(29)
        self.assertEqual(self.queued(), ["A"])                  # not yet
        self.clock.tick(1)
        waiter.join(10)
        status, text, headers = result["r"]
        self.assertEqual((status, headers.get("Retry-After")), (503, "5"))
        self.assertEqual(json.loads(text)["error"]["code"], "queue_timeout")
        self.assertEqual(self.queued(), [])
        self.assertEqual(self.router.refused, {"full": 0, "timeout": 1})
        self.assertIn("[server] queue    timeout: A waited 30 s (queue-timeout), answered 503", self.out.getvalue())
        self.finish(running)
        self.assertEqual(replies["run0"][0], 200)               # the running request is not touched
        self.assertEqual(len(self.engines["A"].reply.requests), 1)
        self.assertIn('basalt_queue_refused_total{reason="timeout"} 1', self.prometheus())

    def test_a_stream_waiting_for_a_slot_ends_with_an_error_event(self):
        running, _ = self.hold()
        with mock.patch.object(handler, "QUEUE_BEAT_S", 0):
            for path, marker in (("/v1/chat/completions", 'data: {"error"'), ("/v1/messages", "event: error")):
                c = self.conn()
                c.request("POST", path, body=json.dumps({**ROUTES[path], "model": "A", "stream": True}).encode(),
                          headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
                r = c.getresponse()                             # the headers come with its first keep-alive
                self.assertEqual(r.status, 200)
                self.assertEqual(self.queued(), ["A"])
                self.clock.tick(30)
                text = r.read().decode()
                c.close()
                self.assertIn(": keep-alive", text)
                self.assertIn(marker, text)
                self.assertIn("queue-timeout", text)
        self.assertIn('"overloaded_error"', text)
        self.assertEqual(self.router.refused, {"full": 0, "timeout": 2})
        self.finish(running)


class SeveralSlots(SlotLimits):
    MAX_QUEUE = 1

    def setUp(self):
        super().setUp()
        self.engines["A"].batch = 2                             # --max-running 2

    def test_two_slots_run_two_and_queue_past_them(self):
        running, replies = self.hold(n=2)
        self.assertEqual(self.queued(), [])
        waiting = self.queue_up("A", replies, ["q1"])
        self.assertEqual(self.raw("/v1/chat/completions", {**ROUTES["/v1/chat/completions"], "model": "A"})[0], 429)
        self.finish(running + waiting)
        self.assertEqual({k: v[0] for k, v in replies.items()}, {"run0": 200, "run1": 200, "q1": 200})
        self.assertEqual(self.router.refused, {"full": 1, "timeout": 0})


class SwapThenSlot(SlotLimits):
    NAMES = ("A", "B")
    TIMEOUT = 30

    def test_a_wait_for_a_swap_then_a_slot_is_one_wait_timed_from_arrival(self):
        running, replies = self.hold("A")
        self.engines["B"].release.clear()
        b = self.queue_up("B", replies, ["q1", "q2"])          # both wait for the swap
        self.clock.tick(20)
        self.engines["A"].release.set()                         # A finishes: B loads, q1 takes its slot, q2 waits
        running[0].join(10)
        self.wait_until(lambda: self.engines["B"].generating == 1)
        self.assertEqual(self.queued(), ["B"])
        self.clock.tick(10)                                     # 30 s since q2 arrived, 10 of them for the slot
        b[1].join(10)
        self.assertEqual(replies["q2"][0], 503)
        self.assertEqual(self.router.refused, {"full": 0, "timeout": 1})
        self.finish(b[:1], "B")
        self.assertEqual(replies["q1"][0], 200)


if __name__ == "__main__":
    unittest.main()
