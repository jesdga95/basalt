"""The dynamic GPU pool over HTTP: detach, attach, promote, a zero-downtime rolling upgrade, the dynamic-pack
security gate, cross-dialect rebinding, multi-model cards and the routes' own guards. Every engine is a fake
process engine and every server is on port 0: no GPU and no fixed port is touched."""
from __future__ import annotations

import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from serve import handler
from serve.engine.errors import EngineDied, EngineStartError
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.models.qwen import Qwen
from serve.router import Router
from serve.router_pool import REPLICA_ACTIVE, REPLICA_DETACHED, REPLICA_DRAINING, REPLICA_FAILED, REPLICA_LOADING, REPLICA_STAGED
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
MSGS = [{"role": "user", "content": "hi"}]
V1 = "/packs/M_v1.basalt"
V2 = "/packs/M_v2.basalt"
TOOLS = [{"type": "function", "function": {"name": "search", "description": "search the web",
                                           "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]


class OtherDialect(Qwen):
    """A dialect whose forced call opens differently, to prove the chat route rebinds after the turn."""

    def forced_opening(self, name):
        return "<call " + (name or "any") + ">"


class PoolEngine(ProcessEngine):
    """A process engine without the process: starts and ends are recorded in `log`; replies come from the mock engine,
    holding each one back until `release` is set. Sleep and wake are recorded too."""
    takes_text = False

    def __init__(self, tok, name, log, model_path=None, reply=None):
        self.name, self.events = name, log
        self.reply = MockEngine(tok, reply or f"Thinking.</think>answer of {name}", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.asleep, self.unloaded, self.progress, self.restore_s = False, True, None, 0.0
        self.up, self.fail, self.batch = False, None, 0
        self.load_status = {}
        self.model_path = model_path
        self.parked = None
        self.gate = threading.Event()                   # a start waits for it when `hold_start`
        self.hold_start = False
        self.release = threading.Event()
        self.release.set()
        self.quit = threading.Event()
        self.generating = 0
        self.prompts = []                               # the ids of every request that reached this engine

    def alive(self):
        return self.up

    def can_sleep(self):
        return True

    def restart(self, tries=3):
        self.events.append(("start", self.name))
        self.load_status = {"percent": 42}
        if self.hold_start:
            self.gate.wait(10)
        if self.fail:
            raise EngineStartError(self.fail, None)
        self.up, self.unloaded, self.asleep = True, False, False

    def unload(self):
        self.events.append(("end", self.name))
        self.up, self.unloaded, self.asleep = False, True, False
    def vram(self, reserve_mib):
        self.events.append(("vram", self.name, reserve_mib))
        return {"vram_free_mib": 10000}

    def sleep(self, ram_check=None, timeout=120.0):
        self.events.append(("sleep", self.name))
        self.asleep = True
        return {}

    def wake(self, timeout=120.0, vram_check=None):
        self.events.append(("wake", self.name))
        self.asleep = False
        return {}

    def discard(self):
        self.events.append(("discard", self.name))
        self.up, self.asleep = False, False

    def generate(self, *args, **kwargs):
        if not self.up:
            raise EngineDied("the wrong engine was used")
        self.events.append(("gen", self.name))
        if args:
            self.prompts.append(list(args[0]))
        self.generating += 1
        try:
            while not self.release.wait(0.02):
                if self.quit.is_set():
                    return
                yield None
            yield from self.reply.generate(*args, **kwargs)
        finally:
            self.generating -= 1
            self.events.append(("done", self.name))


class PoolBase(unittest.TestCase):
    """One model, two replicas on GPUs 0 and 1, behind a real server on an ephemeral port."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.events = []
        self.built = []                                 # every pool_builder call, in order
        self.stage_fail = False
        self.e0 = PoolEngine(self.tok, "A-g0", self.events, model_path=V1)
        self.e1 = PoolEngine(self.tok, "A-g1", self.events, model_path=V1)
        self.primary = Service(self.e0, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
        self.replica = Service(self.e1, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
        self.primary.gpu_index, self.replica.gpu_index = 0, 1
        self.primary.gpu_indices, self.replica.gpu_indices = [0], [1]
        self.replica.share_model_state(self.primary)
        self.router = self.make_router()
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def make_router(self, **kw):
        return Router([self.primary], pools={self.primary: [self.primary, self.replica]}, **kw)

    def tearDown(self):
        for e in (self.e0, self.e1):
            e.release.set()
            e.gate.set()
            e.quit.set()
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()

    # -- helpers ------------------------------------------------------------------------------------
    def serve_inline(self, router):
        """Serve `router` in place of the setUp one (a second model, or another dialect's replica)."""
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()
        for s in (self.primary, self.replica):     # the stop above set their shutdown flags; the new router reuses them
            s.stopping.clear()
        self.httpd = serve(router, port=0)
        self.port = self.httpd.server_address[1]
        self.addCleanup(router.stop)
        return router

    def builder(self, primary, gpu, pack, generation, ram_share):
        engine = PoolEngine(self.tok, f"A-g{gpu}-v{generation}", self.events, model_path=pack)
        if self.stage_fail:
            engine.fail = "stage boom"
        svc = Service(engine, self.tok, primary.template, model_name=primary.model)
        svc.gpu_index, svc.gpu_indices = gpu, [gpu]
        svc.share_model_state(primary)
        self.built.append({"gpu": gpu, "pack": pack, "generation": generation, "ram_share": ram_share,
                           "svc": svc, "engine": engine})
        return svc

    def load_all(self):
        self.router.load(self.primary)

    def conn(self, timeout=30):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def post(self, path, body, headers=None):
        c = self.conn()
        try:
            head = {"Content-Type": "application/json"}
            if headers:
                head.update(headers)
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            c.request("POST", path, body=raw, headers=head)
            r = c.getresponse()
            return r.status, json.loads(r.read().decode() or b"null")
        finally:
            c.close()

    def get(self, path):
        c = self.conn()
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, json.loads(r.read().decode() or b"null"), dict(r.getheaders())
        finally:
            c.close()

    def chat(self, name, **fields):
        return self.post("/v1/chat/completions", {"messages": MSGS, "max_tokens": 128, "model": name, **fields})

    def chat_later(self, name, out=None, key=None, **fields):
        def run():
            result = self.chat(name, **fields)
            if out is not None:
                out[key if key is not None else name] = result
        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t

    def wait_until(self, what, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            if what():
                return
            time.sleep(0.01)
        self.fail(f"not reached; events {self.events}")

    def states(self):
        return {r["gpu"]: r["state"] for r in self.router.pool_status(self.primary)["replicas"]}

    def content(self, body):
        return body["choices"][0]["message"]["content"]


class InitialPool(PoolBase):
    def test_get_pool_reports_both_gpus_active(self):
        self.load_all()
        status, body, _ = self.get("/v1/pool")
        self.assertEqual(status, 200)
        self.assertEqual(list(body), ["pools"])          # the list route answers every pool, never one directly
        self.assertEqual(len(body["pools"]), 1)
        pool = body["pools"][0]
        self.assertEqual(pool["model"], "A")
        self.assertEqual(pool["generation"], 1)
        self.assertEqual(pool["pack"], V1)
        self.assertEqual([r["gpu"] for r in pool["replicas"]], [0, 1])
        for row in pool["replicas"]:
            self.assertEqual(row["state"], REPLICA_ACTIVE)
            self.assertEqual(row["in_flight"], 0)
            self.assertTrue(row["loaded"])
            self.assertFalse(row["asleep"])
            self.assertEqual(row["pack"], V1)
            self.assertEqual(row["generation"], 1)
            self.assertEqual(row["slots"], 1)
            self.assertIsNone(row["error"])
        status, by_name, _ = self.get("/v1/pool?model=A")   # the named route answers that one pool directly
        self.assertEqual((status, by_name), (200, pool))
        status, every, _ = self.get("/v1/pool?model=NOPE")
        self.assertEqual(status, 404)

    def test_get_pool_lists_all_pools(self):
        e0 = PoolEngine(self.tok, "A-g0", self.events, model_path=V1)
        e1 = PoolEngine(self.tok, "A-g1", self.events, model_path=V1)
        e2 = PoolEngine(self.tok, "B-g2", self.events, model_path="/packs/B.basalt")
        e3 = PoolEngine(self.tok, "B-g3", self.events, model_path="/packs/B.basalt")
        for e in (e0, e1, e2, e3):
            self.addCleanup(e.release.set)
            self.addCleanup(e.gate.set)
            self.addCleanup(e.quit.set)
        p = Service(e0, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
        r = Service(e1, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
        b = Service(e2, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="B")
        b2 = Service(e3, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="B")
        p.gpu_index, p.gpu_indices = 0, [0]
        r.gpu_index, r.gpu_indices = 1, [1]
        b.gpu_index, b.gpu_indices = 2, [2]
        b2.gpu_index, b2.gpu_indices = 3, [3]
        r.share_model_state(p)
        b2.share_model_state(b)
        router = self.serve_inline(Router([p, b], pools={p: [p, r], b: [b, b2]}, max_loaded=2))
        router.load(p)
        router.load(b)
        status, body, _ = self.get("/v1/pool")
        self.assertEqual(status, 200)
        by_model = {pool["model"]: pool for pool in body["pools"]}
        self.assertEqual(sorted(by_model), ["A", "B"])
        self.assertEqual([row["gpu"] for row in by_model["A"]["replicas"]], [0, 1])
        self.assertEqual([row["gpu"] for row in by_model["B"]["replicas"]], [2, 3])
        status, only_b, _ = self.get("/v1/pool?model=B")
        self.assertEqual(status, 200)
        self.assertEqual(only_b["model"], "B")
        self.assertEqual([row["gpu"] for row in only_b["replicas"]], [2, 3])


class DetachGpu1(PoolBase):
    def test_detach_gpu1_with_inflight_spills_to_gpu0(self):
        self.load_all()
        self.e0.batch = self.e1.batch = 2      # two requests may generate at once on one replica
        self.e0.release.clear()
        self.e1.release.clear()
        out = {}
        r0 = self.chat_later("A", out, "r0", session_id="s0")
        self.wait_until(lambda: self.e0.generating == 1)
        r1 = self.chat_later("A", out, "r1", session_id="s1")
        self.wait_until(lambda: self.e1.generating == 1)
        code, body = self.post("/v1/pool/detach", {"gpu": 1, "wait": False})
        self.assertEqual(code, 202)
        self.assertEqual(body["status"], "draining")
        self.assertEqual(body["gpu"], 1)
        self.assertEqual(body["in_flight"], 1)
        self.assertEqual(body["pool"]["replicas"][1]["state"], REPLICA_DRAINING)
        # a new session-affine request spills to GPU 0 while GPU 1 still serves its held request
        r2 = self.chat_later("A", out, "r2", session_id="s2")
        self.wait_until(lambda: self.e0.generating == 2)
        self.assertEqual(self.e1.generating, 1)
        self.e0.release.set()
        self.e1.release.set()
        for t in (r0, r1, r2):
            t.join(10)
        self.assertEqual([out[k][0] for k in ("r0", "r1", "r2")], [200, 200, 200])
        self.assertIn("answer of A-g0", self.content(out["r2"][1]))
        self.wait_until(lambda: self.states()[1] == REPLICA_DETACHED)
        self.assertFalse(self.e1.alive())
        # GPU 1 finished its request before its engine ended, and its affinity is gone
        self.assertLess(self.events.index(("done", "A-g1")), self.events.index(("end", "A-g1")))
        self.assertEqual(len(self.router.pool_prefixes[self.replica]), 0)
        self.assertEqual(self.router.cards(self.primary), frozenset({0}))


class DetachPrimary(PoolBase):
    def test_detach_gpu0_keeps_gpu1_serving(self):
        self.load_all()
        code, body = self.post("/v1/pool/detach", {"gpu": 0})
        self.assertEqual((code, body["status"]), (200, "detached"))
        self.assertFalse(self.e0.alive())
        self.assertEqual(self.states(), {0: REPLICA_DETACHED, 1: REPLICA_ACTIVE})
        code, body = self.chat("A")
        self.assertEqual(code, 200, body)
        self.assertIn("answer of A-g1", self.content(body))
        status, st, _ = self.get("/v1/status")
        self.assertEqual(status, 200)
        self.assertTrue(st["loaded"])
        self.assertFalse(st["loading"])
        self.assertGreaterEqual(st["concurrency"]["serving"], 1)
        self.assertEqual({r["gpu"]: r["state"] for r in st["pool"]["replicas"]},
                         {0: REPLICA_DETACHED, 1: REPLICA_ACTIVE})
        status, m, _ = self.get("/metrics?model=A")
        self.assertEqual(status, 200)
        self.assertEqual([r["gpu"] for r in m["replicas"]], [1])   # the detached replica drops out of the report
        self.assertNotEqual(m["live"]["state"], "unloaded")
        status, slots, _ = self.get("/slots")
        self.assertEqual(status, 200)
        self.assertIsInstance(slots, list)


class LastGpu(PoolBase):
    def test_last_gpu_needs_force(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        code, body = self.post("/v1/pool/detach", {"gpu": 0})
        self.assertEqual(code, 409)
        self.assertEqual(self.states()[0], REPLICA_ACTIVE)        # refused: the card stays in the pool
        code, body = self.post("/v1/pool/detach", {"gpu": 0, "force": True})
        self.assertEqual((code, body["status"]), (200, "detached"))
        self.assertEqual(self.states(), {0: REPLICA_DETACHED, 1: REPLICA_DETACHED})
        self.assertFalse(self.e0.alive())


class AsyncDetach(PoolBase):
    def test_async_detach_drains_then_detaches(self):
        self.load_all()
        self.e0.release.clear()
        self.e1.release.clear()
        out = {}
        r0 = self.chat_later("A", out, "g0", session_id="a0")
        self.wait_until(lambda: self.e0.generating == 1)
        r1 = self.chat_later("A", out, "g1", session_id="a1")
        self.wait_until(lambda: self.e1.generating == 1)
        code, body = self.post("/v1/pool/detach", {"gpu": 1, "wait": False})
        self.assertEqual((code, body["status"]), (202, "draining"))
        self.assertEqual(self.states()[1], REPLICA_DRAINING)
        self.e1.release.set()
        r1.join(10)
        self.assertEqual(out["g1"][0], 200)
        self.wait_until(lambda: self.states()[1] == REPLICA_DETACHED)
        self.assertFalse(self.e1.alive())
        self.e0.release.set()
        r0.join(10)

    def test_drain_timeout_reverts_to_active(self):
        self.load_all()
        self.e0.release.clear()
        self.e1.release.clear()
        out = {}
        r0 = self.chat_later("A", out, "g0", session_id="t0")
        self.wait_until(lambda: self.e0.generating == 1)
        r1 = self.chat_later("A", out, "g1", session_id="t1")
        self.wait_until(lambda: self.e1.generating == 1)
        code, body = self.post("/v1/pool/detach", {"gpu": 1, "timeout_s": 0.05})
        self.assertEqual(code, 504)
        self.assertIn("drain timed out", body["error"]["message"])
        self.assertEqual(self.states()[1], REPLICA_ACTIVE)        # the timeout reverts the state
        self.e0.release.set()
        self.e1.release.set()
        r0.join(10)
        r1.join(10)
        self.assertEqual((out["g0"][0], out["g1"][0]), (200, 200))

    def test_unexpected_teardown_failure_marks_replica_failed(self):
        self.load_all()

        def boom():
            raise RuntimeError("teardown boom")

        orig_unload = self.e1.unload
        self.e1.unload = boom                          # the engine refuses to end: an unexpected teardown failure
        code, body = self.post("/v1/pool/detach", {"gpu": 1, "wait": False})
        self.assertEqual((code, body["status"]), (202, "draining"))
        self.wait_until(lambda: self.states()[1] != REPLICA_DRAINING)
        self.assertEqual(self.states()[1], REPLICA_FAILED)   # a failed teardown never leaves the slot draining
        status, pool, _ = self.get("/v1/pool?model=A")
        self.assertEqual(status, 200)
        row = next(r for r in pool["replicas"] if r["gpu"] == 1)
        self.assertIn("teardown boom", row["error"])
        self.e1.unload = orig_unload                   # attach must exercise cleaning up and reloading, not re-triggering the teardown failure
        code, body = self.post("/v1/pool/attach", {"gpu": 1})   # the failed slot recovers on attach
        self.assertEqual((code, body["status"]), (200, REPLICA_ACTIVE))
        self.assertEqual(self.states()[1], REPLICA_ACTIVE)


class SleepDetach(PoolBase):
    def test_sleep_detach_and_wake_reattach(self):
        self.load_all()
        code, body = self.post("/v1/pool/detach", {"gpu": 1, "sleep": True})
        self.assertEqual((code, body["status"]), (200, "detached"))
        self.assertTrue(self.e1.asleep)
        self.assertTrue(self.replica.external_sleep)
        self.assertTrue(self.router.replica_meta[self.replica]["sleep_detached"])
        self.assertEqual(self.states()[1], REPLICA_DETACHED)
        code, body = self.post("/v1/pool/attach", {"gpu": 1})
        self.assertEqual((code, body["status"]), (200, REPLICA_ACTIVE))
        self.assertFalse(self.e1.asleep)
        self.assertFalse(self.replica.external_sleep)
        self.assertEqual(self.states()[1], REPLICA_ACTIVE)
        # and it serves again beside GPU 0
        self.e0.release.clear()
        self.e1.release.clear()
        out = {}
        r0 = self.chat_later("A", out, "z0", session_id="z0")
        self.wait_until(lambda: self.e0.generating == 1)
        r1 = self.chat_later("A", out, "z1", session_id="z1")
        self.wait_until(lambda: self.e1.generating == 1)
        self.e0.release.set()
        self.e1.release.set()
        r0.join(10)
        r1.join(10)
        self.assertIn("answer of A-g1", self.content(out["z1"][1]))

    def test_all_detached_reports_unloaded(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0, "sleep": True})[0], 200)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1, "force": True})[0], 200)
        self.assertEqual(self.states(), {0: REPLICA_DETACHED, 1: REPLICA_DETACHED})
        # no claimed replica left: every report is the unloaded shell, never the sleep-detached GPU 0's live metrics
        status, m, _ = self.get("/metrics?model=A")
        self.assertEqual(status, 200)
        self.assertEqual(m["replicas"], [])
        self.assertEqual(m["live"]["state"], "unloaded")
        self.assertEqual(m["live"]["slots"]["total"], 0)
        self.assertIsNone(m["live"]["load"])
        status, st, _ = self.get("/v1/status")
        self.assertEqual(status, 200)
        self.assertFalse(st["loaded"])
        self.assertFalse(st["loading"])
        self.assertFalse(st["asleep"])
        for key in ("serving", "requested", "running", "queued", "preempted"):
            self.assertEqual(st["concurrency"][key], 0)
        extra = self.router.telemetry_extra()
        self.assertEqual(extra["tok_s"], 0.0)
        self.assertEqual(extra["prefill_tok_s_mean"], 0.0)
        self.assertEqual(extra["slot_tok_s"], [])

    def test_sleep_detached_gpu0_reports_from_gpu1_only(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0, "sleep": True})[0], 200)
        self.assertTrue(self.e0.asleep)
        status, m, _ = self.get("/metrics?model=A")
        self.assertEqual(status, 200)
        self.assertEqual([r["gpu"] for r in m["replicas"]], [1])   # only the live replica is reported
        self.assertNotEqual(m["live"]["state"], "unloaded")
        status, st, _ = self.get("/v1/status")
        self.assertEqual(status, 200)
        self.assertTrue(st["loaded"])
        self.assertEqual({r["gpu"]: r["state"] for r in st["pool"]["replicas"]},
                         {0: REPLICA_DETACHED, 1: REPLICA_ACTIVE})
        code, body = self.chat("A")
        self.assertEqual(code, 200, body)
        self.assertIn("answer of A-g1", self.content(body))


class VramSymmetry(PoolBase):
    """POST /v1/vram touches only the pool's claimed replicas: a detached or retired card is never asked."""

    def vram_calls(self, name):
        return [e for e in self.events if e[0] == "vram" and e[1] == name]

    def test_detached_gpu_is_not_asked(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0})[0], 200)
        code, body = self.post("/v1/vram", {"reserve_mib": 2048})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(self.vram_calls("A-g0"), [])        # the detached card is never asked
        self.assertEqual(len(self.vram_calls("A-g1")), 1)    # the live replica is asked once

    def test_retired_replica_is_not_asked(self):
        self.router.pool_builder = self.builder
        self.router.allow_dynamic_models = True
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0})[0], 200)
        code, body = self.post("/v1/pool/attach", {"gpu": 0, "pack": V2, "stage": True})
        self.assertEqual((code, body["status"]), (200, REPLICA_STAGED))
        code, body = self.post("/v1/vram", {"reserve_mib": 2048})
        self.assertEqual(code, 200)
        self.assertEqual(self.vram_calls("A-g0"), [])         # the retired engine is never asked
        self.assertEqual(len(self.vram_calls("A-g0-v2")), 1)  # the new GPU 0 is asked once
        self.assertEqual(len(self.vram_calls("A-g1")), 1)     # and so is GPU 1

    def test_all_detached_is_not_loaded(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0, "force": True})[0], 200)
        code, body = self.post("/v1/vram", {"reserve_mib": 2048})
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "not loaded")
        self.assertEqual(body["replicas"], [])
        self.assertEqual(self.vram_calls("A-g0"), [])
        self.assertEqual(self.vram_calls("A-g1"), [])


class SamePackReattach(PoolBase):
    def test_reattach_reloads_and_resumes_dual_routing(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        self.assertFalse(self.e1.alive())
        code, body = self.post("/v1/pool/attach", {"gpu": 1})
        self.assertEqual((code, body["status"]), (200, REPLICA_ACTIVE))
        self.assertTrue(self.e1.alive())
        self.assertEqual(self.router.pool_pack[self.primary], V1)
        self.e0.release.clear()
        self.e1.release.clear()
        out = {}
        r0 = self.chat_later("A", out, "d0", session_id="y0")
        self.wait_until(lambda: self.e0.generating == 1)
        r1 = self.chat_later("A", out, "d1", session_id="y1")
        self.wait_until(lambda: self.e1.generating == 1)
        self.e0.release.set()
        self.e1.release.set()
        r0.join(10)
        r1.join(10)
        self.assertEqual((out["d0"][0], out["d1"][0]), (200, 200))


class SecurityGate(PoolBase):
    def test_pack_denied_without_allow(self):
        self.router.pool_builder = self.builder
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2})
        self.assertEqual(code, 403)
        self.assertIn("not permitted", body["error"]["message"])
        self.assertEqual(self.states()[1], REPLICA_DETACHED)      # refused before any state change

    def test_dir_pack_allowed_and_traversal_denied(self):
        with tempfile.TemporaryDirectory() as d:
            self.router.dynamic_model_dirs = (d,)
            self.router.pool_builder = self.builder
            self.load_all()
            self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
            outside = Path(d) / ".." / "outside.basalt"
            code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": str(outside)})
            self.assertEqual(code, 403)
            inside = str(Path(d) / "m2.basalt")
            code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": inside})
            self.assertEqual((code, body["status"]), (200, REPLICA_STAGED))
            self.assertEqual(self.built[-1]["pack"], os.path.realpath(inside))

    def test_allow_takes_any_pack(self):
        self.router.allow_dynamic_models = True
        self.router.pool_builder = self.builder
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": "/nowhere/at/all.basalt"})
        self.assertEqual((code, body["status"]), (200, REPLICA_STAGED))
        self.assertEqual(self.built[-1]["pack"], "/nowhere/at/all.basalt")


class FailedStage(PoolBase):
    def test_failed_stage_leaves_gpu0_serving_v1(self):
        self.router.pool_builder = self.builder
        self.router.allow_dynamic_models = True
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        self.stage_fail = True
        code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2, "stage": True})
        self.assertEqual(code, 503)
        self.assertEqual(self.states()[1], REPLICA_FAILED)
        self.assertEqual(self.router.replica_meta[self.replica]["error"], "stage boom")
        code, body = self.chat("A")                               # GPU 0 is untouched and still serves M_v1
        self.assertEqual(code, 200, body)
        self.assertIn("answer of A-g0", self.content(body))
        self.stage_fail = False
        code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2, "stage": True})
        self.assertEqual((code, body["status"]), (200, REPLICA_STAGED))   # the slot recovers on retry


class RollingUpgrade(PoolBase):
    def test_zero_downtime_roll_to_v2(self):
        self.router.pool_builder = self.builder
        self.router.allow_dynamic_models = True
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2, "stage": True})
        self.assertEqual((code, body["status"]), (200, REPLICA_STAGED))
        rs_v2 = self.built[-1]["ram_share"]
        self.assertTrue(rs_v2.startswith(f"pool-{os.getpid()}-g2-"))
        # attach replaced self.replica with the candidate, so the pool's ram share is read off the primary
        self.assertIsNotNone(rs_v2)
        self.assertNotEqual(rs_v2, self.router.replica_meta[self.primary]["ram_share"])
        self.assertIsNone(self.router.pool_ram_share[self.primary])
        # hold an M_v1 request on GPU 0 and run background traffic through the upgrade
        self.e0.release.clear()
        out = {}
        held = self.chat_later("A", out, "held", session_id="roll-hold")
        self.wait_until(lambda: self.e0.generating == 1)
        stop, bg = threading.Event(), []

        def traffic():
            while not stop.is_set():
                bg.append(self.chat("A"))

        res = {}

        def promote():
            res["r"] = self.post("/v1/pool/promote", {"gpu": 1, "roll": True})

        pt = threading.Thread(target=promote, daemon=True)
        pt.start()
        self.wait_until(lambda: self.states() == {0: REPLICA_DRAINING, 1: REPLICA_ACTIVE})
        th = threading.Thread(target=traffic, daemon=True)
        th.start()
        self.wait_until(lambda: len(bg) >= 2)
        try:
            code, body = self.chat("A")                           # during the drain: straight to GPU 1's M_v2
            self.assertEqual(code, 200, body)
            self.assertIn("answer of A-g1-v2", self.content(body))
        finally:
            self.e0.release.set()                                 # the in-flight M_v1 request may finish now
            held.join(10)
            pt.join(30)
            stop.set()
            th.join(10)
        code, body = res["r"]
        self.assertEqual(code, 200, body)
        self.assertEqual(body["status"], "promoted")
        self.assertEqual(body["generation"], 2)
        self.assertEqual(body["rolled"], [0])
        self.assertEqual(body["failed"], {})
        # GPU 0 rejoined on M_v2 with GPU 1's ram share; the primary keeps its identity
        self.assertEqual(self.states(), {0: REPLICA_ACTIVE, 1: REPLICA_ACTIVE})
        g0 = self.router.pools[self.primary][0]
        self.assertIsNot(g0, self.primary)
        self.assertIs(self.router.primary[g0], self.primary)
        self.assertEqual(self.router.replica_meta[g0]["pack"], V2)
        self.assertEqual(self.router.replica_meta[g0]["ram_share"], rs_v2)
        self.assertEqual(self.router.pool_pack[self.primary], V2)
        self.assertEqual(self.router.pool_ram_share[self.primary], rs_v2)
        self.assertEqual(self.router.pool_generation[self.primary], 2)
        # zero dropped requests, and GPU 0's order: done, end, then the rolled engine's start
        self.assertTrue(bg)
        self.assertEqual({c for c, _ in bg}, {200})
        self.assertLess(self.events.index(("done", "A-g0")), self.events.index(("end", "A-g0")))
        self.assertLess(self.events.index(("end", "A-g0")), self.events.index(("start", "A-g0-v2")))
        # traffic now distributes across both GPUs, both serving M_v2
        rolled = self.router.pools[self.primary][0]
        rolled.engine.release.clear()
        g1_v2 = self.router.pools[self.primary][1]
        g1_v2.engine.release.clear()
        out2 = {}
        d0 = self.chat_later("A", out2, "n0", session_id="n0")
        try:
            self.wait_until(lambda: rolled.engine.generating == 1)
            d1 = self.chat_later("A", out2, "n1", session_id="n1")
            self.wait_until(lambda: g1_v2.engine.generating == 1)
        finally:
            rolled.engine.release.set()
            g1_v2.engine.release.set()
        d0.join(10)
        d1.join(10)
        self.assertEqual((out2["n0"][0], out2["n1"][0]), (200, 200))
        self.assertIn("answer of A-g0-v2", self.content(out2["n0"][1]))
        self.assertIn("answer of A-g1-v2", self.content(out2["n1"][1]))


class CrossDialect(PoolBase):
    def test_forced_call_rebinds_to_the_replicas_dialect(self):
        e0 = PoolEngine(self.tok, "X-g0", self.events, model_path=V1)
        e1 = PoolEngine(self.tok, "X-g1", self.events, model_path=V1)
        for e in (e0, e1):
            self.addCleanup(e.release.set)
            self.addCleanup(e.gate.set)
            self.addCleanup(e.quit.set)
        p = Service(e0, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
        r = Service(e1, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="A", dialect=OtherDialect())
        p.gpu_index, p.gpu_indices = 0, [0]
        r.gpu_index, r.gpu_indices = 1, [1]
        r.share_model_state(p)
        router = self.serve_inline(Router([p], pools={p: [p, r]}))
        router.load(p)
        e0.release.clear()
        out = {}
        hold = self.chat_later("A", out, "hold", session_id="dh")
        self.wait_until(lambda: e0.generating == 1)
        body = {"messages": MSGS, "max_tokens": 64, "model": "A", "tools": TOOLS,
                "tool_choice": "required", "enable_thinking": False, "session_id": "cross"}
        code, cross = self.post("/v1/chat/completions", body)     # lands on the other-dialect replica
        self.assertEqual(code, 200, cross)
        e0.release.set()
        hold.join(10)
        expected = self.tok.encode(OtherDialect().forced_opening("search"), parse_special=True)
        self.assertEqual(e1.prompts[-1][-len(expected):], expected)
        # the same request on the primary's replica opens with the primary's dialect
        code, ctrl = self.chat("A", tools=TOOLS, tool_choice="required", enable_thinking=False, session_id="ctrl")
        self.assertEqual(code, 200, ctrl)
        qwen_open = self.tok.encode(Qwen().forced_opening("search"), parse_special=True)
        self.assertEqual(e0.prompts[-1][-len(qwen_open):], qwen_open)
        self.assertNotEqual(expected, qwen_open)


class MultiModel(PoolBase):
    def test_detached_card_frees_gpu1_for_a_second_model(self):
        e0 = PoolEngine(self.tok, "A-g0", self.events, model_path=V1)
        e1 = PoolEngine(self.tok, "A-g1", self.events, model_path=V1)
        be = PoolEngine(self.tok, "B-g1", self.events, model_path="/packs/B.basalt")
        for e in (e0, e1, be):
            self.addCleanup(e.release.set)
            self.addCleanup(e.gate.set)
            self.addCleanup(e.quit.set)
        p = Service(e0, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
        r = Service(e1, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
        b = Service(be, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="B")
        p.gpu_index, p.gpu_indices = 0, [0]
        r.gpu_index, r.gpu_indices = 1, [1]
        b.gpu_index, b.gpu_indices = 1, [1]
        r.share_model_state(p)
        router = self.serve_inline(Router([p, b], pools={p: [p, r]}, max_loaded=2))
        router.load(p)
        self.assertEqual(router.cards(p), frozenset({0, 1}))
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        self.assertEqual(router.cards(p), frozenset({0}))
        code, body = self.chat("B")
        self.assertEqual(code, 200, body)
        self.assertIn("answer of B-g1", self.content(body))
        self.assertTrue(be.alive())
        self.assertTrue(e0.alive())                               # Pool A's GPU 0 was not evicted
        self.assertFalse(any(name == "A-g0" for kind, name in self.events if kind == "end"))
        code, body = self.chat("A")
        self.assertEqual(code, 200, body)
        self.assertIn("answer of A-g0", self.content(body))
        self.assertEqual(router.cards(b), frozenset({1}))


class RouteGuards(PoolBase):
    def test_auth_origin_content_type_and_validation(self):
        self.load_all()
        self.assertEqual(self.get("/v1/pool?model=A")[0], 200)
        ce = PoolEngine(self.tok, "C-g0", self.events)
        c = Service(ce, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="C")
        self.router.services.append(c)
        self.assertEqual(self.get("/v1/pool?model=C")[0], 404)    # configured, but not a pool
        shared = self.router.shared
        shared.api_key = "test-key"
        try:
            self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 401)
            self.assertEqual(self.get("/v1/pool")[0], 401)
            self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1},
                                       headers={"Authorization": "Bearer test-key"})[0], 200)
        finally:
            shared.api_key = ""
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0},
                                   headers={"Origin": "https://foreign.invalid"})[0], 403)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0},
                                   headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.post("/v1/pool/detach", b"{bad")[0], 400)
        self.assertEqual(self.post("/v1/pool/detach", b"[]")[0], 400)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": "x"})[0], 400)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1, "sleep": "yes"})[0], 400)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1, "timeout_s": 0})[0], 400)
        self.assertEqual(self.post("/v1/pool/attach", {"gpu": 1, "pack": 7})[0], 400)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 9})[0], 404)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0, "model": "NOPE"})[0], 404)
        self.assertEqual(self.get("/v1/pool?model=NOPE")[0], 404)

    def test_route_tables_include_the_pool_routes(self):
        for path in ("/v1/pool", "/v1/pool/detach", "/v1/pool/attach", "/v1/pool/promote"):
            self.assertIn(path, handler.WEB_PATHS)
        for path in ("/v1/pool/detach", "/v1/pool/attach", "/v1/pool/promote"):
            self.assertIn(path, handler.OWN_PAGE_ROUTES)


class Round2Regression(PoolBase):
    """Round-2 fixes: atomic detach error recording with an op guard, a failed teardown keeping its card claimed,
    an all-detached metrics shell that never asks the primary, and the original configured pack staying attachable."""

    def test_async_detach_error_is_atomic_and_stale_worker_cannot_clobber_retry(self):
        self.load_all()
        # Part A: a drain timeout reverts the state and records the error in ONE critical section.
        self.e0.release.clear()
        self.e1.release.clear()
        out = {}
        r0 = self.chat_later("A", out, "a0", session_id="ra0")
        self.wait_until(lambda: self.e0.generating == 1)
        r1 = self.chat_later("A", out, "a1", session_id="ra1")
        self.wait_until(lambda: self.e1.generating == 1)
        code, body = self.post("/v1/pool/detach", {"gpu": 1, "wait": False, "timeout_s": 0.05})
        self.assertEqual(code, 202)
        self.wait_until(lambda: self.states()[1] == REPLICA_ACTIVE)
        with self.router.cv:                       # the revert and the error land together, never apart
            self.assertEqual(self.router.replica_state[self.replica], REPLICA_ACTIVE)
            err = self.router.replica_meta[self.replica]["error"]
            self.assertIsNotNone(err)
            self.assertIn("drain timed out", err)
        self.e0.release.set()
        self.e1.release.set()
        r0.join(10)
        r1.join(10)
        # Part B: a stale detach worker blocked in unload cannot overwrite a newer operation's state.
        gate = threading.Event()

        def slow_unload():
            self.events.append(("unload-blocked", "A-g1"))
            gate.wait(10)
            self.events.append(("unload-done", "A-g1"))

        self.e1.unload = slow_unload
        code, body = self.post("/v1/pool/detach", {"gpu": 1, "wait": False})
        self.assertEqual(code, 202)
        self.wait_until(lambda: ("unload-blocked", "A-g1") in self.events)
        self.assertEqual(self.states()[1], REPLICA_DRAINING)
        # a newer operation claims the replica: revert to a claimable state, then attach over it
        with self.router.cv:
            self.router.replica_state[self.replica] = REPLICA_FAILED
        self.router.pool_attach(self.primary, 1)
        self.assertGreaterEqual(self.router.replica_meta[self.replica].get("op", 0), 2)
        gate.set()
        self.wait_until(lambda: ("unload-done", "A-g1") in self.events)
        time.sleep(0.05)                           # let the stale worker run its guarded no-op
        self.assertEqual(self.states()[1], REPLICA_ACTIVE)   # not clobbered back to DETACHED
        self.assertTrue(self.e1.alive())

    def test_failed_teardown_keeps_card_claimed_until_retry_releases(self):
        self.load_all()
        orig_unload = self.e1.unload

        def stuck():
            raise RuntimeError("stuck")

        self.e1.unload = stuck
        code, body = self.post("/v1/pool/detach", {"gpu": 1, "wait": False})
        self.assertEqual(code, 202)
        self.wait_until(lambda: self.states()[1] == REPLICA_FAILED)
        row = next(r for r in self.router.pool_status(self.primary)["replicas"] if r["gpu"] == 1)
        self.assertIn("stuck", row["error"])
        self.assertTrue(self.e1.alive())                        # the engine still holds the card
        self.assertEqual(self.router.cards(self.primary), frozenset({0, 1}))
        self.e1.unload = orig_unload
        code, body = self.post("/v1/pool/attach", {"gpu": 1})   # the retry releases the engine, then reloads
        self.assertEqual((code, body["status"]), (200, REPLICA_ACTIVE))
        self.assertEqual(self.states()[1], REPLICA_ACTIVE)
        self.assertTrue(self.e1.alive())
        self.assertEqual(self.router.cards(self.primary), frozenset({0, 1}))

    def test_all_detached_metrics_does_not_call_primary_metrics(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0, "sleep": True})[0], 200)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1, "force": True})[0], 200)
        self.assertEqual(self.states(), {0: REPLICA_DETACHED, 1: REPLICA_DETACHED})
        calls = []

        def boom(name):
            def f(*a, **k):
                calls.append(name)
                raise AssertionError(f"{name} must not be called when every replica is detached")
            return f

        self.primary.metrics = boom("metrics")
        self.primary.slot_table = boom("slot_table")
        self.primary.run_state = boom("run_state")
        status, m, _ = self.get("/metrics?model=A")
        self.assertEqual(status, 200)
        self.assertEqual(m["live"]["state"], "unloaded")
        self.assertEqual(m["replicas"], [])
        self.assertEqual(m["live"]["slots"]["total"], 0)
        self.assertIsNone(m["live"]["load"])
        self.assertEqual(m["engine"]["model"], "A")             # the logical model's identity is preserved
        self.assertIsInstance(m["totals"], dict)
        self.assertEqual(calls, [])
        m2 = self.router.metrics(self.primary, include_slots=True)
        self.assertEqual(m2["live"]["state"], "unloaded")
        self.assertEqual(m2["replicas"], [])
        self.assertEqual(m2["slots"], [])
        self.assertEqual(calls, [])

    def test_explicit_attach_original_pack_after_dir_promotion(self):
        with tempfile.TemporaryDirectory() as d:
            self.router.dynamic_model_dirs = (d,)
            self.router.pool_builder = self.builder
            self.load_all()
            self.assertEqual(self.router.pool_origin_pack.get(self.primary), V1)
            self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
            inside = str(Path(d) / "m2.basalt")
            code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": inside, "promote": True})
            self.assertEqual(code, 200, body)
            self.assertEqual(self.router.pool_pack[self.primary], os.path.realpath(inside))
            self.assertEqual(self.router.pool_origin_pack[self.primary], V1)
            # roll back to the original configured pack: allowed even though it is no longer the current pack
            self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
            code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V1, "promote": True})
            self.assertEqual(code, 200, body)
            self.assertEqual(self.router.pool_pack[self.primary], V1)
            # an unrelated pack outside the allowed dir is still denied
            self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
            code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": "/nowhere/x.basalt"})
            self.assertEqual(code, 403)
            self.assertIn("not permitted", body["error"]["message"])

    def test_timeout_s_range_is_400_before_any_pool_mutation(self):
        self.load_all()
        self.e0.release.clear()
        self.e1.release.clear()
        out = {}
        r0 = self.chat_later("A", out, "g0", session_id="t0")
        self.wait_until(lambda: self.e0.generating == 1)
        r1 = self.chat_later("A", out, "g1", session_id="t1")
        self.wait_until(lambda: self.e1.generating == 1)
        # A 500-digit integer never overflows: the range check compares int against int, and float() runs only
        # after the value passes it.
        code, body = self.post("/v1/pool/detach", b'{"gpu": 1, "timeout_s": ' + b'9' * 500 + b'}')
        self.assertEqual(code, 400)
        self.assertIn("timeout_s", body["error"]["message"])
        self.assertEqual(self.states()[1], REPLICA_ACTIVE)
        code, body = self.post("/v1/pool/detach", {"gpu": 1, "timeout_s": 1e20})
        self.assertEqual(code, 400)
        self.assertIn("timeout_s", body["error"]["message"])
        self.assertEqual(self.states()[1], REPLICA_ACTIVE)
        # attach and promote validate timeout_s before they touch pool state, so they 400 the same way
        for path in ("/v1/pool/attach", "/v1/pool/promote"):
            for bad in (1e20, 86401):
                code, body = self.post(path, {"gpu": 1, "timeout_s": bad})
                self.assertEqual(code, 400, (path, bad, body))
                self.assertIn("timeout_s", body["error"]["message"])
        self.assertEqual(self.states()[1], REPLICA_ACTIVE)
        self.e0.release.set()
        self.e1.release.set()
        r0.join(10)
        r1.join(10)
        self.assertEqual((out["g0"][0], out["g1"][0]), (200, 200))


class AuditRegression(PoolBase):
    """Round-3 fixes: the pool builder's context carries the log buffer and never mutates the shared model settings,
    a builder ModelError answers 400, a promote drain timeout fails the old replica (and an attach while its request
    is still in flight is a 409 that recovers), and sleep_control survives an empty replica list."""

    def test_server_main_pool_builder_logs_no_mutation_and_model_error_400(self):
        import io
        import sys
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock
        import serve.server as server

        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "M_v1.basalt"
            model.write_bytes(b"")                       # the launch check wants the file to exist
            eng = Path(d) / "eng"
            eng.write_bytes(b"")
            argv = ["serve.server", "--model", str(model), "--engine-bin", str(eng), "--lazy",
                    "--gpu-mode", "pool", "--gpu", "0,1", "--allow-dynamic-models", "--port", "0"]
            captured, built = {}, []

            def fake_serve(router, **kw):
                captured["router"] = router

                class Dummy:
                    server_address = ("127.0.0.1", 0)

                    def serve_forever(self):
                        pass

                    def shutdown(self):
                        pass

                    def server_close(self):
                        pass
                return Dummy()

            def fake_replica_configs(cfg):
                return [{**cfg, "gpu": 0}, {**cfg, "gpu": 1}]

            checked_models = []

            def fake_check_model(a, file_engine, cli_engine, used, known, plan):
                checked_models.append(a)
                return {"args": ["--serve"], "log": None, "items": [], "model_name": "M_v1",
                        "start_lines": [], "engine_bin": str(eng)}

            def fake_plan(engine_bin, path, gpu, words, mode=None, share=None):
                return {"devices": str(gpu), "cards": [{"smi": int(gpu)}]}

            def fake_build(a, cfg, logs, multi, known):
                built.append(a)
                engine = PoolEngine(self.tok, f"srv-g{len(built)}", self.events, model_path=a.model)
                svc = Service(engine, self.tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
                svc.gpu_index = int(cfg.get("gpu", 0))
                svc.gpu_indices = [svc.gpu_index]
                return svc

            done = threading.Event()
            real_sleep = time.sleep

            def fake_sleep(seconds):
                if threading.current_thread() is not threading.main_thread():
                    return real_sleep(seconds)
                if done.is_set():
                    raise KeyboardInterrupt
                real_sleep(0.01)

            def watch():
                end = time.time() + 30
                while time.time() < end:
                    r = captured.get("router")
                    if r is not None and r.pool_builder is not None and r.services and r.pools:
                        real_sleep(0.1)                  # let register finish build_ctx before the loop is cut
                        done.set()
                        return
                    real_sleep(0.01)
                done.set()

            with mock.patch.object(server, "model_plan", fake_plan), \
                    mock.patch.object(server, "check_model", fake_check_model), \
                    mock.patch.object(server, "build_model", fake_build):
                with mock.patch.object(server, "serve", fake_serve), \
                        mock.patch.object(server, "replica_configs", fake_replica_configs), \
                        mock.patch.object(server, "engine_flags_of", return_value=set()), \
                        mock.patch.object(sys, "argv", argv), \
                        mock.patch.object(server.time, "sleep", fake_sleep):
                    threading.Thread(target=watch, daemon=True).start()
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        code = server.main()
                self.assertEqual(code, 0)
                router = captured["router"]
                router.stopping = False                  # main's shutdown stopped it; the pool routes still serve
                for s in router.engines:
                    s.stopping.clear()
                svc0 = router.services[0]
                self.assertEqual(len(router.pools[svc0]), 2)
                self.assertEqual(router.pool_origin_pack[svc0], router.pool_pack[svc0])
                self.assertEqual(router.pool_pack[svc0], os.path.realpath(str(model)))
                # the builder's context carries the log buffer: both calls succeed, no KeyError: 'logs'
                self.assertIsNotNone(router.pool_builder(svc0, 1, None, 2, "share-2"))
                v2_replica = router.pool_builder(svc0, 1, V2, 3, "share-3")
                self.assertIsNotNone(v2_replica)
                # a dynamic pack build keeps the pool's name: check_model sees the primary's alias even though no
                # --alias was passed, so the replica is not renamed to the pack's filename
                v2_checks = [a for a in checked_models if a.model == V2]
                self.assertEqual(len(v2_checks), 1)
                self.assertEqual(v2_checks[0].alias, svc0.model)
                self.assertEqual(v2_replica.model, svc0.model)
                # a replica build never mutates the shared model settings
                m0 = built[0]
                m0.max_running_cards, m0.gpu_mode, m0.gpu_share = [4, 4], "pool", "2,1"
                router.pool_builder(svc0, 1, None, 4, "share-4")
                self.assertEqual((m0.max_running_cards, m0.gpu_mode, m0.gpu_share), ([4, 4], "pool", "2,1"))

                def bad_build(a, cfg, logs, multi, known):
                    raise server.ModelError("bad pack")

                with mock.patch.object(server, "build_model", bad_build):
                    self.serve_inline(router)
                    self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
                    code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2})
                    self.assertEqual(code, 400, body)
                    self.assertIn("bad pack", body["error"]["message"])

    def test_promote_drain_timeout_marks_failed_and_recovers_after_inflight(self):
        self.router.pool_builder = self.builder
        self.router.allow_dynamic_models = True
        self.load_all()
        self.e0.release.clear()
        out = {}
        r0 = self.chat_later("A", out, "g0", session_id="t0")
        self.wait_until(lambda: self.e0.generating == 1)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2, "stage": True})
        self.assertEqual((code, body["status"]), (200, REPLICA_STAGED))
        code, body = self.post("/v1/pool/promote", {"gpu": 1, "roll": True, "timeout_s": 0.05})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["status"], "promoted")
        failed = {int(k): v for k, v in body["failed"].items()}   # JSON object keys are strings
        self.assertIn(0, failed)
        self.assertIn("drain timed out", failed[0])
        self.assertEqual(self.states()[0], REPLICA_FAILED)
        # the old GPU 0 replica's request is still in flight: an attach is refused until it ends
        code, body = self.post("/v1/pool/attach", {"gpu": 0})
        self.assertEqual(code, 409)
        self.assertIn("in-flight", body["error"]["message"])
        self.e0.release.set()
        r0.join(10)
        self.assertEqual(out["g0"][0], 200)
        # the failed slot recovers, rolled onto the pool's current pack (V2), not its stale V1
        code, body = self.post("/v1/pool/attach", {"gpu": 0})
        self.assertEqual((code, body["status"]), (200, REPLICA_ACTIVE))
        self.assertEqual(self.states()[0], REPLICA_ACTIVE)
        self.assertEqual(self.router.pool_status(self.primary)["replicas"][0]["pack"], os.path.realpath(V2))

    def test_sleep_control_when_all_pool_replicas_detached_returns_not_loaded(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0, "force": True})[0], 200)
        self.router.active[self.primary] = None         # an active entry with every pool replica detached
        self.assertEqual(self.router.sleep_control(wake=False), "not loaded")

    def test_sleep_detached_attach_pack_unloads_sleeping_engine(self):
        self.router.pool_builder = self.builder
        self.router.allow_dynamic_models = True
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1, "sleep": True})[0], 200)
        self.assertTrue(self.e1.asleep)
        self.assertTrue(self.replica.loaded())
        code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2})
        self.assertEqual((code, body["status"]), (200, REPLICA_STAGED))
        # the sleeping engine is discarded with the slot, not woken onto the new pack
        self.assertFalse(self.e1.alive())
        self.assertFalse(self.replica.loaded())
        self.assertNotIn(self.replica, self.router.engines)
        self.assertIn(("discard", "A-g1"), self.events)
        self.assertEqual(self.states()[1], REPLICA_STAGED)
        self.assertEqual(self.router.pool_status(self.primary)["replicas"][1]["pack"], os.path.realpath(V2))

    def test_attach_and_promote_refuse_409_during_lifecycle_transitions(self):
        self.router.pool_builder = self.builder
        self.router.allow_dynamic_models = True
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        self.assertEqual(self.states()[1], REPLICA_DETACHED)
        flags = (("_unloading", self.primary), ("swap", {"svc": self.primary, "victims": ()}),
                 ("_sleep_control", True), ("stopping", True))
        for attr, value in flags:
            setattr(self.router, attr, value)
            try:
                code, body = self.post("/v1/pool/attach", {"gpu": 1})
                self.assertEqual(code, 409, (attr, body))
                self.assertEqual(body["error"]["type"], "model_busy")
                self.assertEqual(self.states()[1], REPLICA_DETACHED)
            finally:
                setattr(self.router, attr, None if attr in ("_unloading", "swap") else False)
        # a staged candidate refuses promote the same way, and stays staged
        code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2, "stage": True})
        self.assertEqual((code, body["status"]), (200, REPLICA_STAGED))
        for attr, value in flags:
            setattr(self.router, attr, value)
            try:
                code, body = self.post("/v1/pool/promote", {"gpu": 1})
                self.assertEqual(code, 409, (attr, body))
                self.assertEqual(body["error"]["type"], "model_busy")
                self.assertEqual(self.states()[1], REPLICA_STAGED)
            finally:
                setattr(self.router, attr, None if attr in ("_unloading", "swap") else False)

    def test_stop_discards_sleep_detached_replica_engine(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1, "sleep": True})[0], 200)
        self.assertTrue(self.e1.asleep)
        self.assertTrue(self.replica.external_sleep)
        self.router.stop()
        self.assertIn(("discard", "A-g1"), self.events)
        self.assertFalse(self.e1.alive())

    def test_attach_pack_promote_busy_returns_409_and_keeps_candidate_staged(self):
        self.router.pool_builder = self.builder
        self.router.allow_dynamic_models = True
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        orig_replace = self.router._replace_pool_replica

        def replace_then_unload(svc, old_r, new_r, *, state, meta):
            orig_replace(svc, old_r, new_r, state=state, meta=meta)
            self.router._unloading = svc                # mid-lifecycle when pool_promote runs

        self.router._replace_pool_replica = replace_then_unload
        try:
            code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2, "promote": True})
            self.assertEqual(code, 409, body)
            self.assertEqual(body["error"]["type"], "model_busy")
        finally:
            self.router._replace_pool_replica = orig_replace
            self.router._unloading = None
        self.assertEqual(self.states()[1], REPLICA_STAGED)
        self.assertEqual(self.router.pool_status(self.primary)["replicas"][1]["pack"], os.path.realpath(V2))
        code, body = self.post("/v1/pool/promote", {"gpu": 1})
        self.assertEqual(code, 200, body)


class HealthPoolRegression(PoolBase):
    """GET /health reads the pool's report base: loaded/loading follow the replicas, not the primary's own shell."""

    def test_health_loaded_true_while_gpu0_detached(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0})[0], 200)
        status, body, _ = self.get("/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["loaded"])
        self.assertFalse(body["loading"])

    def test_health_loaded_false_when_all_replicas_detached(self):
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 0, "sleep": True})[0], 200)
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1, "force": True})[0], 200)
        status, body, _ = self.get("/health")
        self.assertEqual(status, 200)
        self.assertFalse(body["loaded"])
        self.assertFalse(body["loading"])

    def test_health_503_flag_stays_200_while_one_replica_attaches(self):
        self.load_all()
        self.router.shared.health_loading_503 = True        # what --health-loading 503 sets on the shared settings
        self.e1.hold_start = True
        self.e1.gate.clear()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        res = {}
        t = threading.Thread(target=lambda: res.__setitem__("r", self.post("/v1/pool/attach", {"gpu": 1})),
                             daemon=True)
        t.start()
        self.wait_until(lambda: self.states()[1] == REPLICA_LOADING)
        status, body, _ = self.get("/health")              # GPU 0 serves: the flag never fires while a replica loads
        self.assertEqual(status, 200)
        self.assertTrue(body["loaded"])
        self.e1.gate.set()
        t.join(10)
        self.assertEqual(res["r"][0], 200)

    def test_health_reports_gen2_config_after_promote(self):
        self.router.pool_builder = self.builder
        self.router.allow_dynamic_models = True
        self.load_all()
        self.assertEqual(self.post("/v1/pool/detach", {"gpu": 1})[0], 200)
        code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2, "stage": True})
        self.assertEqual((code, body["status"]), (200, REPLICA_STAGED))
        cand = self.built[-1]["svc"]                       # the generation-2 replica's own config
        cand.engine.max_context = 8192
        cand.vision = object()
        code, body = self.post("/v1/pool/promote", {"gpu": 1, "roll": False})
        self.assertEqual((code, body["status"]), (200, "promoted"))
        status, body, _ = self.get("/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["loaded"])
        self.assertEqual(body["max_context"], 8192)
        self.assertTrue(body["images"])

    def test_pool_routes_report_elapsed_s(self):
        self.router.pool_builder = self.builder
        self.router.allow_dynamic_models = True
        self.load_all()
        code, body = self.post("/v1/pool/detach", {"gpu": 1})
        self.assertEqual((code, body["status"]), (200, "detached"))
        self.assertIsInstance(body["elapsed_s"], float)
        self.assertGreaterEqual(body["elapsed_s"], 0)
        code, body = self.post("/v1/pool/attach", {"gpu": 1, "pack": V2, "stage": True})
        self.assertEqual((code, body["status"]), (200, REPLICA_STAGED))
        self.assertIsInstance(body["elapsed_s"], float)
        self.assertGreaterEqual(body["elapsed_s"], 0)
        code, body = self.post("/v1/pool/promote", {"gpu": 1, "roll": False})
        self.assertEqual((code, body["status"]), (200, "promoted"))
        self.assertIsInstance(body["elapsed_s"], float)
        self.assertGreaterEqual(body["elapsed_s"], 0)


if __name__ == "__main__":
    unittest.main()