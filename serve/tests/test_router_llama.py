"""The router's answers to llama.cpp's chat app: GET /props in router mode, and POST /models/load and /models/unload,
also while the server is paused and for adapter entries."""
from __future__ import annotations

import json
import time
import unittest

from serve import adapters
from serve.adapted import AdaptedService
from serve.router import Router
from serve.startup import RETRY_AFTER_S
from serve.tests.test_router import Base


class LlamaBase(Base):
    def status(self, name):
        """`name`'s status value in /v1/models."""
        return {m["id"]: m for m in self.get("/v1/models")[1]["data"]}[name]["status"]["value"]


class Props(LlamaBase):
    def test_plain_props_is_the_router_answer(self):
        self.svcs["B"].sampling_defaults = {"temperature": 0.6}
        self.assertEqual(self.chat("B")[0], 200)
        status, props, _ = self.get("/props")
        self.assertEqual(status, 200)
        self.assertEqual((props["role"], props["max_instances"]), ("router", 1))
        self.router.max_loaded = 2                              # max-loaded-models: the most loaded at once
        try:
            self.assertEqual(self.get("/props")[1]["max_instances"], 2)
        finally:
            self.router.max_loaded = 1
        self.assertEqual(props["default_generation_settings"]["params"], {})     # no model's defaults for all
        self.assertEqual(props["model_alias"], "B")
        self.assertIn("basalt", props)
        one = self.get("/props?model=B")[1]                     # one model's facts, its defaults with them
        self.assertNotIn("role", one)
        self.assertEqual(one["default_generation_settings"]["params"]["temperature"], 0.6)

    def test_plain_props_answers_before_any_load(self):
        status, props, _ = self.get("/props")
        self.assertEqual((status, props["role"]), (200, "router"))
        self.assertIs(props["models_autoload"], True)       # pi offers an unloaded model only with it
        self.assertIs(props["ui_agent"], True)              # Llama Chat's tools and MCP
        self.assertEqual(self.events, [])

    def test_props_during_a_swap(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["B"].hold_start = True
        t = self.chat_later("B")
        self.wait_until(lambda: ("start", "B") in self.events)
        status, props, _ = self.get("/props")
        self.assertEqual((status, props["role"], props["model_alias"]), (200, "router", "B"))
        self.assertEqual(self.get("/props?model=B")[0], 503)    # one model's facts wait for its engine
        self.engines["B"].gate.set()
        t.join(10)
        self.assertEqual(self.get("/props?model=B")[0], 200)

    def test_plain_props_answers_after_the_engine_died(self):
        self.assertEqual(self.chat("A")[0], 200)
        a = self.engines["A"]
        a.up = False                                            # the process ended on its own
        status, props, _ = self.get("/props")
        self.assertEqual((status, props["role"], props["default_generation_settings"]["n_ctx"]), (200, "router", 4096))
        self.assertEqual(self.get("/props?model=A")[0], 503)


class ModelsLoad(LlamaBase):
    def test_models_load_answers_before_the_load_ends(self):
        self.engines["B"].hold_start = True
        self.assertEqual(self.post("/models/load", {"model": "B"}), (200, '{"success": true}'))
        self.wait_until(lambda: ("start", "B") in self.events)
        self.assertEqual(self.status("B"), "loading")
        self.engines["B"].gate.set()
        self.wait_until(lambda: self.status("B") == "loaded")
        self.assertEqual(self.router.running, 0)
        self.assertEqual(self.router.pending, set())

    def test_models_load_waits_for_the_running_request(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["A"].release.clear()
        t = self.chat_later("A")
        self.wait_until(lambda: self.engines["A"].generating == 1)
        self.assertEqual(self.post("/models/load", {"model": "B"})[0], 200)
        self.wait_until(lambda: self.queued() == ["B"])
        time.sleep(0.1)
        self.assertEqual(self.order(), [("start", "A")])        # no swap under the running request
        self.assertEqual(self.status("B"), "loading")           # queued counts as loading
        self.engines["A"].release.set()
        t.join(10)
        self.wait_until(lambda: self.status("B") == "loaded")
        self.assertLess(self.events.index(("done", "A")), self.events.index(("end", "A")))
        self.assertEqual(self.order(), [("start", "A"), ("end", "A"), ("start", "B")])

    def test_two_loads_of_one_model_load_it_once(self):
        self.engines["B"].hold_start = True
        for _ in range(2):
            self.assertEqual(self.post("/models/load", {"model": "B"})[0], 200)
        self.wait_until(lambda: ("start", "B") in self.events)
        self.assertEqual(self.post("/models/load", {"model": "B"})[0], 200)
        self.engines["B"].gate.set()
        self.wait_until(lambda: self.status("B") == "loaded")
        self.assertEqual(self.events.count(("start", "B")), 1)

    def test_models_load_of_the_loaded_model_changes_nothing(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.post("/models/load", {"model": "A"}), (200, '{"success": true}'))
        time.sleep(0.1)
        self.assertEqual(self.order(), [("start", "A")])
        self.assertEqual(self.router.pending, set())

    def test_models_load_after_an_unload_loads_the_model_again(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.post("/models/unload", {"model": "A"})[0], 200)
        self.assertIsNone(self.router.current)
        self.assertEqual(self.post("/models/load", {"model": "A"})[0], 200)
        self.wait_until(lambda: self.status("A") == "loaded")
        self.assertEqual(self.order(), [("start", "A"), ("end", "A"), ("start", "A")])
        self.assertIs(self.router.current, self.svcs["A"])

    def test_models_load_refusals_start_nothing(self):
        for body in ({"model": "C"}, {}, {"model": 3}):
            status, text = self.post("/models/load", body)
            self.assertEqual(status, 404, body)
            self.assertEqual(json.loads(text)["error"]["type"], "not_found_error")
        self.assertEqual(self.post("/models/unload", {"model": "C"})[0], 404)
        self.assertEqual(self.post("/models/load", {"model": "B", "extra_args": ["--ctx-size", "8192"]})[0], 400)
        time.sleep(0.1)
        self.assertEqual(self.events, [])

    def test_models_unload_ends_the_engine_and_the_next_request_loads_it_again(self):
        self.assertEqual(self.chat("A")[0], 200)
        status, body = self.post("/models/unload", {"model": "A"})
        self.assertEqual((status, json.loads(body)), (200, {"success": True}))
        self.assertEqual(self.order(), [("start", "A"), ("end", "A")])
        self.assertEqual(self.status("A"), "unloaded")
        self.assertIsNone(self.router.current)                  # nothing loaded: the next model is anyone's
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.order(), [("start", "A"), ("end", "A"), ("start", "A")])

    def test_models_load_of_a_failing_model_answers_and_the_row_shows_the_failure(self):
        self.engines["B"].fail = "not enough device memory"
        self.assertEqual(self.post("/models/load", {"model": "B"}), (200, '{"success": true}'))
        self.wait_until(lambda: self.status("B") == "failed")
        row = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}["B"]
        self.assertIn("not enough device memory", row["status"]["error"])
        self.engines["B"].fail = None
        self.assertEqual(self.post("/models/load", {"model": "B"})[0], 200)
        self.wait_until(lambda: self.status("B") == "loaded")
        self.assertEqual(self.events.count(("start", "B")), 2)
        self.assertEqual(self.router.errors, {})

    def test_a_failed_load_in_place_shows_as_failed(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["A"].up = False                            # the process ended on its own: A stays current
        self.engines["A"].fail = "boom"
        self.assertEqual(self.post("/models/load", {"model": "A"})[0], 200)     # current, so no swap
        self.wait_until(lambda: self.status("A") == "failed")
        self.assertIs(self.router.current, self.svcs["A"])
        self.engines["A"].fail = None
        self.assertEqual(self.chat("A")[0], 200)                # a request's load in place ends the failure too
        self.assertEqual(self.status("A"), "loaded")
        self.assertEqual(self.router.errors, {})



class Paused(LlamaBase):
    """POST /pause refuses new loads: POST /models/load answers as /load and /v1/load do."""

    def pause(self):
        status, body = self.post("/pause", {})
        self.assertEqual(status, 200, body)

    def test_a_paused_models_load_starts_nothing(self):
        # B is not loaded, so the load would go to the background; it must be refused before it is queued, or the
        # client gets a success for a load that the paused router then drops
        self.pause()
        c = self.conn()
        try:
            c.request("POST", "/models/load", body=json.dumps({"model": "B"}).encode(),
                      headers={"Content-Type": "application/json"})
            r = c.getresponse()
            r.read()
            self.assertEqual((r.status, r.getheader("Retry-After")), (503, str(RETRY_AFTER_S)))
        finally:
            c.close()
        time.sleep(0.1)
        self.assertEqual(self.events, [])
        self.assertEqual(self.router.pending, set())
        self.assertEqual(self.status("B"), "unloaded")

    def test_a_load_queued_before_the_pause_still_loads(self):
        # the pause refuses new arrivals only: a background load that holds its turn already goes ahead
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["A"].release.clear()
        t = self.chat_later("A")
        self.wait_until(lambda: self.engines["A"].generating == 1)
        self.assertEqual(self.post("/models/load", {"model": "B"})[0], 200)
        self.wait_until(lambda: self.queued() == ["B"])
        self.pause()
        self.assertEqual(self.status("B"), "loading")
        self.engines["A"].release.set()
        t.join(10)
        self.wait_until(lambda: self.status("B") == "loaded")
        self.assertEqual(self.order(), [("start", "A"), ("end", "A"), ("start", "B")])
        self.assertEqual(self.chat("B")[0], 503)                # a new request is still refused


class Adapters(LlamaBase):
    """An adapter entry on A, "A pi": a name of its own in the app's model list, run by A's engine."""

    def make_router(self):
        self.view = AdaptedService(self.svcs["A"], "A pi", adapters.engine_name("A pi"), {})
        router = Router(list(self.svcs.values()))
        router.adapted.append(self.view)
        return router

    def test_the_rows_and_the_feed_list_the_adapter_with_its_base_status(self):
        rows = self.get("/v1/models")[1]["data"]
        self.assertEqual([(m["id"], m.get("parent"), m["can_remove"], m["source"]) for m in rows],
                         [("A", None, False, "preset"), ("B", None, False, "preset"), ("A pi", "A", False, "preset")])
        self.assertEqual(self.chat("A pi")[0], 200)
        self.assertEqual([self.status(n) for n in ("A", "A pi", "B")], ["loaded", "loaded", "unloaded"])
        self.assertEqual(self.router.model_feed().state(),
                         {"A": ("loaded", None), "B": ("unloaded", None), "A pi": ("loaded", None)})

    def test_models_load_of_an_adapter_loads_its_base(self):
        self.engines["A"].hold_start = True
        self.assertEqual(self.post("/models/load", {"model": "A pi"}), (200, '{"success": true}'))
        self.wait_until(lambda: ("start", "A") in self.events)
        self.assertEqual((self.status("A"), self.status("A pi")), ("loading", "loading"))
        self.assertEqual(self.post("/models/load", {"model": "A"})[0], 200)     # the same engine: no second load
        self.engines["A"].gate.set()
        self.wait_until(lambda: self.status("A pi") == "loaded")
        self.assertEqual(self.status("A"), "loaded")
        self.assertEqual(self.order(), [("start", "A")])
        self.assertIs(self.router.current, self.svcs["A"])
        self.assertEqual(self.router.pending, set())

    def test_models_unload_of_an_adapter_unloads_its_base(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.post("/models/unload", {"model": "A pi"}), (200, '{"success": true}'))
        self.assertEqual(self.order(), [("start", "A"), ("end", "A")])
        self.assertEqual((self.status("A"), self.status("A pi")), ("unloaded", "unloaded"))

    def test_a_failed_load_of_an_adapter_shows_on_both_names(self):
        self.engines["A"].fail = "not enough device memory"
        self.assertEqual(self.post("/models/load", {"model": "A pi"})[0], 200)
        self.wait_until(lambda: self.status("A pi") == "failed")
        self.assertEqual(self.status("A"), "failed")
        self.assertEqual(list(self.router.errors), [id(self.svcs["A"])])
        self.engines["A"].fail = None
        self.assertEqual(self.chat("A pi")[0], 200)
        self.assertEqual((self.status("A"), self.status("A pi")), ("loaded", "loaded"))


class OneModelAndAnAdapter(LlamaBase):
    """One model with an adapter entry is two names to pick from: GET /props gives the router answer."""
    NAMES = ("A",)

    def test_props_is_the_router_answer_only_with_an_adapter(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertNotIn("role", self.get("/props")[1])         # one name: the model's own answer
        self.router.adapted.append(AdaptedService(self.svcs["A"], "A pi", adapters.engine_name("A pi"),
                                                  {"sampling_defaults": {"temperature": 0.2}}))
        props = self.get("/props")[1]
        self.assertEqual((props["role"], props["model_alias"], props["default_generation_settings"]["params"]),
                         ("router", "A", {}))
        one = self.get("/props?model=A%20pi")[1]                # the adapter's own facts and defaults
        self.assertNotIn("role", one)
        self.assertEqual((one["model_alias"], one["default_generation_settings"]["params"]["temperature"]), ("A pi", 0.2))


if __name__ == "__main__":
    unittest.main()
