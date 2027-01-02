"""auto-change-model off: requests for unloaded models are refused (409) and the loaded model stays; POST /v1/load
switches models."""
from __future__ import annotations

import json
import threading
import unittest

from serve.engine.errors import ModelChangeRefused
from serve.router import FAILED
from serve.tests.test_co_resident import CoResident


class ManualChange(CoResident):
    MAX = 1

    def setUp(self):
        super().setUp()
        self.router.auto_change_model = False

    def load(self, name):
        self.assertEqual(self.post("/v1/load", {"model": name})[0], 200)

    def refused(self, name, route="/v1/chat/completions"):
        status, text = self.chat(name, route)
        self.assertEqual(status, 409, text)
        return json.loads(text)

    def test_a_request_for_another_model_is_refused_and_keeps_the_loaded_model(self):
        self.load("A")
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.loaded(), ["A"])
        before = list(self.events)
        out = self.refused("B")
        self.assertEqual(out["error"]["type"], "model_not_loaded")
        self.assertIn("B is not loaded", out["error"]["message"])
        self.assertIn("auto-change-model is off", out["error"]["message"])
        self.assertIn("loaded: A", out["error"]["message"])
        self.assertIn("POST /v1/load", out["error"]["message"])
        self.assertEqual(self.events, before)             # B never loaded, A never ended
        self.assertEqual(self.loaded(), ["A"])
        self.assertEqual(self.queued(), [])
        self.assertEqual(self.chat("A")[0], 200)

    def test_v1_load_switches_and_the_old_model_is_then_refused(self):
        self.load("A")
        self.assertEqual(self.chat("A")[0], 200)
        self.load("B")
        self.assertEqual(self.loaded(), ["B"])
        out = self.refused("A")
        self.assertIn("A is not loaded", out["error"]["message"])
        self.assertIn("loaded: B", out["error"]["message"])
        self.assertEqual(self.chat("B")[0], 200)

    def test_nothing_loaded_refuses_until_an_explicit_load(self):
        self.assertEqual(self.loaded(), [])
        out = self.refused("A")
        self.assertIn("A is not loaded", out["error"]["message"])
        self.assertIn("no model is loaded", out["error"]["message"])
        self.assertEqual(self.events, [])
        self.load("B")
        self.assertEqual(self.loaded(), ["B"])
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.chat("A")[0], 409)

    def test_unload_leaves_none_loaded_and_refuses_requests(self):
        self.load("A")
        self.assertEqual(self.chat("A")[0], 200)
        self.wait_for_idle()
        self.assertEqual(self.post("/v1/unload", {"model": "A"})[0], 200)
        self.assertEqual(self.loaded(), [])
        out = self.refused("A")
        self.assertIn("no model is loaded", out["error"]["message"])

    def test_messages_and_responses_refusals_use_their_own_error_shape(self):
        self.load("A")
        out = self.refused("B", "/v1/messages")
        self.assertEqual(out["type"], "error")
        self.assertEqual(out["error"]["type"], "invalid_request_error")
        self.assertIn("B is not loaded", out["error"]["message"])
        out = self.refused("B", "/v1/responses")
        self.assertEqual(out["error"]["code"], "model_not_loaded")
        self.assertEqual(out["error"]["type"], "invalid_request_error")
        self.assertIn("B is not loaded", out["error"]["message"])
        self.assertEqual(self.loaded(), ["A"])

    def test_an_explicit_load_waits_for_a_running_request_and_a_request_for_it_waits_behind_the_load(self):
        self.load("A")
        self.engines["A"].release.clear()
        replies = {}
        running = self.chat_later("A", replies)
        self.wait_until(lambda: self.engines["A"].generating == 1)
        loading = {}
        thread = threading.Thread(target=lambda: loading.update(load=self.post("/v1/load", {"model": "B"})),
                                  daemon=True)
        thread.start()
        self.wait_until(lambda: self.queued() == ["B"])       # the explicit load waits for A's request
        switched = {}
        waiting = self.chat_later("B", switched)              # allowed: B is being loaded explicitly
        self.wait_until(lambda: self.queued() == ["B", "B"])
        late = self.chat_later("A", switched)              # A is loaded now; it must not undo the load
        self.wait_until(lambda: self.queued() == ["B", "B", "A"] or "A" in switched)
        self.engines["A"].release.set()
        running.join(10)
        thread.join(10)
        waiting.join(10)
        late.join(10)
        self.assertEqual(replies["A"][0], 200)
        self.assertEqual(loading["load"][0], 200, loading["load"][1])
        self.assertEqual(switched["B"][0], 200, switched["B"][1])
        self.assertEqual(switched["A"][0], 409, switched["A"][1])   # refused once B has swapped in
        self.assertEqual(self.loaded(), ["B"])
        self.assertEqual(self.chat("A")[0], 409)

    def test_a_follower_of_a_canceled_explicit_load_is_refused(self):
        self.load("A")
        self.engines["A"].release.clear()
        replies = {}
        running = self.chat_later("A", replies)
        self.wait_until(lambda: self.engines["A"].generating == 1)
        explicit = self.router.join(self.svcs["B"], explicit=True)   # POST /v1/load, waiting for A
        follower = self.router.join(self.svcs["B"])                  # allowed: B is being loaded explicitly
        self.wait_until(lambda: self.queued() == ["B", "B"])
        self.router.leave(explicit)                                  # the load's client left before the swap
        self.engines["A"].release.set()
        running.join(10)
        self.wait_until(lambda: follower.state == FAILED)
        self.assertIsInstance(follower.error, ModelChangeRefused)
        self.assertEqual(replies["A"][0], 200)
        self.assertEqual(self.loaded(), ["A"])               # the follower did not swap B in
        self.assertEqual(self.chat("B")[0], 409)
        self.assertEqual(self.chat("A")[0], 200)


if __name__ == "__main__":
    unittest.main()
