"""GET /v1/status placement: where the loaded model's experts and other weights live, from the engine's own figures."""
import io
import os
import tempfile
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.engine.placement import placement
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

MAIN, PEER = "0000:01:00.0", "0000:02:00.0"
MIB = 1 << 20


def tier(experts=0, copies=0, bytes_=0, weights=0):
    return {"experts": experts, "copies": copies, "bytes": bytes_, "weights_bytes": weights}


class Builder(unittest.TestCase):
    def test_moe_experts_across_vram_ram_and_file(self):
        """24 of 384 experts a layer on the card, 16 in RAM, the rest on the file: 40 layers."""
        info = {"gpus": MAIN, "cards": f"{MAIN}/960/-/6702/32", "expert_slots": 960, "ram_experts_mib": 5706,
                "spill_experts": 13760, "spill_total": 15360, "spill_bytes": 121084477440}
        shares = {"cuda0": 17835970760, "ram": 4545269760}
        got = placement(info, shares, info["cards"], [0], {MAIN: 0})
        self.assertEqual(got, {"gpus": [{"ordinal": 0, **tier(960, 0, 6702 * MIB, 17835970760 - 6702 * MIB)}],
                               "memory": tier(640, 0, 5706 * MIB, 4545269760),
                               "disk": tier(13760, 0, 121084477440, 0)})
        total = sum(g["experts"] for g in got["gpus"]) + got["memory"]["experts"] + got["disk"]["experts"]
        self.assertEqual(total, info["spill_total"])            # each pair once, in its fastest tier

    def test_a_peer_card_is_another_entry_with_its_number(self):
        info = {"gpus": f"{MAIN},{PEER}", "cards": f"{MAIN}/2048/-/4096/512;{PEER}/1024/25.1/2048/-",
                "ram_experts_mib": 8192, "spill_experts": 0, "spill_total": 14336, "spill_bytes": 0}
        shares = {"cuda0": 12 << 30, "cuda1": 3 << 30, "ram": 1 << 30, "n-gram table": 1 << 29}
        got = placement(info, shares, info["cards"], [3, 1], {MAIN: 3, PEER: 1})
        self.assertEqual(got["gpus"], [{"ordinal": 3, **tier(2048, 0, 4096 * MIB, (12 << 30) - 4096 * MIB)},
                                       {"ordinal": 1, **tier(1024, 0, 2048 * MIB, (3 << 30) - 2048 * MIB)}])
        self.assertEqual(got["memory"], tier(14336 - 3072, 0, 8192 * MIB, (1 << 30) + (1 << 29)))
        self.assertEqual(got["disk"], tier())
        # no sampler: the engine's CUDA ordinals as CUDA_VISIBLE_DEVICES lists them
        self.assertEqual([g["ordinal"] for g in placement(info, shares, info["cards"], [3, 1])["gpus"]], [3, 1])
        self.assertEqual([g["ordinal"] for g in placement(info, shares, info["cards"])["gpus"]], [0, 1])

    def test_the_weights_stay_put_when_the_expert_cache_is_resized(self):
        """The share counts the cache the start filled: a later cache size moves the experts' bytes, not the weights'."""
        info = {"gpus": MAIN, "cards": f"{MAIN}/480/-/3351/32", "ram_experts_mib": 0, "spill_experts": 14880,
                "spill_total": 15360, "spill_bytes": 1}
        got = placement(info, {"cuda0": 17835970760}, f"{MAIN}/960/-/6702/32")
        self.assertEqual(got["gpus"][0]["experts"], 480)
        self.assertEqual(got["gpus"][0]["bytes"], 3351 * MIB)
        self.assertEqual(got["gpus"][0]["weights_bytes"], 17835970760 - 6702 * MIB)

    def test_a_dense_model_has_only_weights(self):
        info = {"gpus": MAIN, "gpu_weight_bytes": 13 << 30, "host_weight_bytes": 0, "host_embedding_bytes": 1 << 30,
                "spill_experts": 0, "spill_total": 0, "spill_bytes": 0}
        want = {"gpus": [{"ordinal": 0, **tier(weights=13 << 30)}], "memory": tier(weights=1 << 30), "disk": tier()}
        self.assertEqual(placement(info), want)                 # no load log: the INFO words
        self.assertEqual(placement(info, {"cuda0": 13 << 30, "ram": 1 << 30}), want)

    def test_a_tier_that_lists_no_card_puts_its_slots_on_the_main_card(self):
        info = {"gpus": MAIN, "expert_slots": 2700, "ram_experts_mib": 300, "spill_experts": 0, "spill_total": 3072,
                "spill_bytes": 0}
        got = placement(info)
        self.assertEqual(got["gpus"][0]["experts"], 2700)
        self.assertEqual(got["memory"]["experts"], 372)

    def test_nothing_reported_is_none(self):
        self.assertIsNone(placement({}))
        self.assertIsNone(placement({"engine": "1.2.1", "context": 8192}))
        self.assertIsNone(placement(None))

    def test_odd_words_do_not_raise(self):
        info = {"gpus": "garbage", "cards": "x/y/z", "spill_total": 10, "spill_experts": "n", "ram_experts_mib": -4}
        self.assertEqual(placement(info), {"gpus": [], "memory": tier(10), "disk": tier()})


class Narrator(unittest.TestCase):
    def test_the_start_s_shares_reach_the_caller(self):
        from serve.engine.progress import narrate_start
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "engine.log")
            with open(log, "w") as f:
                f.write("basalt load: total 300\nbasalt load: share cuda0 0 200\nbasalt load: share ram 0 100\n"
                        "basalt load: share cuda0 200 200\nbasalt load: share n-gram table 0 0\n")
            done, shares = threading.Event(), {}
            done.set()
            narrate_start(log, 0, done, out=io.StringIO(), shares=shares)
        self.assertEqual(shares, {"cuda0": 200, "ram": 100, "n-gram table": 0})


class Status(unittest.TestCase):
    def service(self, engine):
        tok = ByteTokenizer()
        return Service(engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))

    def test_v1_status_carries_the_placement(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hi.")
        engine.info = {"gpus": MAIN, "cards": f"{MAIN}/96/-/700/8", "ram_experts_mib": 64, "spill_experts": 32,
                       "spill_total": 256, "spill_bytes": 32 * MIB}
        engine.load_shares, engine.first_cards = {"cuda0": 1 << 30, "ram": 1 << 20}, engine.info["cards"]
        s = self.service(engine).v1_status()
        self.assertEqual(s["placement"]["gpus"][0]["experts"], 96)
        self.assertEqual(s["placement"]["memory"]["experts"], 128)
        self.assertEqual(s["placement"]["disk"]["experts"], 32)
        self.assertEqual(s["placement"]["gpus"][0]["weights_bytes"], (1 << 30) - 700 * MIB)

    def test_no_model_loaded_is_none(self):
        engine = MockEngine(ByteTokenizer(), "Hi.")
        engine.info = {"spill_total": 256}
        engine.alive = lambda: False
        self.assertIsNone(self.service(engine).v1_status()["placement"])

    def test_a_sleeping_model_is_none(self):
        engine = MockEngine(ByteTokenizer(), "Hi.")
        engine.info, engine.asleep = {"spill_total": 256}, True
        self.assertIsNone(self.service(engine).v1_status()["placement"])

    def test_an_engine_that_says_nothing_is_none(self):
        self.assertIsNone(self.service(MockEngine(ByteTokenizer(), "Hi.")).v1_status()["placement"])


if __name__ == "__main__":
    unittest.main()
