"""GET /v1/status placement: where the loaded model's experts and other weights live, from the engine's own figures."""
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.engine.placement import placement, pool_placement
from serve.engine.process import ProcessEngine
from serve.engine.progress import narrate_start
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.util.text import ByteTokenizer

MAIN, PEER = "0000:01:00.0", "0000:02:00.0"
MIB = 1 << 20
SPREAD = [{"of": 384, "main": 24, "peer": 0, "ram": 16, "file": 344, "vram_gib": 6.54}]


def tier(experts=0, copies=0, bytes_=0, weights=0):
    return {"experts": experts, "copies": copies, "bytes": bytes_, "weights_bytes": weights}


class Builder(unittest.TestCase):
    def test_moe_experts_across_vram_ram_and_file(self):
        """24 of 384 experts a layer on the card, 16 in RAM, the rest on the file: 40 layers."""
        info = {"gpus": MAIN, "cards": f"{MAIN}/960/-/6702/32", "expert_slots": 960, "ram_experts_mib": 5706,
                "spill_experts": 13760, "spill_total": 15360, "spill_bytes": 121084477440}
        shares = {"cuda0": 17835970760, "ram": 4545269760}
        got = placement(info, shares, info["cards"], [0], {MAIN: 0}, SPREAD)
        self.assertEqual(got, {"gpus": [{"ordinal": 0, **tier(960, 0, 6702 * MIB, 17835970760 - 6702 * MIB)}],
                               "memory": tier(640, 0, 5706 * MIB, None),   # the ram share is the experts'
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
        self.assertEqual(got["memory"], tier(14336 - 3072, None, 8192 * MIB, None))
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

    def test_a_ram_tier_of_every_expert_is_not_in_the_weights_too(self):
        """A 26B start with all 30 x 128 experts in RAM and 40 a layer copied to the card: the ram share is the RAM
        tier and the embedding, and the card's share has none of its copies, which are made after the load."""
        info = {"gpus": MAIN, "cards": f"{MAIN}/1200/-/3830/0", "expert_slots": 1200, "ram_experts_mib": 12251,
                "spill_experts": 0, "spill_total": 3840, "spill_bytes": 0}
        homes = [{"of": 128, "main": 0, "peer": 0, "ram": 128, "file": 0, "vram_gib": 3.74}]
        got = placement(info, {"cuda0": 2867430420, "ram": 14322823168}, info["cards"], homes=homes)
        self.assertEqual(got["gpus"][0], {"ordinal": 0, **tier(1200, 0, 3830 * MIB, 2867430420)})
        self.assertEqual(got["memory"], tier(2640, 1200, 12251 * MIB, 14322823168 - 12251 * MIB))
        attached = placement(info, {"cuda0": 2867430420, "ram": 1476395008}, info["cards"], homes=homes)
        self.assertIsNone(attached["memory"]["weights_bytes"])  # a shared RAM tier another process loaded

    def test_copies_beside_the_homes_are_not_taken_off_the_share(self):
        """273 of 384 experts a layer have their home on the card, and 38 more a layer are copies of RAM's 111."""
        info = {"gpus": MAIN, "cards": f"{MAIN}/12440/-/86800/0", "ram_experts_mib": 30000, "spill_experts": 0,
                "spill_total": 15360, "spill_bytes": 0}
        homes = [{"of": 384, "main": 273, "peer": 0, "ram": 111, "file": 0, "vram_gib": 74.5}]
        got = placement(info, {"cuda0": 90 << 30, "ram": 30 << 30}, info["cards"], homes=homes)
        self.assertEqual(got["gpus"][0]["weights_bytes"], (90 << 30) - int(74.5 * (1 << 30)))
        self.assertEqual((got["memory"]["experts"], got["memory"]["copies"]), (15360 - 12440, 38 * 40))
        self.assertIsNone(got["memory"]["weights_bytes"])
        del homes[0]["vram_gib"]
        self.assertIsNone(placement(info, {"cuda0": 90 << 30}, info["cards"], homes=homes)["gpus"][0]["weights_bytes"])

    def test_more_copy_slots_than_ram_experts_leaves_ram_open(self):
        """20 of 384 experts a layer have their home on the card, which has 25 more slots for copies of RAM's 24."""
        info = {"gpus": MAIN, "cards": f"{MAIN}/1800/-/12591/-", "ram_experts_mib": 8392, "spill_experts": 13600,
                "spill_total": 15360, "spill_bytes": 119676518400}
        homes = [{"of": 384, "main": 20, "peer": 0, "ram": 24, "file": 340, "vram_gib": 5.49}]
        got = placement(info, {"cuda0": 16703570120, "ram": 6819655680}, info["cards"], homes=homes)
        self.assertEqual(got["gpus"][0]["experts"], 1800)
        self.assertEqual(got["memory"], tier(None, None, 8392 * MIB, None))
        self.assertEqual(got["disk"]["experts"], 13600)

    def test_a_tier_a_card_is_known_only_when_all_slots_are_copies(self):
        info = {"gpus": f"{MAIN},{PEER}", "cards": f"{MAIN}/300/-/900/-;{PEER}/200/-/600/-", "ram_experts_mib": 9000,
                "spill_experts": 0, "spill_total": 3840, "spill_bytes": 0}
        shares, none = {"cuda0": 1 << 30, "cuda1": 2 << 30}, {"of": 128, "main": 0, "peer": 0, "ram": 128, "file": 0}
        got = placement(info, shares, info["cards"], homes=[none, none])
        self.assertEqual([g["weights_bytes"] for g in got["gpus"]], [1 << 30, 2 << 30])
        self.assertEqual(got["memory"]["copies"], 500)
        got = placement(info, shares, info["cards"], homes=[none, dict(none, main=8)])
        self.assertEqual([g["weights_bytes"] for g in got["gpus"]], [None, None])
        self.assertIsNone(got["memory"]["copies"])

    def test_no_cards_line_counts_the_cache_once(self):
        info = {"gpus": MAIN, "expert_slots": 2700, "expert_cache_mib": 6000, "spill_total": 3072}
        got = placement(info, {"cuda0": 18 << 30})
        self.assertEqual(got["gpus"], [{"ordinal": 0, **tier(2700, 0, 6000 * MIB, (18 << 30) - 6000 * MIB)}])
        self.assertEqual(got, placement(dict(info, cards=f"{MAIN}/2700/-/6000/-"), {"cuda0": 18 << 30}))
        del info["expert_cache_mib"]                            # its bytes are not known, so neither is the split
        self.assertEqual(placement(info, {"cuda0": 18 << 30})["gpus"][0], {"ordinal": 0, **tier(2700, 0, None, None)})

    def test_no_word_on_the_cards_experts_is_unknown(self):
        got = placement({"gpus": MAIN, "spill_total": 3072, "ram_experts_mib": 9}, {"cuda0": 18 << 30, "ram": 9 * MIB})
        self.assertEqual(got["gpus"][0], {"ordinal": 0, **tier(None, 0, None, None)})
        self.assertEqual(got["memory"], tier(None, None, 9 * MIB, None))

    def test_no_cards_line_leaves_a_second_card_open(self):
        info = {"gpus": f"{MAIN},{PEER}", "expert_slots": 3000, "expert_slots_primary": 2000, "expert_cache_mib": 6000,
                "expert_cache_primary_mib": 4000, "spill_total": 3072}
        got = placement(info, {"cuda0": 18 << 30, "cuda1": 9 << 30})
        self.assertEqual(got["gpus"], [{"ordinal": 0, **tier(2000, 0, 4000 * MIB, (18 << 30) - 4000 * MIB)},
                                       {"ordinal": 1, **tier(None, 0, None, None)}])
        self.assertEqual(got["memory"]["experts"], 72)

    def test_no_word_on_two_cards_leaves_both_open(self):
        info = {"gpus": f"{MAIN},{PEER}", "spill_total": 3072}
        shares = {"cuda0": 18 << 30, "cuda1": 9 << 30}
        unknown = tier(None, 0, None, None)
        self.assertEqual(placement(info, shares)["gpus"], [{"ordinal": 0, **unknown}, {"ordinal": 1, **unknown}])
        got = placement({**info, "expert_slots": 0}, shares)    # the engine said there are none: the shares are weights
        self.assertEqual(got["gpus"], [{"ordinal": 0, **tier(weights=18 << 30)}, {"ordinal": 1, **tier(weights=9 << 30)}])

    def test_no_shares_is_unknown_not_zero(self):
        info = {"gpus": MAIN, "cards": f"{MAIN}/960/-/7000/-", "ram_experts_mib": 6144, "spill_total": 3072}
        got = placement(info, {}, info["cards"])
        self.assertIsNone(got["gpus"][0]["weights_bytes"])
        self.assertIsNone(got["memory"]["weights_bytes"])
        got = placement({"gpus": f"{MAIN},{PEER}", "gpu_weight_bytes": 20 << 30})
        self.assertEqual([g["weights_bytes"] for g in got["gpus"]], [None, None])   # not all of it on the first card

    def test_weights_staged_in_ram_for_the_cards_are_in_neither(self):
        got = placement({"gpus": MAIN, "spill_total": 0}, {"cuda0": 5, "ram": 7, "tp2 k-split weights": 9})
        self.assertEqual((got["gpus"][0]["weights_bytes"], got["memory"]["weights_bytes"]), (None, 7))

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
        self.assertEqual(placement(info), {"gpus": [], "memory": tier(10, weights=None), "disk": tier()})


class Narrator(unittest.TestCase):
    def test_the_start_s_shares_reach_the_caller(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "engine.log")
            with open(log, "w") as f:
                f.write("basalt load: planning\nbasalt gemma4: expert homes of 128 per layer: main card 9, second card 0, "   # a try
                        "RAM 119, file 0; main card copies 0\nbasalt load: share cuda1 0 5\nbasalt load: planning\n")   # that failed
                f.write("basalt gemma4: expert homes of 128 per layer: main card 0, second card 0, RAM 128, file 0; main card "
                        "copies 40 (34839 MiB free as the tier opened)\nbasalt gemma4: VRAM expert tier 3.74 GiB, 40 of 128 "
                        "experts per layer (31%); CPU pool 17 workers\n")
                f.write("basalt load: total 300\nbasalt load: share cuda0 0 200\nbasalt load: share ram 0 100\n"
                        "basalt load: share cuda0 200 200\nbasalt load: share n-gram table 0 0\n")
            done, shares, homes = threading.Event(), {}, []
            done.set()
            narrate_start(log, 0, done, out=io.StringIO(), shares=shares, homes=homes)
        self.assertEqual(shares, {"cuda0": 200, "ram": 100, "n-gram table": 0})
        self.assertEqual(homes, [{"of": 128, "main": 0, "peer": 0, "ram": 128, "file": 0, "vram_gib": 3.74}])


class Pool(unittest.TestCase):
    def test_the_replicas_are_added_up(self):
        a = {"gpus": [{"ordinal": 0, **tier(960, 0, 7, 3)}], "memory": tier(100, 10, 5, 2), "disk": tier(1, 0, 9)}
        b = {"gpus": [{"ordinal": 1, **tier(400, 0, 4, 3)}], "memory": tier(660, 10, 6, None), "disk": tier(1, 0, 9)}
        self.assertEqual(pool_placement([a, None, b]), {
            "gpus": [*a["gpus"], *b["gpus"]], "memory": tier(760, 20, 11, None), "disk": tier(2, 0, 18)})
        self.assertEqual(pool_placement([None, b]), b)
        self.assertIsNone(pool_placement([None, None]))

    def test_v1_status_has_every_loaded_replica(self):
        tok, services = ByteTokenizer(), []
        for at, slots in enumerate((960, 400)):
            engine, bus = MockEngine(tok, "Hi."), (MAIN, PEER)[at]
            engine.info = {"gpus": bus, "cards": f"{bus}/{slots}/-/700/8", "spill_total": 1000, "spill_experts": 0}
            engine.load_shares, engine.first_cards = {"cuda0": (at + 1) << 30}, engine.info["cards"]
            services.append(Service(engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")))
            services[-1].gpu_index, services[-1].gpu_indices = at, [at]
        services[1].share_model_state(services[0])
        httpd = serve(Router([services[0]], pools={services[0]: services}), port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def read():
            with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/v1/status", timeout=30) as r:
                return json.loads(r.read())["placement"]

        got = read()
        self.assertEqual([g["experts"] for g in got["gpus"]], [960, 400])
        self.assertEqual(got["memory"]["experts"], 640)
        services[0].engine.alive = lambda: False
        self.assertEqual([g["experts"] for g in read()["gpus"]], [400])


class Restart(unittest.TestCase):
    ENGINE = """
import pathlib, sys, time
runs = pathlib.Path(sys.argv[1]); again = runs.exists(); runs.touch()
print("INFO engine=fake gpus=0000:01:00.0 spill_total=3072 ram_experts_mib=5000 expert_slots=" + ("400" if again else "960"))
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("STATS") and not again:
        print("INFO cards=0000:01:00.0/960/-/7000/-", flush=True)
    elif raw.startswith("QUIT"):
        break
"""

    def test_a_new_engine_does_not_get_the_old_one_s_cards(self):
        popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as d:
            command = [sys.executable, "-c", self.ENGINE, os.path.join(d, "ran")]
            with mock.patch("serve.engine.process.subprocess.Popen", side_effect=lambda args, **kw: popen(command, **kw)):
                engine = ProcessEngine("engine", [])
                self.addCleanup(engine.close)
                for _ in range(200):
                    if engine.first_cards:
                        break
                    time.sleep(0.05)
                self.assertEqual(placement(engine.info, {}, engine.first_cards)["gpus"][0]["experts"], 960)
                engine.restart()
                self.assertNotIn("cards", engine.info)
                self.assertEqual(placement(engine.info, {}, engine.first_cards)["gpus"][0]["experts"], 400)
                engine.close()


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
