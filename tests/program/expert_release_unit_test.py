#!/usr/bin/env python3
"""Build-time Expert Release unit tests: no GPU or live server required."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from serve.engine.process_control import EngineControl
from serve.service_load import ServiceLoad


class ExpertReleaseUnitTest(unittest.TestCase):
    def make_control(self, reply=None):
        c = object.__new__(EngineControl)
        self.commands = []
        def fake(command, timeout=30.0):
            self.commands.append(command)
            return dict(reply or {"action": "release", "bytes": 0, "experts": 0, "released": False})
        c._experts_command = fake
        return c

    def test_release_commands(self) -> None:
        c = self.make_control()
        c.experts("RELEASE", -1, -1, None)
        self.assertEqual(self.commands[-1], "EXPERTS RELEASE -1 -1")
        c.experts("RELEASE", 1, 5 * 1024, 2 * 1024)
        self.assertEqual(self.commands[-1], "EXPERTS RELEASE 1 5120 2048")
        c.experts("RELEASE", -1, None, 1024)
        self.assertEqual(self.commands[-1], "EXPERTS RELEASE -1 -1 1024")
        c.experts("RELOAD", -1)
        self.assertEqual(self.commands[-1], "EXPERTS RELOAD -1")
        with self.assertRaises(ValueError):
            c.experts("BOGUS", -1)

    def test_status_parses_multiple_cards(self) -> None:
        c = self.make_control({"cards": "1:2160:25769803776:31402045440:5632241664:1777:383;2:1000:1024:2048:1024:0:1000", "released": True})
        out = c.experts_status()
        self.assertEqual(out["cards"], [
            {"gpu": 1, "slots": 2160, "bytes": 25769803776, "capacity_bytes": 31402045440,
             "released_bytes": 5632241664, "resident_experts": 1777, "released_experts": 383},
            {"gpu": 2, "slots": 1000, "bytes": 1024, "capacity_bytes": 2048,
             "released_bytes": 1024, "resident_experts": 0, "released_experts": 1000},
        ])
        self.assertEqual(self.commands[-1], "EXPERTS STATUS")
        empty = self.make_control({"cards": "none"}).experts_status()
        self.assertEqual(empty["cards"], [])

    def test_service_status_derives_released_from_cards(self) -> None:
        class Engine:
            def __init__(self, cards):
                self.info = {"experts": {"released": False, "cards": cards}}
            def alive(self):
                return True
            def experts_status(self):
                return {"action": "status", "cards": self.info["experts"]["cards"]}

        class Svc:
            model = "DeepSeek-V4.1"
            loaded = lambda self: True
            experts_status = ServiceLoad.experts_status

        cards = [{"gpu": 1, "released_bytes": 1024, "released_experts": 2}]
        svc = Svc(); svc.engine = Engine(cards)
        self.assertIs(svc.experts_status()["released"], True)
        svc.engine = Engine([{"gpu": 1, "released_bytes": 0, "released_experts": 0}])
        self.assertIs(svc.experts_status()["released"], False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
