"""Pool replica RAM-table share token propagation."""

import unittest

from serve.engine.vision import child_env
from serve.server import replica_configs


class PoolRamTableShare(unittest.TestCase):
    def test_replica_configs_share_ram_table_token(self):
        base = {
            "model_name": "m",
            "log": "/tmp/engine.log",
            "args": ["--ple-io", "ram"],
            "items": ["ctx=32768"],
            "gpu": [0, 1],
            "pool_plans": [
                {"devices": [0], "cards": [{"smi": 0, "visible": 0}], "notes": []},
                {"devices": [1], "cards": [{"smi": 1, "visible": 1}], "notes": []},
            ],
        }
        reps = replica_configs(base)
        self.assertEqual(len(reps), 2)
        tok0 = reps[0].get("ram_table_share")
        tok1 = reps[1].get("ram_table_share")
        self.assertTrue(tok0 and tok0 == tok1)
        self.assertEqual(child_env(reps[0]).get("BASALT_RAM_TABLE_SHARE"), tok0)
        self.assertEqual(child_env(reps[1]).get("BASALT_RAM_TABLE_SHARE"), tok1)

        single = {k: v for k, v in base.items() if k != "pool_plans"}
        self.assertNotIn("BASALT_RAM_TABLE_SHARE", child_env(single))


if __name__ == "__main__":
    unittest.main()
