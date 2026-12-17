#!/usr/bin/env python3
import sys
sys.dont_write_bytecode = True
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'expert_cache'))
try:
    import torch
except ImportError:
    gradient_replay = None
else:
    import gradient_replay


class ReplayTests(unittest.TestCase):
    def test_reservoir_is_bounded_and_stores_soft_logits(self):
        if gradient_replay is None:
            self.skipTest('CPU PyTorch is optional')
        buffer = gradient_replay.ReplayBuffer(4, capacity=8, seed=3)
        for i in range(40):
            buffer.add(np.full((1, 4), i, dtype=np.float32), [i % 4], [i % 2], [i / 40])
        stats = buffer.stats()
        self.assertEqual(buffer.count, 8)
        self.assertEqual(stats['seen'], 40)
        self.assertLessEqual(stats['occupied_bytes'], stats['allocated_bytes'])
        self.assertTrue(np.isfinite(buffer.sample(8)[3]).all())

    def test_capture_placement_flags(self):
        import capture
        self.assertEqual(capture.fixed_homes_flags(SimpleNamespace(main_homes=0)), ['--diag-tier-homes', '0'])
        self.assertEqual(capture.fixed_homes_flags(SimpleNamespace(main_homes=-1)), [])

    def test_reference_package_contains_runtime_definition_and_training(self):
        if gradient_replay is None:
            self.skipTest('CPU PyTorch is optional')
        import recurrent
        spec = importlib.util.spec_from_file_location('reference_training', ROOT / 'policies' / 'gru_residual' / 'training.py')
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        torch.manual_seed(7)
        model = recurrent.ContextRecurrentPolicy(2, 4, 16, 56, 2, 2)
        learner = type('Learner', (), {})()
        learner.model = gradient_replay.ResidualAdapter(hidden=64)
        learner.horizons = (1, 4, 16, 64)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / 'base.pt'
            recurrent.save_checkpoint(model, type('Args', (), {'corpus': 'synthetic'})(), base)
            adapter = root / 'adapter.pt'
            gradient_replay.export_residual_adapter(learner, base, adapter, {'synthetic': True})
            report = reference.write_package(model, adapter, root / 'package', None)
            manifest = json.loads((root / 'package' / 'policy.json').read_text())
            architecture = json.loads((root / 'package' / 'architecture.json').read_text())
            training = json.loads((root / 'package' / 'training.json').read_text())
            self.assertEqual(manifest['architecture']['name'], architecture['name'])
            self.assertEqual(training['entry_point'], 'train')
            self.assertFalse(training['residual']['runtime_online_learning'])
            self.assertEqual(report['layers'], 2)
            self.assertEqual(report['experts'], 4)
            self.assertEqual(report['residual_hidden'], 64)
            self.assertGreater((root / 'package' / 'weights.rmodel').stat().st_size, 44)


if __name__ == '__main__':
    unittest.main()
