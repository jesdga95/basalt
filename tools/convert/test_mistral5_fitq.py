import os
import unittest
from importlib.util import find_spec

import numpy as np


class FitqTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('BASALT_FITQ_NANO'), 'set BASALT_FITQ_NANO to a real FITQ folder')
    def test_real_checkpoint(self):
        from mistral5_fitq import Checkpoint, Experts, Plan, M, mxfp4
        ck = Checkpoint(os.environ['BASALT_FITQ_NANO'])
        g = M.Geometry(ck.params)
        self.assertFalse(g.mtp)
        plan = Plan(ck, g, False)
        checked = set()
        for _, kind, shape, spec, _ in plan.items:
            if kind != 'MXFP8':
                continue
            kinds = tuple(ck.reader.tensors[ck.key(s)]['kind'] for s in spec[1])
            if kinds not in checked:
                self.assertEqual(sum(map(len, plan.mx_chunks(spec))), plan.type_bytes(kind, shape))
                checked.add(kinds)
        self.assertTrue(checked)
        experts = Experts(ck, g)
        seen = set()
        for key, shape in experts.matrices():
            r = ck.reader.tensors[key]
            pair = (r['code'], tuple(shape))
            if pair in seen:
                continue
            seen.add(pair)
            x = ck.decoder.matrix(key)
            np.testing.assert_array_equal(x.cpu().numpy(), ck.reader.decode(key)[2])
            self.assertEqual(len(mxfp4(x)), shape[0] * shape[1] // 32 * 17)
        self.assertTrue(seen)

    def test_invalid_pattern(self):
        from mistral5_fitq import layer_map, ConvertError
        with self.assertRaises(ConvertError):
            layer_map('EM*')

    def test_layer_map(self):
        from mistral5_fitq import layer_map
        self.assertEqual(layer_map('M-M*EME'), [0, 0, 1, 2, 2, 3, 3])

    @unittest.skipUnless(find_spec('torch'), 'optional FITQ converter dependency')
    def test_mxfp4(self):
        import torch
        from mistral5_fitq import mxfp4
        row = [0, .5, 1, 1.5, 2, 3, 4, 6] * 2
        x = torch.tensor([row + [-v for v in row]], dtype=torch.float32)
        self.assertEqual(mxfp4(x), bytes([127] + [0, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7] * 2))
        self.assertEqual(mxfp4(x * 2)[0], 128)
        self.assertEqual(mxfp4(x * 0)[1:], bytes(16))

    @unittest.skipUnless(find_spec('torch'), 'optional FITQ converter dependency')
    def test_rotation(self):
        import torch
        from mistral5_fitq import unrotate
        x = torch.tensor([[2., 0.], [0., 0.]])
        np.testing.assert_allclose(unrotate(x, 2, 2, torch.tensor([1, -1]), torch.tensor([-1, 1])),
                                   [[-1, 1], [1, -1]])
