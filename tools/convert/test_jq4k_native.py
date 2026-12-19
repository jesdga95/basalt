"""The compiled plain-path JQ4_K kernel (tools/convert/jq4k.c, loaded by jq4k_native.py) and the shared scheduling
window: byte-identical to the numpy reference over varied data, the dispatcher's native path == the reference
path, and one bounded window across every layer keeps ordering, mixes copy/JQ4 layers and surfaces job errors.

    python3 -m unittest discover -s tools/convert -p 'test_jq4k_native.py'"""
import os
import random
import sys
import time
import unittest
from multiprocessing.pool import ThreadPool
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checkpoint_experts as E  # noqa: E402
import jq4k_native  # noqa: E402
import model_sections as S  # noqa: E402
import quant_codecs as Q  # noqa: E402


def _bf16(x):
    return (x.astype(np.float32).view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)


def _reference(x):
    os.environ["JQ4K_NATIVE"] = "0"
    jq4k_native._fn = None
    try:
        return Q.jq4_k(x)
    finally:
        os.environ["JQ4K_NATIVE"] = "1"
        jq4k_native._fn = None


class NativeKernelTest(unittest.TestCase):
    """jq4k.c == quant_codecs.jq4_k, byte for byte (the build flags -ffp-contract=off / no -ffast-math are what
    keep numpy's float32 pairwise-sum order)."""

    @classmethod
    def setUpClass(cls):
        cls.native = staticmethod(jq4k_native.load())

    def regimes(self):
        rng = np.random.default_rng(42)
        n = 3000 * 256
        z = _bf16(rng.standard_normal(n) * 0.02).reshape(-1, 256)
        z[::7] = 0
        z[1::11, :16] = 0
        z[2::13] = 1e-20
        z[3::17, 5] = 0.5
        return {"gauss": _bf16(rng.standard_normal(n) * 0.02),
                "student-t3": _bf16(rng.standard_t(3, n) * 0.02),
                "laplace": _bf16(rng.laplace(0, 1e-3, n)),
                "zeros/tiny/outlier": z.reshape(-1),
                "scale mix": _bf16(rng.standard_normal(n).reshape(-1, 256) * 10.0 ** rng.integers(-5, 2, (3000, 1))).reshape(-1),
                "large": _bf16(rng.standard_normal(n) * 1e3),
                "tiny": _bf16(rng.standard_normal(n) * 1e-30)}

    def test_byte_identical_regimes(self):
        if self.native is None:
            self.skipTest("the kernel did not build (gcc?)")
        for k, x in self.regimes().items():
            with self.subTest(regime=k):
                self.assertEqual(_reference(x), self.native(x))

    def test_dispatcher_native_path(self):
        if self.native is None:
            self.skipTest("the kernel did not build (gcc?)")
        rng = np.random.default_rng(7)
        x = (rng.standard_t(3, 500 * 256) * 0.02).astype(np.float32)
        self.assertEqual(Q.jq4_k(x), _reference(x))       # the default env takes the native path


class SharedWindowTest(unittest.TestCase):
    """ExpertsJq4.parts: ONE bounded window across every layer, 4x workers deep by default; each layer's Stream
    still carries its own jobs' results in order, copy layers stay copies, and a job's message surfaces."""

    @staticmethod
    def make(layers):
        o = object.__new__(E.ExpertsJq4)
        o.GROUP, o.n_expert, o.stats, o.layers = 4, 16, None, frozenset(layers)
        o.layout = [(l, 47, 47, 0, 5, 100 * l) for l in range(4)]
        o.base_path, o.base_off = "base.bin", 0
        o.entries = [[[(l, e)] for e in range(16)] for l in range(4)]
        return o

    @staticmethod
    def fake_job(args):
        entries, _ = args
        time.sleep(random.random() * 0.01)                  # out-of-order completion
        return f"{entries[0][0][0]},{entries[0][0][1]};".encode()

    def test_mixed_layout_ordering(self):
        with ThreadPool(8) as pool, mock.patch.object(E, "_jq4_expert_job", self.fake_job):
            parts = list(self.make({0, 1, 3}).parts(pool, depth=6))
            self.assertEqual([isinstance(p, tuple) for p in parts], [False, False, True, False])
            self.assertEqual(parts[2], ("base.bin", 200, 5 * 16))
            for l in (0, 1, 3):
                self.assertEqual(b"".join(parts[l].chunks).decode(),
                                 "".join(f"{l},{s};" for s in range(0, 16, 4)), (l,))

    def test_error_path(self):
        def bad(args):
            return "an expert matrix with a non-finite value" if args[0][0][0][0] == 1 else b"x"

        with ThreadPool(8) as pool, mock.patch.object(E, "_jq4_expert_job", bad):
            parts = list(self.make({0, 1}).parts(pool, depth=6))
            b"".join(parts[0].chunks)
            with self.assertRaises(S.ConvertError) as cm:
                b"".join(parts[1].chunks)
        self.assertIn("layer 1", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
