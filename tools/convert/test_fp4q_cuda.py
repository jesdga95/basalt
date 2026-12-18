"""Tests for fp4q_cuda.py and checkpoint_qwen35.fp4q_bf16: library naming, CPU fallback, and bit-exact GPU parity when
the shared library is built and a GPU answers.

    python3 tools/convert/test_fp4q_cuda.py
    python3 -m unittest discover -s tools/convert -p 'test_fp4q_cuda.py'"""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_qwen35 as Q  # noqa: E402
import fp4q_cuda  # noqa: E402
import model_sections as S  # noqa: E402

GPU_PROBE = """
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import checkpoint_qwen35 as Q
import fp4q_cuda
import model_sections as S

u0 = np.zeros((2, 16), dtype="<u2")
if fp4q_cuda.rows_bf16(u0, 2, 16, np.float32(1)) is None:
    raise SystemExit(77)
assert fp4q_cuda.rows_bf16(u0[:1], 2, 16, np.float32(1)) is None

rng = np.random.default_rng(19)
cases = [
    np.zeros((8, 64), dtype=np.float32),
    (rng.standard_normal((33, 112)) * 0.2).astype(np.float32),
    (rng.standard_normal((128, 704)) * 3.5).astype(np.float32),
    np.array([[0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
               -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 5000.0]], dtype=np.float32),
]
for x in cases:
    u = (x.view(np.uint32) >> 16).astype("<u2")
    bf = S._bf16_to_f32(u).reshape(x.shape)
    gs = Q.fp4q_global(float(np.abs(bf).max()))
    want_c, want_s = Q.fp4q_rows(bf, gs)
    got = fp4q_cuda.rows_bf16(u, x.shape[0], x.shape[1], gs)
    assert got is not None
    np.testing.assert_array_equal(got[0], want_c)
    np.testing.assert_array_equal(got[1], want_s)
"""


class Fp4qCudaTest(unittest.TestCase):
    def test_library_path_names_the_platform_shared_library(self):
        self.assertEqual(fp4q_cuda.library_path(windows=True).name, "fp4q_cuda.dll")
        self.assertEqual(fp4q_cuda.library_path(windows=False).name, "libfp4q_cuda.so")

    def test_missing_library_and_forked_child_fall_back_to_cpu(self):
        rng = np.random.default_rng(3)
        u = (rng.standard_normal((4, 64)).astype(np.float32).view(np.uint32) >> 16).astype("<u2")
        x = S._bf16_to_f32(u).reshape(4, 64)
        gs = Q.fp4q_global(float(np.abs(x).max()))
        want_c, want_s = Q.fp4q_rows(x, gs)

        with mock.patch.object(fp4q_cuda, "_LIB", None), mock.patch.object(fp4q_cuda, "_PID", None), \
             mock.patch.object(fp4q_cuda, "library_path", return_value=HERE / "missing_fp4q_cuda.so"):
            self.assertIsNone(fp4q_cuda.rows_bf16(u, 4, 64, gs))
            got_c, got_s = Q.fp4q_bf16(u, x, gs)
            np.testing.assert_array_equal(got_c, want_c)
            np.testing.assert_array_equal(got_s, want_s)

        with mock.patch.object(fp4q_cuda, "_LIB", object()), mock.patch.object(fp4q_cuda, "_PID", -1):
            self.assertIsNone(fp4q_cuda.rows_bf16(u, 4, 64, gs))

    def test_mismatched_buffer_size_falls_back_without_calling_c(self):
        class GuardedLib:
            def fp4q_rows(self, *_args):
                raise AssertionError("C entry point must not be called on a short buffer")

        rng = np.random.default_rng(7)
        u = (rng.standard_normal((4, 64)).astype(np.float32).view(np.uint32) >> 16).astype("<u2")
        x = S._bf16_to_f32(u).reshape(4, 64)
        gs = Q.fp4q_global(float(np.abs(x).max()))
        want_c, want_s = Q.fp4q_rows(x, gs)
        with mock.patch.object(fp4q_cuda, "_load", return_value=GuardedLib()):
            self.assertIsNone(fp4q_cuda.rows_bf16(u[:2], 4, 64, gs))
            self.assertIsNone(fp4q_cuda.rows_bf16(u, 0, 64, gs))
            got_c, got_s = Q.fp4q_bf16(u[:2], x, gs)
            np.testing.assert_array_equal(got_c, want_c)
            np.testing.assert_array_equal(got_s, want_s)

    def test_gpu_matches_cpu_reference_bit_for_bit_when_available(self):
        # Run in a child process so the test runner never opens a CUDA context before later multiprocessing.Pool tests.
        proc = subprocess.run([sys.executable, "-c", GPU_PROBE, str(HERE), str(HERE.parent)],
                              capture_output=True, text=True)
        if proc.returncode == 77:
            self.skipTest("fp4q_cuda shared library not built or no GPU available")
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
