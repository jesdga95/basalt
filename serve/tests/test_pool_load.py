"""Pool launch admission and rollback."""
import os
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

from serve import pool_load
from serve.router import Router


class PoolLoad(unittest.TestCase):
    def test_parallel_pool_load_overlaps_and_rolls_back(self):
        class FakeReplica:
            def __init__(self, name, barrier, fail=False):
                self.model_name, self.barrier, self.fail = name, barrier, fail
                self.engine = self.model = name
                self.before_load, self.loading, self.swapped_out = None, True, 0

            def load(self):
                self.barrier.wait(timeout=10)   # serial loads would break the barrier and fail here
                if self.fail:
                    raise RuntimeError(f"{self.model_name} failed")

            def swap_out(self):
                self.swapped_out += 1

        def swap(replicas):
            router = types.SimpleNamespace(cache=None, replicas_for=lambda _: replicas)
            with mock.patch("serve.router.parallel_loads_admitted", return_value=True):
                return Router._swap(router, None, replicas[0], 0)

        barrier = threading.Barrier(2)
        ok = [FakeReplica("a", barrier), FakeReplica("b", barrier)]
        self.assertIsNone(swap(ok))
        self.assertEqual([r.swapped_out for r in ok], [0, 0])
        self.assertFalse(any(r.loading for r in ok))

        bad = [FakeReplica("a", barrier), FakeReplica("b", barrier, fail=True)]
        self.assertRegex(str(swap(bad)), "b failed")
        self.assertFalse(any(r.loading for r in bad))
        self.assertEqual([r.swapped_out for r in bad], [1, 1])   # every entered replica is rolled back

    def test_nested_cgroup(self):
        # the keys are spelled the way Path spells them here, so the fake answers on Windows too
        table = {str(pool_load.Path(p)): v for p, v in {
            "/proc/self/cgroup": "0::/parent/leaf",
            "/sys/fs/cgroup/parent/leaf/memory.max": "max",
            "/sys/fs/cgroup/parent/memory.max": str(8 << 30),
            "/sys/fs/cgroup/parent/memory.current": str(3 << 30)}.items()}

        def read(path, **kwargs):
            return table[str(path)]

        with mock.patch.object(pool_load.Path, "read_text", read), \
                mock.patch.object(pool_load.Path, "exists", return_value=False):
            self.assertEqual(pool_load._cgroup_remaining_mib(), 5120)
        with mock.patch.object(pool_load.Path, "read_text", side_effect=PermissionError):
            self.assertEqual(pool_load._cgroup_remaining_mib(), 0)

    def test_parallel_loads_admission(self):
        if sys.stderr.isatty() or not sys.platform.startswith("linux"):
            self.skipTest("parallel admission is the non-terminal Linux path")
        primary = types.SimpleNamespace()
        replica = types.SimpleNamespace()
        with tempfile.NamedTemporaryFile(delete=False) as fh:
            fh.write(b"x" * 1024)
            path = fh.name
        self.addCleanup(os.unlink, path)
        new = types.SimpleNamespace(model=path)
        with mock.patch("serve.pool_load.available_ram_mib", return_value=10 ** 9), \
                mock.patch("serve.pool_load._cgroup_remaining_mib", return_value=None):
            self.assertTrue(pool_load.parallel_loads_admitted(new, [primary, replica]))
            replica.before_load = "echo hook"
            try:
                self.assertFalse(pool_load.parallel_loads_admitted(new, [primary, replica]))
            finally:
                replica.before_load = None
        with mock.patch("serve.pool_load.available_ram_mib", return_value=0):
            self.assertFalse(pool_load.parallel_loads_admitted(new, [primary, replica]))
        # a finite cgroup cap binds even when the host reports plenty
        with mock.patch("serve.pool_load.available_ram_mib", return_value=10 ** 9), \
                mock.patch("serve.pool_load._cgroup_remaining_mib", return_value=0):
            self.assertFalse(pool_load.parallel_loads_admitted(new, [primary, replica]))
        # A private fallback must fit even if a shared complement was expected.
        with tempfile.NamedTemporaryFile(delete=False) as fh:
            sparse = fh.name
        self.addCleanup(os.unlink, sparse)
        os.truncate(sparse, 6 << 30)
        shared_new = types.SimpleNamespace(model=sparse)
        with mock.patch("serve.pool_load.available_ram_mib", return_value=12288), \
                mock.patch("serve.pool_load._cgroup_remaining_mib", return_value=None):
            self.assertTrue(pool_load.parallel_loads_admitted(shared_new, [primary, replica]))
        with mock.patch("serve.pool_load.available_ram_mib", return_value=12287), \
                mock.patch("serve.pool_load._cgroup_remaining_mib", return_value=None):
            self.assertFalse(pool_load.parallel_loads_admitted(shared_new, [primary, replica]))
