"""Tests for per-request X-Basalt-No-Disk-Cache -> nodisk=1 forwarding."""
from __future__ import annotations

import threading
import unittest

from serve.engine.process import ProcessEngine
from serve.prompt import NO_DISK_KEY
from serve.service_core import ServiceCore


def _fake_service(no_disk: bool = False, defaults: dict | None = None):
    svc = object.__new__(ServiceCore)
    svc.sampling_defaults = defaults or {}
    svc.request_ctx = threading.local()
    svc.request_ctx.no_disk = no_disk
    return svc


class NoDiskTests(unittest.TestCase):
    def test_with_defaults_propagates_no_disk_from_request_ctx(self):
        svc = _fake_service(no_disk=True)
        out = svc.with_defaults({"temperature": 0.7})
        self.assertIs(out[NO_DISK_KEY], True)
        self.assertEqual(out["temperature"], 0.7)

        svc_off = _fake_service(no_disk=False)
        out_off = svc_off.with_defaults({"temperature": 0.7})
        self.assertNotIn(NO_DISK_KEY, out_off)

    def test_with_defaults_propagates_no_disk_with_sampling_defaults(self):
        svc = _fake_service(no_disk=True, defaults={"top_p": 0.9})
        out = svc.with_defaults({"temperature": 0.0})
        self.assertIs(out[NO_DISK_KEY], True)
        self.assertEqual(out["temperature"], 0.0)

    def test_sampling_keys_emits_nodisk_only_for_tuple_key(self):
        self.assertIn(" nodisk=1", ProcessEngine.sampling_keys({NO_DISK_KEY: True}))
        self.assertNotIn("nodisk=", ProcessEngine.sampling_keys({}))
        # A JSON body string key cannot forge the internal tuple key.
        self.assertNotIn("nodisk=", ProcessEngine.sampling_keys({"no_disk": True, "_no_disk": True}))


if __name__ == "__main__":
    unittest.main()
