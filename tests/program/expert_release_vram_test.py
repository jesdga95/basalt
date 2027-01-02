#!/usr/bin/env python3
"""Expert Release VRAM-pressure test against a live fork server.

Set BASALT_EXPERT_RELEASE_URL (for example http://127.0.0.1:8080). It releases 5 GiB from a peer card, holds most of
the remaining free VRAM with a real CUDA allocation, and proves Reload's preflight refuses without mapping anything.
It is skipped without that variable because it needs a peer GPU and the running model.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import unittest
import urllib.error
import urllib.request

URL = os.environ.get("BASALT_EXPERT_RELEASE_URL", "").rstrip("/")
KEY = os.environ.get("BASALT_EXPERT_RELEASE_KEY", "")


def request(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if KEY:
        headers["Authorization"] = f"Bearer {KEY}"
    req = urllib.request.Request(URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            raw = r.read().decode()
            return r.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return e.code, parsed


def post(path: str, body: dict) -> tuple[int, dict]:
    return request("POST", path, body)


@unittest.skipUnless(URL, "needs BASALT_EXPERT_RELEASE_URL (live Expert Release server)")
class ExpertReleaseVramTest(unittest.TestCase):
    def test_preflight_refuses_without_mapping_and_retries(self) -> None:
        code, st = request("GET", "/v1/experts")
        self.assertEqual(code, 200, st)
        cards = [c for c in st.get("cards", []) if c.get("capacity_bytes", 0) > 0]
        self.assertTrue(cards, st)
        card = cards[0]
        gpu = card["gpu"]
        if st.get("released"):
            post("/v1/experts/reload", {"gpu": -1})

        code, out = post("/v1/experts/release", {"cards": [{"gpu": gpu, "release_gib": 5, "keep_warm_gib": 0}]})
        self.assertEqual(code, 200, out)
        self.assertGreater(out.get("bytes", 0), 0, out)

        code, st = request("GET", "/v1/experts")
        before = next(c for c in st["cards"] if c["gpu"] == gpu)
        mapped_before = before["bytes"]

        lib = ctypes.CDLL("libcudart.so")
        self.assertEqual(lib.cudaSetDevice(gpu), 0)
        free_b = ctypes.c_size_t()
        total_b = ctypes.c_size_t()
        self.assertEqual(lib.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)), 0)
        hog_bytes = max(0, free_b.value - (1 << 30))
        self.assertGreater(hog_bytes, 0, "no free VRAM to reserve for the pressure test")
        ptr = ctypes.c_void_p()
        rc = lib.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(hog_bytes))
        self.assertEqual(rc, 0, f"cudaMalloc({hog_bytes}) rc={rc}")
        try:
            code, out = post("/v1/experts/reload", {"gpu": gpu})
            self.assertEqual(code, 409, out)
            msg = out.get("error", {}).get("message", "")
            self.assertIn("nothing was mapped", msg, out)
            code, st = request("GET", "/v1/experts")
            after = next(c for c in st["cards"] if c["gpu"] == gpu)
            self.assertEqual(after["bytes"], mapped_before, (before, after))
            self.assertTrue(st.get("released"), st)
        finally:
            lib.cudaFree(ptr)
        code, out = post("/v1/experts/reload", {"gpu": gpu})
        self.assertEqual(code, 200, out)
        self.assertIs(request("GET", "/v1/experts")[1].get("released"), False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
