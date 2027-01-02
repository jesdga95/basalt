#!/usr/bin/env python3
"""Expert Release/Reload hardware API scenarios against a running fork server.

Set BASALT_EXPERT_RELEASE_URL to the running server, e.g. http://127.0.0.1:8080, and run this file with Python. It is
skipped without that variable because it needs the DeepSeek-V4.1 peer model and its GPU.

Validation scope: this hardware has one main card and one peer card. The per-card status shape, cards-request path,
and rollback/validation logic are exercised here on a single peer; real 2+ physical peer-card placement and release
still need validation on a multi-peer machine.
"""
from __future__ import annotations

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


def status() -> dict:
    code, out = request("GET", "/v1/experts")
    assert code == 200, out
    return out


def smoke(text: str) -> dict:
    code, out = post("/v1/chat/completions", {
        "model": "DeepSeek-V4.1",
        "messages": [{"role": "user", "content": f"Reply with exactly: {text}"}],
        "max_tokens": 12,
        "temperature": 0,
        "reasoning_effort": "none",
    })
    assert code == 200, out
    content = out["choices"][0]["message"].get("content", "")
    assert content.strip(), out
    return out


@unittest.skipUnless(URL, "needs BASALT_EXPERT_RELEASE_URL (live Expert Release server)")
class ExpertReleaseApiTest(unittest.TestCase):
    def test_release_validation_errors(self) -> None:
        """Bad API inputs are refused without touching the loaded model."""
        bad = [
            ({"gpu": "1"}, 400, "gpu"),
            ({"gpu": -2}, 400, "gpu"),
            ({"release_gib": -1}, 400, "release_gib"),
            ({"release_gib": "lots"}, 400, "release_gib"),
            ({"release_mib": -1}, 400, "release_mib"),
            ({"keep_warm_gib": -1}, 400, "keep_warm_gib"),
            ({"all": False}, 400, "all"),
            ({"all": True, "release_gib": 4}, 400, "release"),
            ({"gpu": 99, "all": True}, 409, "no peer expert tier"),
        ]
        for body, want_code, needle in bad:
            code, out = post("/v1/experts/release", body)
            self.assertEqual(code, want_code, (body, code, out))
            message = out.get("error", {}).get("message", "")
            self.assertIn(needle.lower(), message.lower(), (body, message))
        self.assertIsInstance(status().get("released"), bool)

    def test_partial_release_reload_and_idempotence(self) -> None:
        if status().get("released"):
            code, out = post("/v1/experts/reload", {"gpu": -1})
            self.assertEqual(code, 200, out)

        # Reloading a fully resident tier is a harmless no-op.
        code, out = post("/v1/experts/reload", {"gpu": -1})
        self.assertEqual(code, 200, out)
        self.assertEqual(out.get("bytes"), 0, out)
        self.assertEqual(out.get("experts"), 0, out)

        # A representative partial release: 4 GiB off VRAM, 2 GiB kept warm in host RAM, rest pack-backed.
        code, out = post("/v1/experts/release", {"gpu": -1, "release_gib": 4, "keep_warm_gib": 2})
        self.assertEqual(code, 200, out)
        self.assertEqual(out.get("status"), "ok", out)
        self.assertIs(out.get("released"), True, out)
        self.assertGreater(out.get("bytes", 0), 0, out)
        self.assertGreater(out.get("experts", 0), 0, out)
        self.assertIs(status().get("released"), True)

        # Releasing again while already released is idempotent (nothing more to release).
        code, out = post("/v1/experts/release", {"gpu": -1, "all": True})
        self.assertEqual(code, 200, out)
        self.assertEqual(out.get("bytes"), 0, out)
        self.assertEqual(out.get("experts"), 0, out)

        smoke("partial-ok")
        code, out = post("/v1/experts/reload", {"gpu": -1})
        self.assertEqual(code, 200, out)
        self.assertGreater(out.get("bytes", 0), 0, out)
        self.assertGreater(out.get("experts", 0), 0, out)
        self.assertIs(status().get("released"), False)
        code, out = post("/v1/experts/reload", {"gpu": -1})
        self.assertEqual(code, 200, out)
        self.assertEqual(out.get("bytes"), 0, out)
        self.assertEqual(out.get("experts"), 0, out)

    def test_cards_status_and_multi_card_release(self) -> None:
        st = status()
        cards = [c for c in st.get("cards", []) if c.get("capacity_bytes", 0) > 0]
        self.assertTrue(cards, st)
        card = cards[0]
        self.assertGreater(card["capacity_bytes"], 0)
        self.assertGreaterEqual(card["resident_experts"], 0)
        code, out = post("/v1/experts/release", {"cards": [{"gpu": card["gpu"], "release_gib": 2, "keep_warm_gib": 1}]})
        self.assertEqual(code, 200, out)
        self.assertEqual(out.get("action"), "release", out)
        self.assertGreater(out.get("bytes", 0), 0, out)
        self.assertIs(status().get("released"), True)
        code, out = post("/v1/experts/reload", {"gpu": card["gpu"]})
        self.assertEqual(code, 200, out)
        self.assertIs(status().get("released"), False)

    def test_full_release_pack_only_and_reload(self) -> None:
        if status().get("released"):
            code, out = post("/v1/experts/reload", {"gpu": -1})
            self.assertEqual(code, 200, out)
        code, out = post("/v1/experts/release", {"gpu": -1, "all": True, "keep_warm_gib": 0})
        self.assertEqual(code, 200, out)
        self.assertIs(out.get("released"), True, out)
        self.assertGreater(out.get("bytes", 0), 0, out)
        self.assertGreater(out.get("experts", 0), 0, out)
        smoke("pack-ok")
        code, out = post("/v1/experts/reload", {"gpu": -1})
        self.assertEqual(code, 200, out)
        self.assertGreater(out.get("bytes", 0), 0, out)
        self.assertGreater(out.get("experts", 0), 0, out)
        self.assertIs(status().get("released"), False)
        smoke("reload-ok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
