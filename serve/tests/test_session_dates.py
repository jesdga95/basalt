"""The per-session date pin: one date per session, kept across a day change, LRU-bounded."""
from __future__ import annotations

import hashlib
import unittest

from serve.session_dates import SessionDates


class SessionDatesTest(unittest.TestCase):
    def test_first_render_pins_and_a_later_day_keeps_it(self):
        store = SessionDates()
        self.assertEqual(store.get_or_pin("s1", "2026-01-02"), "2026-01-02")
        self.assertEqual(store.get_or_pin("s1", "2026-01-03"), "2026-01-02")  # midnight passed, pin stands

    def test_sessions_keep_separate_pins(self):
        store = SessionDates()
        store.get_or_pin("s1", "2026-01-02")
        store.get_or_pin("s2", "2026-01-03")
        self.assertEqual(store.lookup("s1"), "2026-01-02")
        self.assertEqual(store.lookup("s2"), "2026-01-03")

    def test_seed_updates_the_pin(self):
        store = SessionDates()
        store.get_or_pin("s1", "2026-01-02")
        store.seed("s1", "2026-01-05")
        self.assertEqual(store.get_or_pin("s1", "2026-01-06"), "2026-01-05")
        store.seed("new", "2026-01-05")  # seeding a session with no pin creates it
        self.assertEqual(store.lookup("new"), "2026-01-05")

    def test_lookup_creates_nothing_and_does_not_reorder(self):
        store = SessionDates(limit=2)
        store.seed("a", "2026-01-02")
        store.seed("b", "2026-01-02")
        self.assertIsNone(store.lookup("missing"))
        self.assertEqual(len(store), 2)
        store.seed("c", "2026-01-02")  # "a" is still the least recent: lookup did not refresh it
        self.assertIsNone(store.lookup("a"))
        self.assertEqual(store.lookup("b"), "2026-01-02")

    def test_lru_eviction_at_the_bound(self):
        store = SessionDates(limit=3)
        for i in range(3):
            store.get_or_pin(f"s{i}", "2026-01-02")
        store.get_or_pin("s3", "2026-01-02")
        self.assertEqual(len(store), 3)
        self.assertIsNone(store.lookup("s0"))
        self.assertEqual(store.lookup("s3"), "2026-01-02")
        store.get_or_pin("s1", "2026-01-09")  # a hit refreshes recency...
        store.get_or_pin("s4", "2026-01-02")  # ...so s2, not s1, is evicted
        self.assertEqual(store.lookup("s1"), "2026-01-02")
        self.assertIsNone(store.lookup("s2"))

    def test_seed_evicts_at_the_bound(self):
        store = SessionDates(limit=1)
        store.seed("a", "2026-01-02")
        store.seed("b", "2026-01-03")
        self.assertEqual(len(store), 1)
        self.assertIsNone(store.lookup("a"))

    def test_keys_are_fixed_size_hashes_not_client_strings(self):
        store = SessionDates()
        store.seed("x" * 10_000, "2026-01-02")
        key = next(iter(store._dates))
        self.assertIsInstance(key, bytes)
        self.assertEqual(len(key), 16)
        self.assertEqual(key, hashlib.blake2b(("x" * 10_000).encode("utf-8", "surrogatepass"),
                                              digest_size=16).digest())

    def test_unicode_sessions_hash_without_error(self):
        store = SessionDates()
        store.get_or_pin("séssion-🔥", "2026-01-02")
        self.assertEqual(store.lookup("séssion-🔥"), "2026-01-02")


if __name__ == "__main__":
    unittest.main()
