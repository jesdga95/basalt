"""The per-session date pin: one date per session, kept across a day change, LRU-bounded."""
from __future__ import annotations

import hashlib
import unittest

from serve.session_dates import SessionDates, session_date_kw


class NamedDate:
    """A dialect whose template writes today's date under `current_date`."""

    def session_date(self):
        return ("current_date", "2026-01-02")


class NoDate:
    def session_date(self):
        return None


class SessionDatesTest(unittest.TestCase):
    def test_a_pin_outlives_the_day_that_set_it(self):
        store = SessionDates()
        store.seed("s1", "2026-01-02")
        self.assertEqual(store.lookup("s1"), "2026-01-02")
        store.seed("s2", "2026-01-03")          # another session's date: s1's pin stands
        self.assertEqual(store.lookup("s1"), "2026-01-02")

    def test_sessions_keep_separate_pins(self):
        store = SessionDates()
        store.seed("s1", "2026-01-02")
        store.seed("s2", "2026-01-03")
        self.assertEqual(store.lookup("s1"), "2026-01-02")
        self.assertEqual(store.lookup("s2"), "2026-01-03")

    def test_seed_updates_the_pin(self):
        store = SessionDates()
        store.seed("s1", "2026-01-02")
        store.seed("s1", "2026-01-05")
        self.assertEqual(store.lookup("s1"), "2026-01-05")
        store.seed("new", "2026-01-05")         # seeding a session with no pin creates it
        self.assertEqual(store.lookup("new"), "2026-01-05")

    def test_unless_leaves_a_pin_a_later_request_moved_on(self):
        store = SessionDates()
        store.seed("s1", "2026-01-02")
        store.seed("s1", "2026-01-03", unless="2026-01-01")    # the pin moved on: keep it
        self.assertEqual(store.lookup("s1"), "2026-01-02")
        store.seed("s1", "2026-01-04", unless="2026-01-02")    # still the value read: write it
        self.assertEqual(store.lookup("s1"), "2026-01-04")
        store.seed("s2", "2026-01-05", unless=None)            # write only while the session has none
        self.assertEqual(store.lookup("s2"), "2026-01-05")
        store.seed("s2", "2026-01-06", unless=None)
        self.assertEqual(store.lookup("s2"), "2026-01-05")

    def test_lookup_creates_nothing_and_does_not_reorder(self):
        store = SessionDates(limit=2)
        store.seed("a", "2026-01-02")
        store.seed("b", "2026-01-02")
        self.assertIsNone(store.lookup("missing"))
        self.assertEqual(len(store), 2)
        store.seed("c", "2026-01-02")          # "a" is still the least recent: lookup did not refresh it
        self.assertIsNone(store.lookup("a"))
        self.assertEqual(store.lookup("b"), "2026-01-02")

    def test_lru_eviction_at_the_bound(self):
        store = SessionDates(limit=3)
        for i in range(3):
            store.seed(f"s{i}", "2026-01-02")
        store.seed("s3", "2026-01-02")
        self.assertEqual(len(store), 3)
        self.assertIsNone(store.lookup("s0"))
        self.assertEqual(store.lookup("s3"), "2026-01-02")
        store.seed("s1", "2026-01-09")         # a write refreshes recency...
        store.seed("s4", "2026-01-02")         # ...so s2, not s1, is evicted
        self.assertEqual(store.lookup("s1"), "2026-01-09")
        self.assertIsNone(store.lookup("s2"))

    def test_evicted_pins_are_undone_by_no_later_write(self):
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
        store.seed("séssion-🔥", "2026-01-02")
        self.assertEqual(store.lookup("séssion-🔥"), "2026-01-02")


class ResolvedDate(unittest.TestCase):
    """What the handler hands the template: the resolved date on every render of a session."""

    def test_a_first_render_resolves_the_date_and_commits_it(self):
        store = SessionDates()
        kw, commit = session_date_kw(store, NamedDate(), {}, {"chat_template_kwargs": {}}, "s1")
        self.assertEqual(kw, {"current_date": "2026-01-02"})    # resolved here, not left to the template's clock
        self.assertIsNone(store.lookup("s1"))                   # and nothing stored before the render
        commit()
        self.assertEqual(store.lookup("s1"), "2026-01-02")      # the commit stores what the render used

    def test_a_later_render_resolves_the_pin(self):
        store = SessionDates()
        store.seed("s1", "2026-01-01")
        kw, commit = session_date_kw(store, NamedDate(), {}, {}, "s1")
        self.assertEqual(kw, {"current_date": "2026-01-01"})
        commit()
        self.assertEqual(store.lookup("s1"), "2026-01-01")

    def test_a_preview_resolves_without_storing(self):
        store = SessionDates()
        kw, commit = session_date_kw(store, NamedDate(), {}, {}, "s1", pin=False)
        self.assertEqual(kw, {"current_date": "2026-01-02"})
        self.assertIsNone(commit)
        self.assertIsNone(store.lookup("s1"))

    def test_an_explicit_date_wins_and_is_the_pin(self):
        store = SessionDates()
        kw, commit = session_date_kw(store, NamedDate(), {},
                                     {"chat_template_kwargs": {"current_date": "2026-01-05"}}, "s1")
        self.assertEqual(kw, {"current_date": "2026-01-05"})
        commit()
        self.assertEqual(store.lookup("s1"), "2026-01-05")

    def test_a_request_with_no_session_resolves_without_storing(self):
        store = SessionDates()
        kw, commit = session_date_kw(store, NamedDate(), {}, {}, None)
        self.assertEqual(kw, {"current_date": "2026-01-02"})
        self.assertIsNone(commit)
        self.assertEqual(len(store), 0)

    def test_a_dialect_with_no_session_date_leaves_kwargs_alone(self):
        store = SessionDates()
        kw, commit = session_date_kw(store, NoDate(), {"reasoning_effort": "low"}, {}, "s1")
        self.assertEqual(kw, {"reasoning_effort": "low"})
        self.assertIsNone(commit)


if __name__ == "__main__":
    unittest.main()
