"""Session date pins survive a restart when a path is given: a session that first rendered on one day
keeps that date after the server reloads, so its prompt prefix (and the cached KV behind it) still matches."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from serve.session_dates import SessionDates


class SessionDatesPersistence(unittest.TestCase):
    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "nested" / "session-dates.json"

    def tearDown(self):
        self._tmp.cleanup()

    def test_pin_round_trips_through_a_new_instance(self):
        store = SessionDates(4, self.path)
        store.seed("slab-session", "2026-12-26")
        store.seed("other", "2026-12-25")
        self.assertEqual(SessionDates(4, self.path).lookup("slab-session"), "2026-12-26")
        self.assertEqual(SessionDates(4, self.path).lookup("other"), "2026-12-25")

    def test_unchanged_seed_does_not_rewrite_the_file(self):
        store = SessionDates(4, self.path)
        store.seed("s1", "2026-12-26")
        before = self.path.read_bytes()
        store.seed("s1", "2026-12-26")
        self.assertEqual(self.path.read_bytes(), before)

    def test_corrupt_or_bad_entries_are_ignored(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{not json", encoding="utf-8")
        self.assertIsNone(SessionDates(4, self.path).lookup("s1"))
        self.path.write_text(json.dumps({
            "zzzz": "2026-12-26",                                  # not hex
            "00" * 15: "2026-12-26",                               # wrong key length
            "00" * 16: "2026-13-40",                               # not a date
            "11" * 16: "2026-12-26",
        }), encoding="utf-8")
        store = SessionDates(4, self.path)
        self.assertEqual(len(store), 1)

    def test_loaded_pins_trim_to_the_limit(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps({f"{i:032x}": "2026-12-26" for i in range(5)}), encoding="utf-8")
        self.assertEqual(len(SessionDates(3, self.path)), 3)

    def test_no_path_keeps_pins_in_memory_only(self):
        store = SessionDates(4)
        store.seed("s1", "2026-12-26")
        self.assertEqual(store.lookup("s1"), "2026-12-26")
        self.assertIsNone(SessionDates(4).lookup("s1"))


if __name__ == "__main__":
    unittest.main()
