"""Session date pins survive a restart when a path is given: a session that first rendered on one day
keeps that date after the server reloads, so its prompt prefix (and the cached KV behind it) still matches."""
from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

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

    def test_failed_write_warns_once_and_retries_on_unchanged_seed(self):
        store = SessionDates(4, self.path)
        output = io.StringIO()
        with mock.patch("serve.session_dates.os.replace", side_effect=OSError("read-only")):
            with redirect_stdout(output):
                store.seed("s1", "2026-12-26")
                store.seed("s1", "2026-12-26")
        self.assertEqual(len(output.getvalue().splitlines()), 1)
        self.assertIn("[server] warning:", output.getvalue())
        self.assertEqual(list(self.path.parent.iterdir()), [])
        store.seed("s1", "2026-12-26")
        self.assertEqual(SessionDates(4, self.path).lookup("s1"), "2026-12-26")
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["session-dates.json"])

    def test_failed_replace_keeps_the_previous_snapshot_until_retry(self):
        store = SessionDates(2, self.path)
        store.seed("a", "2026-01-01")
        store.seed("b", "2026-01-02")
        store.seed("a", "2026-01-01")  # refresh a, so c displaces b
        with mock.patch("serve.session_dates.os.replace", side_effect=OSError("read-only")):
            with redirect_stdout(io.StringIO()):
                store.seed("c", "2026-01-03")
        saved = SessionDates(2, self.path)
        self.assertEqual(saved.lookup("b"), "2026-01-02")
        self.assertIsNone(saved.lookup("c"))
        self.assertIsNone(store.lookup("b"))
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

        store.seed("a", "2026-01-01")  # retry through a different session
        restored = SessionDates(2, self.path)
        self.assertIsNone(restored.lookup("b"))
        self.assertEqual(restored.lookup("c"), "2026-01-03")
        self.assertEqual(SessionDates(1, self.path).lookup("a"), "2026-01-01")

    def test_reload_skips_invalid_dates_before_trimming(self):
        store = SessionDates(3, self.path)
        store.seed("leap", "2024-02-29")
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        for i, bad in enumerate(["2025-02-29", "20240229", "2024-W09-4", None, 20240229]):
            saved[f"{i:032x}"] = bad
        self.path.write_text(json.dumps(saved), encoding="utf-8")
        self.assertEqual(SessionDates(1, self.path).lookup("leap"), "2024-02-29")

    def test_evicted_pin_stays_absent_after_the_deferred_commit(self):
        # issue #4993 review boundary: a request resolves the session's pinned date and holds the commit
        # while it waits for admission; other sessions fill the store and evict that pin; the late
        # implicit commit must not resurrect it - in memory, in the file, or after a reload.
        from serve.session_dates import session_date_kw

        class ClockDialect:
            @staticmethod
            def session_date():
                return ("current_date", "2026-12-27")

        store = SessionDates(2, self.path)
        _, first = session_date_kw(store, ClockDialect, {}, {}, "whale", pin=True)
        first()                                                # the first render pins the day
        self.assertEqual(store.lookup("whale"), "2026-12-27")
        resolved, commit = session_date_kw(store, ClockDialect, {}, {}, "whale", pin=True)
        self.assertEqual(resolved["current_date"], "2026-12-27")   # admission-pending: the commit waits
        for i in range(2):                                     # other sessions fill the store; lookup kept
            session_date_kw(store, ClockDialect, {}, {}, f"filler-{i}", pin=True)[1]()   # the pin next out
        self.assertIsNone(store.lookup("whale"))               # evicted while the request waited
        commit()                                               # the deferred implicit commit runs late
        self.assertIsNone(store.lookup("whale"))
        self.assertIsNone(SessionDates(2, self.path).lookup("whale"))          # absent in the file too
        self.assertEqual(SessionDates(2, self.path).lookup("filler-1"), "2026-12-27")


if __name__ == "__main__":
    unittest.main()
