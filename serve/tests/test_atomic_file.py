"""Atomic temp-file creation fails fast on PermissionError instead of spinning like Windows mkstemp."""
from __future__ import annotations

import io
import os
import stat
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from serve import config_edit
from serve.session_dates import SessionDates
from serve.totals import totals_load_file, totals_write_file
from serve.util.atomic_file import _MAX_ATTEMPTS, create_temp_file


class AtomicTempFile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_creates_exclusive_file_with_prefix_and_suffix(self):
        fd, tmp = create_temp_file(self.root, prefix=".basalt-test-", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(b"ok")
            p = Path(tmp)
            self.assertEqual(p.parent, self.root.resolve())
            self.assertTrue(p.name.startswith(".basalt-test-"))
            self.assertTrue(p.name.endswith(".tmp"))
            self.assertEqual(p.read_bytes(), b"ok")
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def test_real_collision_preserves_the_existing_file(self):
        with mock.patch("serve.util.atomic_file.secrets.token_hex", side_effect=["a" * 12, "a" * 12, "b" * 12]):
            fd, first = create_temp_file(self.root)
            with os.fdopen(fd, "wb") as f:
                f.write(b"original")
            fd, second = create_temp_file(self.root)
            with os.fdopen(fd, "wb") as f:
                f.write(b"new")
        self.assertNotEqual(first, second)
        self.assertEqual(Path(first).read_bytes(), b"original")
        self.assertEqual(Path(second).read_bytes(), b"new")

    def test_retries_file_exists_and_caps_attempts(self):
        real_open = os.open
        calls = 0

        def flaky_open(path, flags, mode=0o777):
            nonlocal calls
            calls += 1
            if calls < 3:
                raise FileExistsError("collision")
            return real_open(path, flags, mode)

        with mock.patch("serve.util.atomic_file.os.open", side_effect=flaky_open):
            fd, tmp = create_temp_file(self.root, prefix=".retry-", suffix=".tmp")
        try:
            os.close(fd)
            self.assertEqual(calls, 3)
        finally:
            Path(tmp).unlink(missing_ok=True)

        with mock.patch("serve.util.atomic_file.os.open", side_effect=FileExistsError("always")) as m:
            with self.assertRaises(FileExistsError):
                create_temp_file(self.root)
            self.assertEqual(m.call_count, _MAX_ATTEMPTS)

    def test_fails_fast_on_permission_error_even_when_dir_looks_writable(self):
        # On Windows, os.access(dir, os.W_OK) returns True for NTFS deny ACLs and sandboxed dirs,
        # causing tempfile.mkstemp to retry up to TMP_MAX (2^31 - 1) times.
        with mock.patch("serve.util.atomic_file.os.open", side_effect=PermissionError(13, "Access denied")) as m:
            with self.assertRaises(PermissionError):
                create_temp_file(self.root, prefix=".basalt-totals-", suffix=".tmp")
            self.assertEqual(m.call_count, 1)

    def test_totals_write_file_round_trips_and_fails_fast_on_permission_error(self):
        target = self.root / "basalt_config.totals.json"
        totals_write_file(target, {"since": 1234, "requests": 2, "prompt": 50, "reused": 10, "written": 20})
        before = target.read_bytes()
        loaded = totals_load_file(target)
        self.assertEqual(loaded["requests"], 2)
        self.assertEqual(loaded["written"], 20)

        with mock.patch("serve.util.atomic_file.os.open", side_effect=PermissionError(13, "Access denied")) as m:
            with self.assertRaises(PermissionError):
                totals_write_file(target, {"since": 1234, "requests": 3})
            self.assertEqual(m.call_count, 1)
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_session_dates_warns_and_returns_immediately_on_permission_error(self):
        target = self.root / "session-dates.json"
        store = SessionDates(4, target)
        store.seed("s1", "2026-12-28")
        buf = io.StringIO()
        with mock.patch("serve.util.atomic_file.os.open", side_effect=PermissionError(13, "Access denied")) as m:
            with redirect_stdout(buf):
                store.seed("s1", "2026-12-29")
            self.assertEqual(m.call_count, 1)
        self.assertIn("[server] warning:", buf.getvalue())
        self.assertEqual(store.lookup("s1"), "2026-12-29")
        self.assertEqual(SessionDates(4, target).lookup("s1"), "2026-12-28")
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_config_edit_put_fails_fast_on_permission_error(self):
        target = self.root / "basalt_config.json"
        target.write_text("{}", encoding="utf-8")
        like = target.stat()
        with mock.patch("serve.util.atomic_file.os.open", side_effect=PermissionError(13, "Access denied")) as m:
            with self.assertRaises(PermissionError):
                config_edit._put(str(target), b'{"version": 2}\n', like)
            self.assertEqual(m.call_count, 1)
        self.assertEqual(target.read_bytes(), b"{}")
        self.assertEqual(list(self.root.iterdir()), [target])


if __name__ == "__main__":
    unittest.main()
