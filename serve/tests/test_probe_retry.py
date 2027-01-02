"""An engine probe's timeout or spawn failure is retried before it refuses a model or keeps a flag it lacks."""
from __future__ import annotations

import errno
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine import vision  # noqa: E402

PLAN = json.dumps({"devices": ["0"], "mode": "full", "shares": [1.0]})


class ProbeRetryTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(vision, "PROBE_RETRY_DELAY_S", 0.0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_plan_probe_that_times_out_once_still_gives_its_plan(self):
        calls = []
        done = subprocess.CompletedProcess(["engine"], 0, stdout=PLAN, stderr="")

        def flaky(cmd, **kw):
            calls.append(cmd)
            if len(calls) == 1:
                raise subprocess.TimeoutExpired(cmd, 1)
            return done

        with mock.patch.object(vision.subprocess, "run", side_effect=flaky):
            self.assertEqual(vision.model_plan("engine", "model.basalt", None, []), json.loads(PLAN))
        self.assertEqual(len(calls), 2)

    def test_a_flag_probe_that_times_out_once_still_sees_the_refusal(self):
        calls = []
        refused = subprocess.CompletedProcess(["engine"], 0, stdout="", stderr="error: unknown argument: --no-such-flag")

        def flaky(cmd, **kw):
            calls.append(cmd)
            if len(calls) == 1:
                raise subprocess.TimeoutExpired(cmd, 1)
            return refused

        with mock.patch.object(vision.subprocess, "run", side_effect=flaky):
            self.assertTrue(vision.flag_refused("engine", "model.basalt", ["--no-such-flag"]))
        self.assertEqual(len(calls), 2)

    def test_a_bad_engine_path_or_permission_is_not_retried(self):
        for error in (FileNotFoundError, NotADirectoryError, PermissionError, IsADirectoryError):
            with self.subTest(error=error), mock.patch.object(vision.subprocess, "run", side_effect=error) as run, \
                    mock.patch.object(vision.time, "sleep") as sleep:
                with self.assertRaises(error):
                    vision._run_probe(["probe"])
                run.assert_called_once()
                sleep.assert_not_called()

    def test_an_invalid_executable_format_is_not_retried(self):
        error = OSError(errno.ENOEXEC, "Exec format error")
        with mock.patch.object(vision.subprocess, "run", side_effect=error) as run, \
                mock.patch.object(vision.time, "sleep") as sleep:
            with self.assertRaises(OSError) as raised:
                vision._run_probe(["probe"])
        self.assertIs(raised.exception, error)
        run.assert_called_once()
        sleep.assert_not_called()

    def test_a_transient_spawn_error_still_retries(self):
        done = subprocess.CompletedProcess(["probe"], 0)
        with mock.patch.object(vision.subprocess, "run", side_effect=[BlockingIOError(errno.EAGAIN, "busy"), done]) as run:
            self.assertIs(vision._run_probe(["probe"]), done)
        self.assertEqual(run.call_count, 2)

    def test_a_probe_that_never_answers_raises_after_the_last_attempt(self):
        calls = []

        def hang(cmd, **kw):
            calls.append(cmd)
            raise subprocess.TimeoutExpired(cmd, 1)

        with mock.patch.object(vision.subprocess, "run", side_effect=hang):
            with self.assertRaises(subprocess.TimeoutExpired):
                vision._run_probe(["probe"])
        self.assertEqual(len(calls), vision.PROBE_ATTEMPTS)

    def test_a_plan_probe_that_never_answers_is_a_model_error(self):
        calls = []

        def hang(cmd, **kw):
            calls.append(cmd)
            raise OSError("spawn failed")

        with mock.patch.object(vision.subprocess, "run", side_effect=hang):
            with self.assertRaisesRegex(ValueError, "could not check this model's flags"):
                vision.model_plan("engine", "model.basalt", None, [])
        self.assertEqual(len(calls), vision.PROBE_ATTEMPTS)

    def test_a_flag_probe_that_never_answers_keeps_the_flag(self):
        calls = []

        def hang(cmd, **kw):
            calls.append(cmd)
            raise OSError("spawn failed")

        with mock.patch.object(vision.subprocess, "run", side_effect=hang):
            self.assertFalse(vision.flag_refused("engine", "model.basalt", ["--no-such-flag"]))
        self.assertEqual(len(calls), vision.PROBE_ATTEMPTS)


if __name__ == "__main__":
    unittest.main()